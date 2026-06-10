//! Recall boost logic for memory bullets.
//!
//! When a bullet is recalled, its recall count is incremented and
//! its decay weight is recalculated. The [`RecallBooster`] performs
//! this computation without touching storage — the caller is
//! responsible for persisting the updated values.

use chrono::{DateTime, Utc};
use uuid::Uuid;

use super::formula::calculate_decay_weight;
use super::DecayConfig;

// --- Result types ---

/// Aggregated result of a batch boost operation.
#[derive(Debug, Clone, Default)]
pub struct BoostResult {
    /// Number of bullets successfully boosted.
    pub boosted_count: usize,
    /// Number of bullets that were skipped (e.g. boost disabled).
    pub failed_count: usize,
    /// Per-bullet details for every boosted bullet.
    pub details: Vec<BoostDetail>,
}

/// Before-and-after snapshot for a single boosted bullet.
#[derive(Debug, Clone)]
pub struct BoostDetail {
    pub id: Uuid,
    pub old_recall_count: u32,
    pub new_recall_count: u32,
    pub old_weight: f64,
    pub new_weight: f64,
}

// --- Booster ---

/// Stateless recall booster that computes updated weights.
///
/// `RecallBooster` does **not** access storage — it only performs
/// the arithmetic. The caller must persist the resulting values.
#[derive(Debug, Clone)]
pub struct RecallBooster {
    config: DecayConfig,
}

impl RecallBooster {
    /// Create a new booster with the given decay configuration.
    pub fn new(config: DecayConfig) -> Self {
        Self { config }
    }

    /// Return a reference to the current configuration.
    pub fn config(&self) -> &DecayConfig {
        &self.config
    }

    /// Calculate the boost for a single bullet.
    ///
    /// The recall count is incremented by one and the decay weight is
    /// recalculated using the formula module.  The returned
    /// [`BoostDetail`] contains both old and new values so the caller
    /// can decide what to persist.
    pub fn boost_one(
        &self,
        id: Uuid,
        recall_count: u32,
        decay_weight: f64,
        created_at: DateTime<Utc>,
    ) -> BoostDetail {
        self.boost_one_at(Utc::now(), id, recall_count, decay_weight, created_at)
    }

    /// Calculate the boost for a single bullet at a caller-supplied instant.
    ///
    /// Internal helper that lets batch callers snapshot the clock once and
    /// reuse it across all bullets, avoiding per-bullet `Utc::now()` reads and
    /// the resulting time skew within a batch.
    fn boost_one_at(
        &self,
        now: DateTime<Utc>,
        id: Uuid,
        recall_count: u32,
        decay_weight: f64,
        created_at: DateTime<Utc>,
    ) -> BoostDetail {
        let new_recall_count = recall_count + 1;
        let new_weight = calculate_decay_weight(created_at, now, new_recall_count, &self.config);

        BoostDetail {
            id,
            old_recall_count: recall_count,
            new_recall_count,
            old_weight: decay_weight,
            new_weight,
        }
    }

    /// Calculate boosts for multiple bullets in one call.
    ///
    /// If `recall_boost_enabled` is `false` in the config an empty
    /// [`BoostResult`] is returned immediately.
    pub fn boost_many(
        &self,
        bullets: &[(Uuid, u32, f64, DateTime<Utc>)],
    ) -> BoostResult {
        if !self.config.recall_boost_enabled {
            return BoostResult::default();
        }

        // Snapshot the clock once so every bullet in the batch is scored
        // against the same instant (single syscall, no intra-batch skew).
        let now = Utc::now();
        let mut details = Vec::with_capacity(bullets.len());
        for &(id, recall_count, decay_weight, created_at) in bullets {
            details.push(self.boost_one_at(now, id, recall_count, decay_weight, created_at));
        }

        BoostResult {
            boosted_count: details.len(),
            failed_count: 0,
            details,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    /// Helper: build a default booster.
    fn default_booster() -> RecallBooster {
        RecallBooster::new(DecayConfig::default())
    }

    /// Helper: return `created_at` for a bullet that is `age_days` old.
    fn created_days_ago(age_days: i64) -> DateTime<Utc> {
        Utc::now() - Duration::days(age_days)
    }

    // --- boost_one ---

    #[test]
    fn test_boost_one_basic() {
        let booster = default_booster();
        let id = Uuid::new_v4();
        let detail = booster.boost_one(id, 3, 0.6, created_days_ago(20));

        assert_eq!(detail.id, id);
        assert_eq!(detail.old_recall_count, 3);
        assert_eq!(detail.new_recall_count, 4);
        assert!((detail.old_weight - 0.6).abs() < f64::EPSILON);
        // New weight must be a valid number in [0, 1].
        assert!(detail.new_weight >= 0.0);
        assert!(detail.new_weight <= 1.0);
    }

    #[test]
    fn test_boost_one_weight_increases() {
        let booster = default_booster();
        let created_at = created_days_ago(30);

        // Compute current weight with recall_count = 2.
        let old_weight =
            calculate_decay_weight(created_at, Utc::now(), 2, booster.config());

        let detail = booster.boost_one(Uuid::new_v4(), 2, old_weight, created_at);

        // After boost, recall_count goes from 2→3 so weight should increase.
        assert!(
            detail.new_weight > detail.old_weight,
            "new_weight ({}) should be > old_weight ({})",
            detail.new_weight,
            detail.old_weight,
        );
    }

    #[test]
    fn test_boost_one_protection_period() {
        // Bullet inside protection period — weight stays 1.0 regardless.
        let booster = default_booster();
        let detail = booster.boost_one(Uuid::new_v4(), 0, 1.0, created_days_ago(3));

        assert_eq!(detail.new_recall_count, 1);
        assert!((detail.new_weight - 1.0).abs() < f64::EPSILON);
    }

    // --- boost_many ---

    #[test]
    fn test_boost_many_basic() {
        let booster = default_booster();
        let bullets = vec![
            (Uuid::new_v4(), 1, 0.8, created_days_ago(10)),
            (Uuid::new_v4(), 5, 0.5, created_days_ago(30)),
            (Uuid::new_v4(), 0, 1.0, created_days_ago(2)),
        ];

        let result = booster.boost_many(&bullets);

        assert_eq!(result.boosted_count, 3);
        assert_eq!(result.failed_count, 0);
        assert_eq!(result.details.len(), 3);

        // Each detail must have recall_count incremented by 1.
        for (detail, &(_, rc, _, _)) in result.details.iter().zip(bullets.iter()) {
            assert_eq!(detail.new_recall_count, rc + 1);
        }
    }

    #[test]
    fn test_boost_many_disabled() {
        let config = DecayConfig {
            recall_boost_enabled: false,
            ..Default::default()
        };
        let booster = RecallBooster::new(config);
        let bullets = vec![(Uuid::new_v4(), 1, 0.8, created_days_ago(10))];

        let result = booster.boost_many(&bullets);

        assert_eq!(result.boosted_count, 0);
        assert_eq!(result.failed_count, 0);
        assert!(result.details.is_empty());
    }

    #[test]
    fn test_boost_many_empty() {
        let booster = default_booster();
        let result = booster.boost_many(&[]);

        assert_eq!(result.boosted_count, 0);
        assert_eq!(result.failed_count, 0);
        assert!(result.details.is_empty());
    }

    #[test]
    fn test_boost_detail_values() {
        let booster = default_booster();
        let id = Uuid::new_v4();
        let old_rc = 7_u32;
        let old_w = 0.42;
        let created_at = created_days_ago(45);

        let detail = booster.boost_one(id, old_rc, old_w, created_at);

        assert_eq!(detail.id, id);
        assert_eq!(detail.old_recall_count, old_rc);
        assert_eq!(detail.new_recall_count, old_rc + 1);
        assert!((detail.old_weight - old_w).abs() < f64::EPSILON);
        // New weight must reflect the formula, not just old_weight + something.
        let expected = calculate_decay_weight(created_at, Utc::now(), old_rc + 1, &booster.config());
        assert!((detail.new_weight - expected).abs() < 0.01);
    }

    #[test]
    fn test_boost_permanent_bullet() {
        // A bullet right at the permanent threshold boundary.
        let booster = default_booster();
        let threshold = booster.config().permanent_threshold; // 15
        let detail = booster.boost_one(
            Uuid::new_v4(),
            threshold - 1, // 14 → will become 15
            0.3,
            created_days_ago(200),
        );

        assert_eq!(detail.new_recall_count, threshold);
        // At permanent threshold the formula still caps at 1.0 for high boost,
        // but decay engine treats permanent separately.  The raw formula may
        // or may not reach 1.0 — we just check it's valid.
        assert!(detail.new_weight >= 0.0);
        assert!(detail.new_weight <= 1.0);
    }

    // --- extra edge cases ---

    #[test]
    fn test_boost_result_default() {
        let r = BoostResult::default();
        assert_eq!(r.boosted_count, 0);
        assert_eq!(r.failed_count, 0);
        assert!(r.details.is_empty());
    }
}
