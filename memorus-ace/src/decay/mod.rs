//! Ebbinghaus-inspired decay engine for memory bullet lifecycle management.
//!
//! The decay engine computes a weight for each memory bullet based on its age
//! and recall history. Bullets that are frequently recalled resist decay, while
//! neglected bullets eventually fall below the archive threshold and are retired.

pub mod boost;
pub mod formula;

use chrono::Utc;
use memorus_core::error::Result;
use memorus_core::models::BulletMetadata;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

// --- Configuration ---

/// Parameters that control the decay behaviour.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecayConfig {
    /// Number of days for the weight to halve (default 30.0).
    pub half_life: f64,
    /// Weight multiplier per recall event (default 0.1).
    pub boost_factor: f64,
    /// Days after creation during which weight stays 1.0 (default 7.0).
    pub protection_days: f64,
    /// Recall count at or above which a bullet becomes permanent (default 15).
    pub permanent_threshold: u32,
    /// Weight below which a bullet is considered for archival (default 0.02).
    pub archive_threshold: f64,
    /// Whether recall-boost is enabled (default true).
    pub recall_boost_enabled: bool,
}

impl Default for DecayConfig {
    fn default() -> Self {
        Self {
            half_life: 30.0,
            boost_factor: 0.1,
            protection_days: 7.0,
            permanent_threshold: 15,
            archive_threshold: 0.02,
            recall_boost_enabled: true,
        }
    }
}

// --- Sweep result types ---

/// A single weight update for an active bullet.
#[derive(Debug, Clone)]
pub struct DecayUpdate {
    pub id: Uuid,
    pub old_weight: f64,
    pub new_weight: f64,
    pub age_days: f64,
    pub recall_count: u32,
}

/// A bullet that has decayed below the archive threshold.
#[derive(Debug, Clone)]
pub struct DecayArchive {
    pub id: Uuid,
    pub final_weight: f64,
    pub age_days: f64,
    pub reason: String,
}

/// A bullet promoted to permanent status.
#[derive(Debug, Clone)]
pub struct DecayPermanent {
    pub id: Uuid,
    pub recall_count: u32,
}

/// Aggregate statistics for a sweep run.
#[derive(Debug, Clone)]
pub struct DecayStats {
    pub active_count: usize,
    pub archived_count: usize,
    pub permanent_count: usize,
    pub total_processed: usize,
    pub avg_weight: f64,
}

/// The full result of a decay sweep over a collection of bullets.
#[derive(Debug, Clone)]
pub struct DecaySweepResult {
    pub updated: Vec<DecayUpdate>,
    pub archived: Vec<DecayArchive>,
    pub permanent: Vec<DecayPermanent>,
    pub stats: DecayStats,
}

// --- Engine ---

/// The decay engine that evaluates and classifies memory bullets.
#[derive(Debug, Clone, Default)]
pub struct DecayEngine {
    config: DecayConfig,
}

impl DecayEngine {
    /// Create a new engine with the given configuration.
    pub fn new(config: DecayConfig) -> Self {
        Self { config }
    }

    /// Return a reference to the current configuration.
    pub fn config(&self) -> &DecayConfig {
        &self.config
    }

    /// Calculate the decay weight for a single bullet.
    ///
    /// Bullets with `recall_count >= permanent_threshold` always return 1.0.
    pub fn calculate_weight(&self, bullet: &BulletMetadata) -> f64 {
        if bullet.recall_count >= self.config.permanent_threshold {
            return 1.0;
        }
        formula::calculate_decay_weight(
            bullet.created_at,
            Utc::now(),
            bullet.recall_count,
            &self.config,
        )
    }

    /// Perform a batch sweep over all provided bullets.
    ///
    /// Each bullet is classified as **permanent**, **archived**, or **active**
    /// and the corresponding entry is written to the sweep result.
    pub fn sweep(&self, bullets: &[BulletMetadata]) -> Result<DecaySweepResult> {
        let now = Utc::now();

        let mut updated: Vec<DecayUpdate> = Vec::new();
        let mut archived: Vec<DecayArchive> = Vec::new();
        let mut permanent: Vec<DecayPermanent> = Vec::new();

        let mut active_count: usize = 0;
        let mut archived_count: usize = 0;
        let mut permanent_count: usize = 0;
        let mut weight_sum: f64 = 0.0;

        for bullet in bullets {
            // Permanent bullets: high recall count locks them in.
            if bullet.recall_count >= self.config.permanent_threshold {
                permanent.push(DecayPermanent {
                    id: bullet.id,
                    recall_count: bullet.recall_count,
                });
                permanent_count += 1;
                continue;
            }

            let age_days = (now - bullet.created_at).num_seconds() as f64 / 86400.0;
            let new_weight = formula::calculate_decay_weight(
                bullet.created_at,
                now,
                bullet.recall_count,
                &self.config,
            );

            if new_weight < self.config.archive_threshold {
                archived.push(DecayArchive {
                    id: bullet.id,
                    final_weight: new_weight,
                    age_days,
                    reason: format!(
                        "weight {new_weight:.4} below threshold {}",
                        self.config.archive_threshold
                    ),
                });
                archived_count += 1;
            } else {
                updated.push(DecayUpdate {
                    id: bullet.id,
                    old_weight: bullet.decay_weight,
                    new_weight,
                    age_days,
                    recall_count: bullet.recall_count,
                });
                active_count += 1;
                weight_sum += new_weight;
            }
        }

        let total_processed = active_count + archived_count + permanent_count;
        let avg_weight = if active_count > 0 {
            weight_sum / active_count as f64
        } else {
            0.0
        };

        Ok(DecaySweepResult {
            updated,
            archived,
            permanent,
            stats: DecayStats {
                active_count,
                archived_count,
                permanent_count,
                total_processed,
                avg_weight,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    /// Helper: build a bullet with specific age and recall count.
    fn make_bullet(age_days: i64, recall_count: u32) -> BulletMetadata {
        let now = Utc::now();
        let mut b = BulletMetadata::new(format!("test bullet age={age_days} rc={recall_count}"));
        b.created_at = now - Duration::days(age_days);
        b.updated_at = b.created_at;
        b.recall_count = recall_count;
        b.decay_weight = 1.0;
        b
    }

    // --- DecayConfig defaults ---

    #[test]
    fn test_default_config_values() {
        let cfg = DecayConfig::default();
        assert!((cfg.half_life - 30.0).abs() < f64::EPSILON);
        assert!((cfg.boost_factor - 0.1).abs() < f64::EPSILON);
        assert!((cfg.protection_days - 7.0).abs() < f64::EPSILON);
        assert_eq!(cfg.permanent_threshold, 15);
        assert!((cfg.archive_threshold - 0.02).abs() < f64::EPSILON);
    }

    // --- calculate_weight ---

    #[test]
    fn test_protection_period_weight_is_one() {
        let engine = DecayEngine::default();
        let bullet = make_bullet(3, 0);
        let w = engine.calculate_weight(&bullet);
        assert!((w - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_normal_decay_at_half_life() {
        let engine = DecayEngine::default();
        let bullet = make_bullet(30, 0);
        let w = engine.calculate_weight(&bullet);
        // 2^(-30/30) = 0.5
        assert!((w - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_recall_boost_effect() {
        let engine = DecayEngine::default();
        let b0 = make_bullet(30, 0);
        let b5 = make_bullet(30, 5);
        assert!(engine.calculate_weight(&b5) > engine.calculate_weight(&b0));
    }

    #[test]
    fn test_weight_capped_at_one() {
        let engine = DecayEngine::default();
        let bullet = make_bullet(8, 50); // just past protection, high recall
        let w = engine.calculate_weight(&bullet);
        assert!((w - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_permanent_returns_one() {
        let engine = DecayEngine::default();
        let bullet = make_bullet(365, 15); // old but recall >= threshold
        let w = engine.calculate_weight(&bullet);
        assert!((w - 1.0).abs() < f64::EPSILON);
    }

    // --- sweep ---

    #[test]
    fn test_sweep_empty_list() {
        let engine = DecayEngine::default();
        let result = engine.sweep(&[]).unwrap();
        assert!(result.updated.is_empty());
        assert!(result.archived.is_empty());
        assert!(result.permanent.is_empty());
        assert_eq!(result.stats.total_processed, 0);
        assert!((result.stats.avg_weight - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_sweep_permanent_classification() {
        let engine = DecayEngine::default();
        let bullet = make_bullet(200, 20);
        let result = engine.sweep(&[bullet]).unwrap();

        assert_eq!(result.permanent.len(), 1);
        assert!(result.updated.is_empty());
        assert!(result.archived.is_empty());
        assert_eq!(result.stats.permanent_count, 1);
        assert_eq!(result.stats.total_processed, 1);
    }

    #[test]
    fn test_sweep_archived_classification() {
        let engine = DecayEngine::default();
        // 365 days old, 0 recalls → weight very low.
        let bullet = make_bullet(365, 0);
        let result = engine.sweep(&[bullet]).unwrap();

        assert_eq!(result.archived.len(), 1);
        assert!(result.updated.is_empty());
        assert!(result.permanent.is_empty());
        assert_eq!(result.stats.archived_count, 1);
        assert!(result.archived[0].final_weight < 0.02);
    }

    #[test]
    fn test_sweep_active_classification() {
        let engine = DecayEngine::default();
        let bullet = make_bullet(3, 0); // in protection period
        let result = engine.sweep(&[bullet]).unwrap();

        assert_eq!(result.updated.len(), 1);
        assert!(result.archived.is_empty());
        assert!(result.permanent.is_empty());
        assert_eq!(result.stats.active_count, 1);
        assert!((result.stats.avg_weight - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_sweep_mixed_bullets() {
        let engine = DecayEngine::default();
        let bullets = vec![
            make_bullet(3, 0),    // active (protection period)
            make_bullet(30, 2),   // active (normal decay with some recall)
            make_bullet(365, 0),  // archived
            make_bullet(200, 20), // permanent
        ];

        let result = engine.sweep(&bullets).unwrap();

        assert_eq!(result.stats.permanent_count, 1);
        assert_eq!(result.stats.archived_count, 1);
        assert_eq!(result.stats.active_count, 2);
        assert_eq!(result.stats.total_processed, 4);
        assert!(result.stats.avg_weight > 0.0);
        assert!(result.stats.avg_weight <= 1.0);
    }

    #[test]
    fn test_sweep_stats_avg_weight() {
        let engine = DecayEngine::default();
        // Two bullets in protection period → weight 1.0 each.
        let bullets = vec![make_bullet(1, 0), make_bullet(2, 0)];

        let result = engine.sweep(&bullets).unwrap();

        assert_eq!(result.stats.active_count, 2);
        assert!((result.stats.avg_weight - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_sweep_custom_config() {
        let config = DecayConfig {
            half_life: 10.0,
            boost_factor: 0.0,
            protection_days: 0.0,
            permanent_threshold: 100,
            archive_threshold: 0.4,
            ..Default::default()
        };
        let engine = DecayEngine::new(config);

        // 10 days old, no boost → weight = 0.5, above 0.4 threshold.
        let b1 = make_bullet(10, 0);
        // 20 days old, no boost → weight = 0.25, below 0.4 threshold.
        let b2 = make_bullet(20, 0);

        let result = engine.sweep(&[b1, b2]).unwrap();

        assert_eq!(result.stats.active_count, 1);
        assert_eq!(result.stats.archived_count, 1);
    }

    #[test]
    fn test_decay_update_fields() {
        let engine = DecayEngine::default();
        let mut bullet = make_bullet(30, 0);
        bullet.decay_weight = 0.8; // simulate stale weight

        let result = engine.sweep(&[bullet]).unwrap();

        assert_eq!(result.updated.len(), 1);
        let update = &result.updated[0];
        assert!((update.old_weight - 0.8).abs() < f64::EPSILON);
        assert!((update.new_weight - 0.5).abs() < 0.01);
        assert!((update.age_days - 30.0).abs() < 0.1);
        assert_eq!(update.recall_count, 0);
    }

    #[test]
    fn test_decay_archive_has_reason() {
        let engine = DecayEngine::default();
        let bullet = make_bullet(365, 0);
        let result = engine.sweep(&[bullet]).unwrap();

        assert_eq!(result.archived.len(), 1);
        assert!(result.archived[0].reason.contains("below threshold"));
    }

    #[test]
    fn test_engine_default() {
        let engine = DecayEngine::default();
        let cfg = engine.config();
        assert!((cfg.half_life - 30.0).abs() < f64::EPSILON);
    }
}
