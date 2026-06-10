//! Decay weight calculation using Ebbinghaus-inspired forgetting curve.
//!
//! Formula: `2^(-age_days / half_life) * (1 + boost_factor * recall_count)`
//! with a protection period and a cap at 1.0.

use chrono::{DateTime, Utc};

use super::DecayConfig;

/// Calculate the decay weight for a memory bullet.
///
/// # Arguments
/// * `created_at` - When the bullet was created
/// * `now` - Current timestamp
/// * `recall_count` - Number of times the bullet has been recalled
/// * `config` - Decay configuration parameters
///
/// # Returns
/// A weight in the range `[0.0, 1.0]`.
pub fn calculate_decay_weight(
    created_at: DateTime<Utc>,
    now: DateTime<Utc>,
    recall_count: u32,
    config: &DecayConfig,
) -> f64 {
    let age_days = (now - created_at).num_seconds() as f64 / 86400.0;

    // Protection period: fresh bullets keep full weight.
    // Boundary is inclusive (`<=`): a bullet aged exactly `protection_days`
    // is still within the declared protection window. Aligned to the Python
    // engine (`engines/decay/engine.py`), which uses `<=`. Was `<` (exclusive).
    if age_days <= config.protection_days {
        return 1.0;
    }

    // Base exponential decay (Ebbinghaus half-life curve).
    let base_decay = 2.0_f64.powf(-age_days / config.half_life);

    // Recall boost: each recall slows the forgetting.
    let recall_boost = 1.0 + config.boost_factor * recall_count as f64;

    // Cap at 1.0 — weight cannot exceed fresh state.
    (base_decay * recall_boost).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    fn default_config() -> DecayConfig {
        DecayConfig::default()
    }

    #[test]
    fn test_protection_period_returns_one() {
        let config = default_config();
        let now = Utc::now();
        let created_at = now - Duration::days(3);
        let weight = calculate_decay_weight(created_at, now, 0, &config);
        assert!((weight - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_protection_period_boundary() {
        let config = default_config(); // protection_days = 7.0
        let now = Utc::now();

        // Just below the boundary (6.99 days) — protected.
        let created_at = now - Duration::seconds((6.99 * 86400.0) as i64);
        let weight = calculate_decay_weight(created_at, now, 0, &config);
        assert!((weight - 1.0).abs() < f64::EPSILON);

        // Exactly at the boundary (7.0 days) — still protected, because the
        // protection check is inclusive (`<=`). Aligned to the Python engine.
        let at_boundary = now - Duration::seconds((7.0 * 86400.0) as i64);
        let weight_at = calculate_decay_weight(at_boundary, now, 0, &config);
        assert!((weight_at - 1.0).abs() < f64::EPSILON);

        // Just past the boundary (7.01 days) — no longer protected; decay applies.
        let past = now - Duration::seconds((7.01 * 86400.0) as i64);
        let weight_past = calculate_decay_weight(past, now, 0, &config);
        assert!(weight_past < 1.0);
    }

    #[test]
    fn test_half_life_decay() {
        let config = default_config(); // half_life = 30.0
        let now = Utc::now();
        let created_at = now - Duration::days(30);
        let weight = calculate_decay_weight(created_at, now, 0, &config);
        // 2^(-30/30) = 0.5
        assert!((weight - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_recall_boost_increases_weight() {
        let config = default_config();
        let now = Utc::now();
        let created_at = now - Duration::days(30);

        let w0 = calculate_decay_weight(created_at, now, 0, &config);
        let w5 = calculate_decay_weight(created_at, now, 5, &config);
        let w10 = calculate_decay_weight(created_at, now, 10, &config);

        assert!(w5 > w0);
        assert!(w10 > w5);
    }

    #[test]
    fn test_weight_capped_at_one() {
        let config = default_config();
        let now = Utc::now();
        // 8 days old (just past protection), very high recall count.
        let created_at = now - Duration::days(8);
        let weight = calculate_decay_weight(created_at, now, 100, &config);
        assert!((weight - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_very_old_bullet_decays_near_zero() {
        let config = default_config();
        let now = Utc::now();
        let created_at = now - Duration::days(365);
        let weight = calculate_decay_weight(created_at, now, 0, &config);
        assert!(weight < 0.01);
    }

    #[test]
    fn test_custom_config() {
        let config = DecayConfig {
            half_life: 10.0,
            boost_factor: 0.2,
            protection_days: 3.0,
            ..Default::default()
        };
        let now = Utc::now();
        let created_at = now - Duration::days(10);
        let weight = calculate_decay_weight(created_at, now, 0, &config);
        // 2^(-10/10) = 0.5
        assert!((weight - 0.5).abs() < 0.01);
    }
}
