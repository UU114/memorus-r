//! Freshness warning system for Generator search results.
//!
//! Computes age-based staleness warnings for memories, complementing
//! the Decay engine's weight-based ranking. Freshness is a consumer-facing
//! advisory — it does not affect the final score.
//!
//! Inspired by Claude Code's `memoryAge.ts` (warnings for memories > 1 day old).

use chrono::{DateTime, Utc};
use memorus_core::models::BulletMetadata;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Freshness information for a search result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreshnessInfo {
    /// Days since the memory was created.
    pub age_days: u32,
    /// When this memory was last verified against current state.
    pub last_verified_at: Option<DateTime<Utc>>,
    /// Human-readable staleness warning, if applicable.
    pub staleness_warning: Option<String>,
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Compute freshness information for a bullet.
pub fn compute_freshness(bullet: &BulletMetadata) -> FreshnessInfo {
    let now = Utc::now();
    let age_days = ((now - bullet.created_at).num_seconds().max(0) as f64 / 86400.0) as u32;

    let verified_recently = bullet
        .last_verified_at
        .map(|v| (now - v).num_days() < 7)
        .unwrap_or(false);

    let warning_tier = if verified_recently {
        // Recently verified: reduce severity by one tier
        match age_days {
            0..=6 => 0,
            7..=29 => 1,
            _ => 2,
        }
    } else {
        match age_days {
            0..=1 => 0,
            2..=6 => 1,
            7..=29 => 2,
            _ => 3,
        }
    };

    let staleness_warning = match warning_tier {
        0 => None,
        1 => Some(format!(
            "Memory is {age_days} days old; details may have changed"
        )),
        2 => Some(format!(
            "Memory is {age_days} days old; verify current accuracy before acting"
        )),
        _ => Some(format!(
            "Memory is {age_days} days old and likely outdated; strongly recommend verification"
        )),
    };

    FreshnessInfo {
        age_days,
        last_verified_at: bullet.last_verified_at,
        staleness_warning,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    fn make_aged_bullet(age_days: i64) -> BulletMetadata {
        let mut b = BulletMetadata::new("test".to_string());
        b.created_at = Utc::now() - Duration::days(age_days);
        b
    }

    #[test]
    fn test_fresh_bullet_no_warning() {
        let bullet = make_aged_bullet(0);
        let info = compute_freshness(&bullet);
        assert_eq!(info.age_days, 0);
        assert!(info.staleness_warning.is_none());
    }

    #[test]
    fn test_two_day_old_mild_warning() {
        let bullet = make_aged_bullet(3);
        let info = compute_freshness(&bullet);
        assert!(info.staleness_warning.is_some());
        assert!(info.staleness_warning.unwrap().contains("may have changed"));
    }

    #[test]
    fn test_ten_day_old_moderate_warning() {
        let bullet = make_aged_bullet(10);
        let info = compute_freshness(&bullet);
        assert!(info.staleness_warning.is_some());
        assert!(info.staleness_warning.unwrap().contains("verify current accuracy"));
    }

    #[test]
    fn test_thirty_day_old_strong_warning() {
        let bullet = make_aged_bullet(45);
        let info = compute_freshness(&bullet);
        assert!(info.staleness_warning.is_some());
        assert!(info.staleness_warning.unwrap().contains("likely outdated"));
    }

    #[test]
    fn test_verified_recently_reduces_severity() {
        let mut bullet = make_aged_bullet(10);
        // Mark as verified 2 days ago (within 7-day window)
        bullet.last_verified_at = Some(Utc::now() - Duration::days(2));

        let info = compute_freshness(&bullet);
        // 10-day-old bullet that was verified 2 days ago should get tier 1 (mild)
        // instead of tier 2 (moderate)
        assert!(info.staleness_warning.is_some());
        assert!(info.staleness_warning.unwrap().contains("may have changed"));
    }
}
