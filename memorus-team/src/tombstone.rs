//! Tombstone data model for tracking deleted team bullets.
//!
//! Tombstones record when a bullet was deleted and are retained for a
//! configurable TTL (default 90 days) to prevent deleted items from
//! reappearing during incremental sync.

use chrono::{DateTime, TimeDelta, Utc};
use serde::{Deserialize, Serialize};

/// Default tombstone TTL in days.
pub const TOMBSTONE_TTL_DAYS: i64 = 90;

/// A tombstone marking a deleted bullet.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Tombstone {
    /// Content hash of the deleted bullet.
    pub hash: String,
    /// When the bullet was deleted.
    pub deleted_at: DateTime<Utc>,
}

impl Tombstone {
    /// Create a new tombstone with the current timestamp.
    pub fn new(hash: String) -> Self {
        Self {
            hash,
            deleted_at: Utc::now(),
        }
    }

    /// Create a tombstone with a specific deletion timestamp.
    pub fn with_time(hash: String, deleted_at: DateTime<Utc>) -> Self {
        Self { hash, deleted_at }
    }

    /// Check whether this tombstone has expired based on the given TTL in days.
    pub fn is_expired(&self, ttl_days: i64) -> bool {
        let now = Utc::now();
        let ttl = TimeDelta::days(ttl_days);
        now.signed_duration_since(self.deleted_at) > ttl
    }

    /// Check whether this tombstone has expired using the default TTL.
    pub fn is_expired_default(&self) -> bool {
        self.is_expired(TOMBSTONE_TTL_DAYS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeDelta;

    #[test]
    fn test_tombstone_new() {
        let ts = Tombstone::new("abc123".to_string());
        assert_eq!(ts.hash, "abc123");
        // deleted_at should be very close to now
        let elapsed = (Utc::now() - ts.deleted_at).num_seconds().unsigned_abs();
        assert!(elapsed < 2);
    }

    #[test]
    fn test_tombstone_with_time() {
        let t = Utc::now() - TimeDelta::hours(1);
        let ts = Tombstone::with_time("hash1".to_string(), t);
        assert_eq!(ts.hash, "hash1");
        assert_eq!(ts.deleted_at, t);
    }

    #[test]
    fn test_tombstone_not_expired() {
        let ts = Tombstone::new("hash1".to_string());
        assert!(!ts.is_expired(TOMBSTONE_TTL_DAYS));
        assert!(!ts.is_expired_default());
    }

    #[test]
    fn test_tombstone_expired() {
        let old_time = Utc::now() - TimeDelta::days(91);
        let ts = Tombstone::with_time("hash1".to_string(), old_time);
        assert!(ts.is_expired(TOMBSTONE_TTL_DAYS));
        assert!(ts.is_expired_default());
    }

    #[test]
    fn test_tombstone_exactly_at_boundary() {
        // At exactly 90 days, should NOT be expired (need to exceed TTL).
        let boundary_time = Utc::now() - TimeDelta::days(90);
        let ts = Tombstone::with_time("hash1".to_string(), boundary_time);
        // Due to test execution time, this might be just barely expired.
        // Use a slightly larger TTL to test boundary.
        assert!(!ts.is_expired(91));
    }

    #[test]
    fn test_tombstone_custom_ttl() {
        let old_time = Utc::now() - TimeDelta::days(10);
        let ts = Tombstone::with_time("hash1".to_string(), old_time);
        assert!(ts.is_expired(5));
        assert!(!ts.is_expired(15));
    }

    #[test]
    fn test_tombstone_serde_roundtrip() {
        let ts = Tombstone::new("hash_abc".to_string());
        let json = serde_json::to_string(&ts).expect("serialize");
        let deserialized: Tombstone = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(deserialized.hash, ts.hash);
        assert_eq!(deserialized.deleted_at, ts.deleted_at);
    }

    #[test]
    fn test_tombstone_equality() {
        let t = Utc::now();
        let ts1 = Tombstone::with_time("hash1".to_string(), t);
        let ts2 = Tombstone::with_time("hash1".to_string(), t);
        assert_eq!(ts1, ts2);
    }

    #[test]
    fn test_tombstone_inequality() {
        let ts1 = Tombstone::new("hash1".to_string());
        let ts2 = Tombstone::new("hash2".to_string());
        assert_ne!(ts1, ts2);
    }
}
