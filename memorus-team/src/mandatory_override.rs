//! Mandatory Override escape hatch for team bullets.
//!
//! Allows projects to temporarily override mandatory team rules
//! with expiration, persistence, and audit trail via ACE Server.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use chrono::{DateTime, Duration, Utc};
use memorus_core::error::MemoryError;
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

use crate::sync_client::AceSyncClient;
use crate::types::{Enforcement, TeamBullet};

/// Maximum number of days an override can be active.
pub const MAX_OVERRIDE_DAYS: i64 = 90;

/// A single mandatory override entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MandatoryOverride {
    /// The bullet ID being overridden.
    pub bullet_id: String,
    /// Human-readable reason for the override.
    pub reason: String,
    /// Expiration timestamp (must be in the future, at most 90 days out).
    pub expires: DateTime<Utc>,
    /// When this override was created.
    pub created_at: DateTime<Utc>,
    /// Who created this override.
    pub author_id: String,
}

impl MandatoryOverride {
    /// Create a new MandatoryOverride with validation.
    ///
    /// Validates:
    /// - reason is non-empty after trimming
    /// - expires is in the future
    /// - expires is at most now + MAX_OVERRIDE_DAYS
    pub fn new(
        bullet_id: String,
        reason: String,
        expires: DateTime<Utc>,
        author_id: String,
    ) -> Result<Self, MemoryError> {
        let trimmed = reason.trim();
        if trimmed.is_empty() {
            return Err(MemoryError::TeamError {
                message: "Override reason cannot be empty".to_string(),
            });
        }

        let now = Utc::now();
        if expires <= now {
            return Err(MemoryError::TeamError {
                message: "Override expiration must be in the future".to_string(),
            });
        }

        let max_expires = now + Duration::days(MAX_OVERRIDE_DAYS);
        if expires > max_expires {
            return Err(MemoryError::TeamError {
                message: format!(
                    "Override expiration cannot exceed {} days from now",
                    MAX_OVERRIDE_DAYS
                ),
            });
        }

        Ok(Self {
            bullet_id,
            reason: trimmed.to_string(),
            expires,
            created_at: now,
            author_id,
        })
    }

    /// Check if this override has expired.
    pub fn is_expired(&self) -> bool {
        Utc::now() > self.expires
    }
}

/// Manages mandatory overrides with persistence and optional ACE sync.
pub struct OverrideManager {
    overrides: Arc<RwLock<HashMap<String, MandatoryOverride>>>,
    persist_path: PathBuf,
    sync_client: Option<Arc<AceSyncClient>>,
    team_id: String,
}

impl OverrideManager {
    /// Create a new OverrideManager, loading persisted overrides and cleaning expired ones.
    pub async fn new(
        team_id: String,
        base_dir: PathBuf,
        sync_client: Option<Arc<AceSyncClient>>,
    ) -> Result<Self, MemoryError> {
        let persist_path = base_dir.join("mandatory_overrides.json");

        let manager = Self {
            overrides: Arc::new(RwLock::new(HashMap::new())),
            persist_path,
            sync_client,
            team_id,
        };

        // Load persisted overrides if file exists
        manager.load().await?;

        // Clean up expired entries
        manager.check_expired().await;

        Ok(manager)
    }

    /// Add or replace an override for a bullet.
    ///
    /// Persists to disk and reports deviation to ACE Server if sync client is available.
    pub async fn add_override(&self, entry: MandatoryOverride) -> Result<(), MemoryError> {
        let bullet_id = entry.bullet_id.clone();
        let reason = entry.reason.clone();
        let expires = entry.expires;
        let author_id = entry.author_id.clone();

        {
            let mut map = self.overrides.write().await;
            map.insert(entry.bullet_id.clone(), entry);
        }

        self.persist().await?;

        // Report deviation to ACE Server (audit trail)
        if let Some(ref client) = self.sync_client {
            if let Err(e) = client
                .report_deviation(&self.team_id, &bullet_id, &reason, expires, &author_id)
                .await
            {
                tracing::warn!(
                    error = %e,
                    bullet_id = %bullet_id,
                    "Failed to report deviation to ACE Server"
                );
            }
        }

        tracing::info!(
            bullet_id = %bullet_id,
            reason = %reason,
            expires = %expires,
            author_id = %author_id,
            "Mandatory override added"
        );

        Ok(())
    }

    /// Remove an override for a bullet.
    pub async fn remove_override(&self, bullet_id: &str) -> Result<(), MemoryError> {
        {
            let mut map = self.overrides.write().await;
            map.remove(bullet_id);
        }
        self.persist().await?;

        tracing::info!(bullet_id = %bullet_id, "Mandatory override removed");
        Ok(())
    }

    /// Check if a bullet is currently overridden (and not expired).
    pub async fn is_overridden(&self, bullet_id: &str) -> bool {
        self.check_expired().await;
        let map = self.overrides.read().await;
        map.contains_key(bullet_id)
    }

    /// Remove all expired overrides.
    pub async fn check_expired(&self) {
        let mut map = self.overrides.write().await;
        let expired_keys: Vec<String> = map
            .iter()
            .filter(|(_, v)| v.is_expired())
            .map(|(k, _)| k.clone())
            .collect();

        for key in &expired_keys {
            tracing::info!(bullet_id = %key, "Expired mandatory override removed");
            map.remove(key);
        }
    }

    /// Get all active (non-expired) overrides.
    pub async fn get_active_overrides(&self) -> Vec<MandatoryOverride> {
        let map = self.overrides.read().await;
        map.values().filter(|v| !v.is_expired()).cloned().collect()
    }

    /// Get a deviation warning message for a bullet.
    pub async fn get_deviation_warning(&self, bullet_id: &str) -> Option<String> {
        let map = self.overrides.read().await;
        map.get(bullet_id).map(|entry| {
            format!(
                "[OVERRIDE] \u{4f60}\u{7684}\u{9879}\u{76ee}\u{5df2}\u{8986}\u{76d6}\u{56e2}\u{961f}\u{89c4}\u{5219} [{}]: {} (\u{6709}\u{6548}\u{671f}\u{81f3} {})",
                bullet_id, entry.reason, entry.expires
            )
        })
    }

    /// Load overrides from the JSON persistence file.
    async fn load(&self) -> Result<(), MemoryError> {
        if !self.persist_path.exists() {
            return Ok(());
        }

        let data = tokio::fs::read_to_string(&self.persist_path).await?;
        let loaded: HashMap<String, MandatoryOverride> = serde_json::from_str(&data)?;

        let mut map = self.overrides.write().await;
        *map = loaded;
        Ok(())
    }

    /// Persist overrides to the JSON file.
    async fn persist(&self) -> Result<(), MemoryError> {
        // Ensure parent directory exists
        if let Some(parent) = self.persist_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }

        let map = self.overrides.read().await;
        let data = serde_json::to_string_pretty(&*map)?;
        tokio::fs::write(&self.persist_path, data).await?;
        Ok(())
    }
}

/// Helper function to determine if a mandatory bullet should be enforced,
/// taking overrides into account. Returns `true` if the bullet should be enforced
/// (i.e., it is mandatory AND not overridden).
pub async fn should_enforce_mandatory(
    bullet: &TeamBullet,
    override_mgr: &OverrideManager,
) -> bool {
    if bullet.enforcement != Enforcement::Mandatory {
        return false;
    }
    !override_mgr.is_overridden(&bullet.base.id.to_string()).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use memorus_core::models::bullet::BulletMetadata;
    use crate::types::{GovernanceTier, TeamBullet};
    use tempfile::TempDir;

    /// Helper: create an OverrideManager with a temp directory and no sync client.
    async fn make_manager(tmp: &TempDir) -> OverrideManager {
        OverrideManager::new(
            "test-team".to_string(),
            tmp.path().to_path_buf(),
            None,
        )
        .await
        .expect("manager creation should succeed")
    }

    /// Helper: create a valid MandatoryOverride.
    fn make_override(bullet_id: &str, reason: &str, hours_until_expiry: i64) -> MandatoryOverride {
        MandatoryOverride::new(
            bullet_id.to_string(),
            reason.to_string(),
            Utc::now() + Duration::hours(hours_until_expiry),
            "test-author".to_string(),
        )
        .expect("override creation should succeed")
    }

    /// Helper: create an already-expired override (bypasses validation).
    fn make_expired_override(bullet_id: &str) -> MandatoryOverride {
        MandatoryOverride {
            bullet_id: bullet_id.to_string(),
            reason: "expired reason".to_string(),
            expires: Utc::now() - Duration::hours(1),
            created_at: Utc::now() - Duration::hours(2),
            author_id: "test-author".to_string(),
        }
    }

    // --- Test 1: MandatoryOverride::new() with valid inputs ---
    #[test]
    fn test_new_override_valid() {
        let expires = Utc::now() + Duration::days(30);
        let result = MandatoryOverride::new(
            "bullet-1".to_string(),
            "Temporary exemption for migration".to_string(),
            expires,
            "alice".to_string(),
        );
        assert!(result.is_ok());
        let entry = result.unwrap();
        assert_eq!(entry.bullet_id, "bullet-1");
        assert_eq!(entry.reason, "Temporary exemption for migration");
        assert_eq!(entry.author_id, "alice");
        assert!(!entry.is_expired());
    }

    // --- Test 2: Reject empty reason ---
    #[test]
    fn test_new_override_empty_reason_rejected() {
        let expires = Utc::now() + Duration::days(7);
        let result = MandatoryOverride::new(
            "bullet-1".to_string(),
            "".to_string(),
            expires,
            "alice".to_string(),
        );
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.to_string().contains("empty"));
    }

    // --- Test 3: Reject whitespace-only reason ---
    #[test]
    fn test_new_override_whitespace_reason_rejected() {
        let expires = Utc::now() + Duration::days(7);
        let result = MandatoryOverride::new(
            "bullet-1".to_string(),
            "   \t\n  ".to_string(),
            expires,
            "alice".to_string(),
        );
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.to_string().contains("empty"));
    }

    // --- Test 4: Reject past expiration ---
    #[test]
    fn test_new_override_past_expiration_rejected() {
        let expires = Utc::now() - Duration::hours(1);
        let result = MandatoryOverride::new(
            "bullet-1".to_string(),
            "valid reason".to_string(),
            expires,
            "alice".to_string(),
        );
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.to_string().contains("future"));
    }

    // --- Test 5: Reject expiration beyond MAX_OVERRIDE_DAYS ---
    #[test]
    fn test_new_override_exceeds_max_days_rejected() {
        let expires = Utc::now() + Duration::days(MAX_OVERRIDE_DAYS + 1);
        let result = MandatoryOverride::new(
            "bullet-1".to_string(),
            "valid reason".to_string(),
            expires,
            "alice".to_string(),
        );
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.to_string().contains("90"));
    }

    // --- Test 6: is_expired returns false for future expiry ---
    #[test]
    fn test_is_expired_false_for_future() {
        let entry = make_override("bullet-1", "reason", 24);
        assert!(!entry.is_expired());
    }

    // --- Test 7: is_expired returns true for past expiry ---
    #[test]
    fn test_is_expired_true_for_past() {
        let entry = make_expired_override("bullet-1");
        assert!(entry.is_expired());
    }

    // --- Test 8: MAX_OVERRIDE_DAYS constant value ---
    #[test]
    fn test_max_override_days_constant() {
        assert_eq!(MAX_OVERRIDE_DAYS, 90);
    }

    // --- Test 9: OverrideManager::new() creates successfully ---
    #[tokio::test]
    async fn test_manager_new_creates_successfully() {
        let tmp = TempDir::new().unwrap();
        let manager = make_manager(&tmp).await;
        let active = manager.get_active_overrides().await;
        assert!(active.is_empty());
    }

    // --- Test 10: add_override and is_overridden ---
    #[tokio::test]
    async fn test_add_override_and_is_overridden() {
        let tmp = TempDir::new().unwrap();
        let manager = make_manager(&tmp).await;

        let entry = make_override("bullet-1", "migration exemption", 48);
        manager.add_override(entry).await.unwrap();

        assert!(manager.is_overridden("bullet-1").await);
        assert!(!manager.is_overridden("bullet-2").await);
    }

    // --- Test 11: add_override replaces existing ---
    #[tokio::test]
    async fn test_add_override_replaces_existing() {
        let tmp = TempDir::new().unwrap();
        let manager = make_manager(&tmp).await;

        let entry1 = make_override("bullet-1", "first reason", 48);
        manager.add_override(entry1).await.unwrap();

        let entry2 = make_override("bullet-1", "updated reason", 72);
        manager.add_override(entry2).await.unwrap();

        let active = manager.get_active_overrides().await;
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].reason, "updated reason");
    }

    // --- Test 12: remove_override ---
    #[tokio::test]
    async fn test_remove_override() {
        let tmp = TempDir::new().unwrap();
        let manager = make_manager(&tmp).await;

        let entry = make_override("bullet-1", "reason", 48);
        manager.add_override(entry).await.unwrap();
        assert!(manager.is_overridden("bullet-1").await);

        manager.remove_override("bullet-1").await.unwrap();
        assert!(!manager.is_overridden("bullet-1").await);
    }

    // --- Test 13: check_expired cleans expired entries ---
    #[tokio::test]
    async fn test_check_expired_cleans_entries() {
        let tmp = TempDir::new().unwrap();
        let manager = make_manager(&tmp).await;

        // Insert an already-expired entry directly
        {
            let mut map = manager.overrides.write().await;
            let expired = make_expired_override("bullet-expired");
            map.insert(expired.bullet_id.clone(), expired);
            let active = make_override("bullet-active", "still valid", 48);
            map.insert(active.bullet_id.clone(), active);
        }

        manager.check_expired().await;

        let map = manager.overrides.read().await;
        assert!(!map.contains_key("bullet-expired"));
        assert!(map.contains_key("bullet-active"));
    }

    // --- Test 14: get_active_overrides returns only active ---
    #[tokio::test]
    async fn test_get_active_overrides_only_active() {
        let tmp = TempDir::new().unwrap();
        let manager = make_manager(&tmp).await;

        // Insert active and expired entries directly
        {
            let mut map = manager.overrides.write().await;
            let active = make_override("bullet-active", "active reason", 48);
            map.insert(active.bullet_id.clone(), active);
            let expired = make_expired_override("bullet-expired");
            map.insert(expired.bullet_id.clone(), expired);
        }

        let active = manager.get_active_overrides().await;
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].bullet_id, "bullet-active");
    }

    // --- Test 15: get_deviation_warning format ---
    #[tokio::test]
    async fn test_get_deviation_warning_format() {
        let tmp = TempDir::new().unwrap();
        let manager = make_manager(&tmp).await;

        let entry = make_override("bullet-1", "migration exemption", 48);
        manager.add_override(entry).await.unwrap();

        let warning = manager.get_deviation_warning("bullet-1").await;
        assert!(warning.is_some());
        let msg = warning.unwrap();
        assert!(msg.contains("[OVERRIDE]"));
        assert!(msg.contains("[bullet-1]"));
        assert!(msg.contains("migration exemption"));
    }

    // --- Test 16: get_deviation_warning returns None for unknown ---
    #[tokio::test]
    async fn test_get_deviation_warning_none_for_unknown() {
        let tmp = TempDir::new().unwrap();
        let manager = make_manager(&tmp).await;

        let warning = manager.get_deviation_warning("nonexistent").await;
        assert!(warning.is_none());
    }

    // --- Test 17: Persistence round-trip ---
    #[tokio::test]
    async fn test_persistence_roundtrip() {
        let tmp = TempDir::new().unwrap();

        // Create manager, add override, drop it
        {
            let manager = make_manager(&tmp).await;
            let entry = make_override("bullet-persist", "persisted reason", 48);
            manager.add_override(entry).await.unwrap();
        }

        // Create a new manager from same dir -- should load persisted data
        let manager2 = make_manager(&tmp).await;
        assert!(manager2.is_overridden("bullet-persist").await);
        let active = manager2.get_active_overrides().await;
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].reason, "persisted reason");
    }

    // --- Test 18: should_enforce_mandatory for mandatory bullet without override ---
    #[tokio::test]
    async fn test_should_enforce_mandatory_no_override() {
        let tmp = TempDir::new().unwrap();
        let manager = make_manager(&tmp).await;

        let mut base = BulletMetadata::new("must use feature flags".to_string());
        base.id = uuid::Uuid::new_v4();
        let bullet = TeamBullet::from_bullet(
            base,
            "admin".to_string(),
            Enforcement::Mandatory,
            GovernanceTier::L3Admin,
        );

        assert!(should_enforce_mandatory(&bullet, &manager).await);
    }

    // --- Test 19: should_enforce_mandatory for mandatory bullet with override ---
    #[tokio::test]
    async fn test_should_enforce_mandatory_with_override() {
        let tmp = TempDir::new().unwrap();
        let manager = make_manager(&tmp).await;

        let base = BulletMetadata::new("must use feature flags".to_string());
        let bullet_id = base.id;
        let bullet = TeamBullet::from_bullet(
            base,
            "admin".to_string(),
            Enforcement::Mandatory,
            GovernanceTier::L3Admin,
        );

        // Add override for this bullet
        let entry = make_override(&bullet_id.to_string(), "exemption for migration", 48);
        manager.add_override(entry).await.unwrap();

        assert!(!should_enforce_mandatory(&bullet, &manager).await);
    }

    // --- Test 20: should_enforce_mandatory for non-mandatory bullet ---
    #[tokio::test]
    async fn test_should_enforce_non_mandatory() {
        let tmp = TempDir::new().unwrap();
        let manager = make_manager(&tmp).await;

        let base = BulletMetadata::new("suggested guideline".to_string());
        let bullet = TeamBullet::from_bullet(
            base,
            "alice".to_string(),
            Enforcement::Suggested,
            GovernanceTier::L1Auto,
        );

        assert!(!should_enforce_mandatory(&bullet, &manager).await);
    }
}
