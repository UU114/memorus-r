//! Subscription management for team tag-based knowledge filtering.
//!
//! `SubscriptionManager` tracks which tags a team member has subscribed to,
//! detects changes (dirty flag), persists config to disk, and filters
//! `TeamCacheStorage` entries to only retain matching bullets.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use tracing::debug;

use memorus_core::error::MemoryError;

use crate::cache_storage::TeamCacheStorage;
use crate::types::TeamBullet;

/// Subscription configuration for a team member.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct SubscriptionConfig {
    /// Tags this member has subscribed to.
    /// Empty vec means "subscribe to all" (no filtering).
    #[serde(default)]
    pub subscribed_tags: Vec<String>,
    /// Whether to auto-subscribe to tags from nominated bullets.
    #[serde(default)]
    pub auto_subscribe: bool,
    /// Server-suggested tags the user may want to subscribe to.
    #[serde(default)]
    pub tag_suggestions: Vec<String>,
}

/// Manages tag subscriptions for a team member.
///
/// Tracks subscription state, detects changes, and coordinates
/// with `AceSyncClient` and `TeamCacheStorage` to ensure only
/// relevant knowledge is synced and cached.
pub struct SubscriptionManager {
    team_id: String,
    config: Arc<RwLock<SubscriptionConfig>>,
    /// Dirty flag: set when subscriptions change, cleared after re-sync.
    dirty: AtomicBool,
    /// Persistence path: ~/.memorus-r/team/{team_id}/subscription.json
    persist_path: PathBuf,
}

impl SubscriptionManager {
    /// Create a new SubscriptionManager for the given team.
    ///
    /// Initializes with optional `initial_tags`. Persistence path defaults to
    /// `~/.memorus-r/team/{team_id}/subscription.json`.
    pub fn new(team_id: String, initial_tags: Option<Vec<String>>) -> Self {
        let config = SubscriptionConfig {
            subscribed_tags: initial_tags.unwrap_or_default(),
            ..Default::default()
        };
        let persist_path = dirs::home_dir()
            .unwrap_or_default()
            .join(".memorus-r")
            .join("team")
            .join(&team_id)
            .join("subscription.json");

        Self {
            team_id,
            config: Arc::new(RwLock::new(config)),
            dirty: AtomicBool::new(false),
            persist_path,
        }
    }

    /// Create a SubscriptionManager with a custom persist path (for testing).
    #[cfg(test)]
    fn with_persist_path(
        team_id: String,
        initial_tags: Option<Vec<String>>,
        persist_path: PathBuf,
    ) -> Self {
        let config = SubscriptionConfig {
            subscribed_tags: initial_tags.unwrap_or_default(),
            ..Default::default()
        };
        Self {
            team_id,
            config: Arc::new(RwLock::new(config)),
            dirty: AtomicBool::new(false),
            persist_path,
        }
    }

    /// Get the team ID.
    pub fn team_id(&self) -> &str {
        &self.team_id
    }

    /// Get the persistence path.
    pub fn persist_path(&self) -> &PathBuf {
        &self.persist_path
    }

    /// Load subscription config from disk.
    ///
    /// If the file does not exist, the current config is retained unchanged.
    pub async fn load(&self) -> Result<(), MemoryError> {
        if !self.persist_path.exists() {
            debug!(path = %self.persist_path.display(), "subscription file not found, using defaults");
            return Ok(());
        }

        let data = tokio::fs::read_to_string(&self.persist_path).await?;
        let loaded: SubscriptionConfig = serde_json::from_str(&data)?;

        let mut config = self.config.write().await;
        *config = loaded;

        debug!(
            path = %self.persist_path.display(),
            tags = config.subscribed_tags.len(),
            "loaded subscription config"
        );
        Ok(())
    }

    /// Persist current subscription config to disk.
    ///
    /// Creates parent directories if they do not exist.
    pub async fn persist(&self) -> Result<(), MemoryError> {
        if let Some(parent) = self.persist_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }

        let config = self.config.read().await;
        let data = serde_json::to_string_pretty(&*config)?;
        drop(config);

        tokio::fs::write(&self.persist_path, data).await?;

        debug!(path = %self.persist_path.display(), "persisted subscription config");
        Ok(())
    }

    /// Subscribe to additional tags.
    ///
    /// Appends tags that are not already present and sets the dirty flag.
    pub async fn subscribe(&self, tags: &[String]) -> Result<(), MemoryError> {
        let mut config = self.config.write().await;
        let mut changed = false;
        for tag in tags {
            if !config.subscribed_tags.contains(tag) {
                config.subscribed_tags.push(tag.clone());
                changed = true;
            }
        }
        if changed {
            self.dirty.store(true, Ordering::Release);
        }
        drop(config);
        self.persist().await
    }

    /// Unsubscribe from tags.
    ///
    /// Removes matching tags and sets the dirty flag.
    pub async fn unsubscribe(&self, tags: &[String]) -> Result<(), MemoryError> {
        let mut config = self.config.write().await;
        let before = config.subscribed_tags.len();
        config.subscribed_tags.retain(|t| !tags.contains(t));
        let changed = config.subscribed_tags.len() != before;
        if changed {
            self.dirty.store(true, Ordering::Release);
        }
        drop(config);
        self.persist().await
    }

    /// Replace all subscribed tags with a new set.
    ///
    /// Sets dirty only if the new tags differ from the current ones.
    pub async fn update_subscription(&self, tags: Vec<String>) -> Result<(), MemoryError> {
        let mut config = self.config.write().await;
        if config.subscribed_tags != tags {
            config.subscribed_tags = tags;
            self.dirty.store(true, Ordering::Release);
        }
        drop(config);
        self.persist().await
    }

    /// Get the current subscribed tags for passing to AceSyncClient.
    ///
    /// Returns `None` if no tags subscribed (fetch all).
    /// Returns `Some(tags)` if tags are configured.
    pub async fn get_sync_tags(&self) -> Option<Vec<String>> {
        let config = self.config.read().await;
        if config.subscribed_tags.is_empty() {
            None
        } else {
            Some(config.subscribed_tags.clone())
        }
    }

    /// Get a snapshot of current subscribed tags.
    pub async fn get_subscribed_tags(&self) -> Vec<String> {
        self.config.read().await.subscribed_tags.clone()
    }

    /// Check if subscriptions have changed since last sync.
    pub fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    /// Clear the dirty flag after a successful re-sync.
    pub fn clear_dirty(&self) {
        self.dirty.store(false, Ordering::Release);
    }

    /// Filter a TeamCacheStorage to remove bullets not matching
    /// current subscribed tags.
    ///
    /// Called after subscription changes to clean up stale cache entries.
    /// Returns the number of removed bullets.
    pub async fn filter_cache(
        &self,
        storage: &TeamCacheStorage,
    ) -> Result<usize, MemoryError> {
        let config = self.config.read().await;
        if config.subscribed_tags.is_empty() {
            return Ok(0); // No filtering when subscribing to all.
        }

        let all_bullets = storage.all_bullets().await;
        let total = all_bullets.len();

        let filtered: Vec<TeamBullet> = all_bullets
            .into_iter()
            .filter(|b| {
                b.base
                    .tags
                    .iter()
                    .any(|t| config.subscribed_tags.contains(t))
            })
            .collect();

        let removed = total - filtered.len();
        if removed > 0 {
            storage.replace_cache(filtered).await;
        }

        debug!(removed = removed, remaining = total - removed, "filtered cache by subscribed tags");
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TeamConfig;
    use crate::types::{Enforcement, GovernanceTier};
    use memorus_core::models::bullet::BulletMetadata;

    /// Helper to create a TeamBullet with specific tags.
    fn make_tagged_bullet(content: &str, tags: Vec<&str>) -> TeamBullet {
        let mut base = BulletMetadata::new(content.to_string());
        base.tags = tags.into_iter().map(|s| s.to_string()).collect();
        TeamBullet::from_bullet(
            base,
            "test-author".to_string(),
            Enforcement::Suggested,
            GovernanceTier::L1Auto,
        )
    }

    /// Helper to create a TeamCacheStorage with some tagged bullets.
    async fn make_storage_with_bullets(bullets: Vec<TeamBullet>) -> TeamCacheStorage {
        let config = TeamConfig {
            server_url: "https://ace.example.com".to_string(),
            team_id: "test-team".to_string(),
            ..TeamConfig::default()
        };
        let storage = TeamCacheStorage::new(config);
        let resp = crate::sync_client::SyncResponse {
            updated: bullets,
            deleted: Vec::new(),
            server_time: chrono::Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(resp).await;
        storage
    }

    // ---- SubscriptionConfig tests ----

    #[test]
    fn test_config_default_values() {
        let config = SubscriptionConfig::default();
        assert!(config.subscribed_tags.is_empty());
        assert!(!config.auto_subscribe);
        assert!(config.tag_suggestions.is_empty());
    }

    #[test]
    fn test_config_serde_roundtrip() {
        let config = SubscriptionConfig {
            subscribed_tags: vec!["rust".to_string(), "backend".to_string()],
            auto_subscribe: true,
            tag_suggestions: vec!["deployment".to_string()],
        };

        let json = serde_json::to_string(&config).expect("serialize");
        let deserialized: SubscriptionConfig =
            serde_json::from_str(&json).expect("deserialize");

        assert_eq!(deserialized, config);
    }

    #[test]
    fn test_config_serde_defaults_applied() {
        // Only subscribed_tags present; auto_subscribe and tag_suggestions
        // should default.
        let json = r#"{"subscribed_tags": ["rust"]}"#;
        let config: SubscriptionConfig =
            serde_json::from_str(json).expect("deserialize with defaults");

        assert_eq!(config.subscribed_tags, vec!["rust".to_string()]);
        assert!(!config.auto_subscribe);
        assert!(config.tag_suggestions.is_empty());
    }

    #[test]
    fn test_config_serde_empty_json() {
        // Completely empty JSON object: all fields should default.
        let json = "{}";
        let config: SubscriptionConfig =
            serde_json::from_str(json).expect("deserialize empty");

        assert!(config.subscribed_tags.is_empty());
        assert!(!config.auto_subscribe);
        assert!(config.tag_suggestions.is_empty());
    }

    // ---- SubscriptionManager creation tests ----

    #[test]
    fn test_new_with_initial_tags() {
        let mgr = SubscriptionManager::new(
            "team-a".to_string(),
            Some(vec!["rust".to_string(), "api".to_string()]),
        );
        assert_eq!(mgr.team_id(), "team-a");
        assert!(!mgr.is_dirty());
    }

    #[test]
    fn test_new_without_initial_tags() {
        let mgr = SubscriptionManager::new("team-b".to_string(), None);
        assert_eq!(mgr.team_id(), "team-b");
        assert!(!mgr.is_dirty());
    }

    #[test]
    fn test_cache_isolation_different_team_ids() {
        let mgr1 = SubscriptionManager::new("backend-team".to_string(), None);
        let mgr2 = SubscriptionManager::new("frontend-team".to_string(), None);

        // Different team_ids should produce different persistence paths.
        assert_ne!(mgr1.persist_path(), mgr2.persist_path());

        // Both paths should contain their respective team_id.
        let path1 = mgr1.persist_path().to_string_lossy();
        let path2 = mgr2.persist_path().to_string_lossy();
        assert!(path1.contains("backend-team"));
        assert!(path2.contains("frontend-team"));

        // Both should end with subscription.json.
        assert!(path1.ends_with("subscription.json"));
        assert!(path2.ends_with("subscription.json"));
    }

    // ---- subscribe / unsubscribe / update tests ----

    #[tokio::test]
    async fn test_subscribe_appends_new_tags() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");
        let mgr =
            SubscriptionManager::with_persist_path("team".to_string(), None, path);

        mgr.subscribe(&["rust".to_string(), "api".to_string()])
            .await
            .unwrap();

        let tags = mgr.get_subscribed_tags().await;
        assert_eq!(tags, vec!["rust".to_string(), "api".to_string()]);
        assert!(mgr.is_dirty());
    }

    #[tokio::test]
    async fn test_subscribe_no_duplicates() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");
        let mgr = SubscriptionManager::with_persist_path(
            "team".to_string(),
            Some(vec!["rust".to_string()]),
            path,
        );

        mgr.subscribe(&["rust".to_string(), "backend".to_string()])
            .await
            .unwrap();

        let tags = mgr.get_subscribed_tags().await;
        assert_eq!(tags, vec!["rust".to_string(), "backend".to_string()]);
    }

    #[tokio::test]
    async fn test_unsubscribe_removes_tags() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");
        let mgr = SubscriptionManager::with_persist_path(
            "team".to_string(),
            Some(vec![
                "rust".to_string(),
                "backend".to_string(),
                "api".to_string(),
            ]),
            path,
        );

        mgr.unsubscribe(&["backend".to_string()]).await.unwrap();

        let tags = mgr.get_subscribed_tags().await;
        assert_eq!(tags, vec!["rust".to_string(), "api".to_string()]);
        assert!(mgr.is_dirty());
    }

    #[tokio::test]
    async fn test_unsubscribe_nonexistent_tag() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");
        let mgr = SubscriptionManager::with_persist_path(
            "team".to_string(),
            Some(vec!["rust".to_string()]),
            path,
        );

        // Unsubscribing a tag that does not exist should not set dirty.
        mgr.unsubscribe(&["python".to_string()]).await.unwrap();

        let tags = mgr.get_subscribed_tags().await;
        assert_eq!(tags, vec!["rust".to_string()]);
        assert!(!mgr.is_dirty());
    }

    #[tokio::test]
    async fn test_update_subscription_replaces_all() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");
        let mgr = SubscriptionManager::with_persist_path(
            "team".to_string(),
            Some(vec!["rust".to_string(), "backend".to_string()]),
            path,
        );

        mgr.update_subscription(vec!["python".to_string(), "ml".to_string()])
            .await
            .unwrap();

        let tags = mgr.get_subscribed_tags().await;
        assert_eq!(tags, vec!["python".to_string(), "ml".to_string()]);
        assert!(mgr.is_dirty());
    }

    #[tokio::test]
    async fn test_update_subscription_same_tags_not_dirty() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");
        let mgr = SubscriptionManager::with_persist_path(
            "team".to_string(),
            Some(vec!["rust".to_string()]),
            path,
        );

        // Setting the same tags should not mark dirty.
        mgr.update_subscription(vec!["rust".to_string()])
            .await
            .unwrap();

        assert!(!mgr.is_dirty());
    }

    // ---- get_sync_tags tests ----

    #[tokio::test]
    async fn test_get_sync_tags_empty_returns_none() {
        let mgr = SubscriptionManager::new("team".to_string(), None);
        assert!(mgr.get_sync_tags().await.is_none());
    }

    #[tokio::test]
    async fn test_get_sync_tags_non_empty_returns_some() {
        let mgr = SubscriptionManager::new(
            "team".to_string(),
            Some(vec!["rust".to_string()]),
        );
        let tags = mgr.get_sync_tags().await;
        assert_eq!(tags, Some(vec!["rust".to_string()]));
    }

    // ---- get_subscribed_tags tests ----

    #[tokio::test]
    async fn test_get_subscribed_tags_snapshot() {
        let mgr = SubscriptionManager::new(
            "team".to_string(),
            Some(vec!["a".to_string(), "b".to_string()]),
        );
        let tags = mgr.get_subscribed_tags().await;
        assert_eq!(tags, vec!["a".to_string(), "b".to_string()]);
    }

    // ---- dirty flag tests ----

    #[tokio::test]
    async fn test_dirty_flag_subscribe_sets_dirty() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");
        let mgr =
            SubscriptionManager::with_persist_path("team".to_string(), None, path);

        assert!(!mgr.is_dirty());
        mgr.subscribe(&["rust".to_string()]).await.unwrap();
        assert!(mgr.is_dirty());
    }

    #[tokio::test]
    async fn test_dirty_flag_unsubscribe_sets_dirty() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");
        let mgr = SubscriptionManager::with_persist_path(
            "team".to_string(),
            Some(vec!["rust".to_string()]),
            path,
        );

        assert!(!mgr.is_dirty());
        mgr.unsubscribe(&["rust".to_string()]).await.unwrap();
        assert!(mgr.is_dirty());
    }

    #[tokio::test]
    async fn test_dirty_flag_update_sets_dirty() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");
        let mgr = SubscriptionManager::with_persist_path(
            "team".to_string(),
            Some(vec!["rust".to_string()]),
            path,
        );

        assert!(!mgr.is_dirty());
        mgr.update_subscription(vec!["python".to_string()])
            .await
            .unwrap();
        assert!(mgr.is_dirty());
    }

    #[tokio::test]
    async fn test_dirty_flag_clear() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");
        let mgr =
            SubscriptionManager::with_persist_path("team".to_string(), None, path);

        mgr.subscribe(&["rust".to_string()]).await.unwrap();
        assert!(mgr.is_dirty());

        mgr.clear_dirty();
        assert!(!mgr.is_dirty());
    }

    #[test]
    fn test_dirty_flag_initial_false() {
        let mgr = SubscriptionManager::new("team".to_string(), None);
        assert!(!mgr.is_dirty());
    }

    // ---- filter_cache tests ----

    #[tokio::test]
    async fn test_filter_cache_removes_non_matching() {
        let bullets = vec![
            make_tagged_bullet("rust guide", vec!["rust"]),
            make_tagged_bullet("python guide", vec!["python"]),
            make_tagged_bullet("api design", vec!["api", "rust"]),
        ];
        let storage = make_storage_with_bullets(bullets).await;
        assert_eq!(storage.count().await, 3);

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");
        let mgr = SubscriptionManager::with_persist_path(
            "team".to_string(),
            Some(vec!["rust".to_string()]),
            path,
        );

        let removed = mgr.filter_cache(&storage).await.unwrap();
        assert_eq!(removed, 1); // python guide removed
        assert_eq!(storage.count().await, 2);
    }

    #[tokio::test]
    async fn test_filter_cache_empty_subscription_no_filter() {
        let bullets = vec![
            make_tagged_bullet("rust guide", vec!["rust"]),
            make_tagged_bullet("python guide", vec!["python"]),
        ];
        let storage = make_storage_with_bullets(bullets).await;

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");
        let mgr =
            SubscriptionManager::with_persist_path("team".to_string(), None, path);

        let removed = mgr.filter_cache(&storage).await.unwrap();
        assert_eq!(removed, 0);
        assert_eq!(storage.count().await, 2);
    }

    #[tokio::test]
    async fn test_filter_cache_all_match() {
        let bullets = vec![
            make_tagged_bullet("rust guide", vec!["rust"]),
            make_tagged_bullet("rust api", vec!["rust", "api"]),
        ];
        let storage = make_storage_with_bullets(bullets).await;

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");
        let mgr = SubscriptionManager::with_persist_path(
            "team".to_string(),
            Some(vec!["rust".to_string()]),
            path,
        );

        let removed = mgr.filter_cache(&storage).await.unwrap();
        assert_eq!(removed, 0);
        assert_eq!(storage.count().await, 2);
    }

    // ---- persistence tests ----

    #[tokio::test]
    async fn test_persist_writes_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("team-x").join("subscription.json");
        let mgr = SubscriptionManager::with_persist_path(
            "team-x".to_string(),
            Some(vec!["rust".to_string(), "api".to_string()]),
            path.clone(),
        );

        mgr.persist().await.unwrap();

        assert!(path.exists());
        let data = std::fs::read_to_string(&path).unwrap();
        let loaded: SubscriptionConfig =
            serde_json::from_str(&data).expect("parse persisted file");
        assert_eq!(
            loaded.subscribed_tags,
            vec!["rust".to_string(), "api".to_string()]
        );
        assert!(!loaded.auto_subscribe);
    }

    #[tokio::test]
    async fn test_load_restores_config() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");

        // Write a config file manually.
        let config = SubscriptionConfig {
            subscribed_tags: vec!["backend".to_string(), "infra".to_string()],
            auto_subscribe: true,
            tag_suggestions: vec!["monitoring".to_string()],
        };
        let data = serde_json::to_string_pretty(&config).unwrap();
        std::fs::write(&path, data).unwrap();

        // Load into a new manager.
        let mgr = SubscriptionManager::with_persist_path(
            "team".to_string(),
            None,
            path,
        );
        mgr.load().await.unwrap();

        let tags = mgr.get_subscribed_tags().await;
        assert_eq!(
            tags,
            vec!["backend".to_string(), "infra".to_string()]
        );
    }

    #[tokio::test]
    async fn test_load_nonexistent_file_keeps_defaults() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("nonexistent").join("subscription.json");

        let mgr = SubscriptionManager::with_persist_path(
            "team".to_string(),
            Some(vec!["initial".to_string()]),
            path,
        );

        // Load should succeed even if file does not exist.
        mgr.load().await.unwrap();

        // Config should remain unchanged.
        let tags = mgr.get_subscribed_tags().await;
        assert_eq!(tags, vec!["initial".to_string()]);
    }

    #[tokio::test]
    async fn test_persist_then_load_roundtrip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");

        // Create and persist.
        let mgr1 = SubscriptionManager::with_persist_path(
            "team".to_string(),
            Some(vec!["rust".to_string(), "api".to_string()]),
            path.clone(),
        );
        mgr1.persist().await.unwrap();

        // Create a new manager and load from the same path.
        let mgr2 = SubscriptionManager::with_persist_path(
            "team".to_string(),
            None,
            path,
        );
        mgr2.load().await.unwrap();

        let tags = mgr2.get_subscribed_tags().await;
        assert_eq!(tags, vec!["rust".to_string(), "api".to_string()]);
    }

    #[tokio::test]
    async fn test_subscribe_persists_automatically() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("subscription.json");

        let mgr = SubscriptionManager::with_persist_path(
            "team".to_string(),
            None,
            path.clone(),
        );

        mgr.subscribe(&["rust".to_string()]).await.unwrap();

        // File should exist and contain the subscribed tag.
        assert!(path.exists());
        let data = std::fs::read_to_string(&path).unwrap();
        let loaded: SubscriptionConfig =
            serde_json::from_str(&data).expect("parse");
        assert_eq!(loaded.subscribed_tags, vec!["rust".to_string()]);
    }
}
