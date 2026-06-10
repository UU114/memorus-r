//! Team cache storage with LRU eviction and background sync support.
//!
//! `TeamCacheStorage` implements `StorageBackend` and maintains a local
//! in-memory cache of team bullets, synced from ACE Server via
//! `AceSyncClient`.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use sha2::{Digest, Sha256};
use tokio::sync::RwLock;
use tracing::debug;

use memorus_core::error::MemoryError;

use crate::config::TeamConfig;
use crate::storage_backend::{MandatorySource, StorageBackend, TeamSearchResult};
use crate::sync_client::SyncResponse;
use crate::tombstone::{Tombstone, TOMBSTONE_TTL_DAYS};
use crate::types::TeamBullet;

/// LRU-like cache for team bullets with a size limit.
struct BulletCache {
    /// Map from content hash to TeamBullet.
    entries: HashMap<String, TeamBullet>,
    /// Access order tracking (most recently accessed at back).
    access_order: VecDeque<String>,
    /// Maximum capacity.
    capacity: usize,
}

#[allow(dead_code)]
impl BulletCache {
    /// Create a new cache with the given capacity.
    fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::with_capacity(capacity),
            access_order: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    /// Insert or update a bullet. Evicts LRU entry if at capacity.
    fn insert(&mut self, bullet: TeamBullet) {
        let hash = bullet.base.hash.clone();

        // If already present, remove the old access-order entry.
        if self.entries.contains_key(&hash) {
            self.access_order.retain(|h| h != &hash);
        } else if self.entries.len() >= self.capacity && self.capacity > 0 {
            // Evict LRU (front of deque).
            if let Some(evicted) = self.access_order.pop_front() {
                self.entries.remove(&evicted);
            }
        }

        self.entries.insert(hash.clone(), bullet);
        self.access_order.push_back(hash);
    }

    /// Remove a bullet by hash.
    fn remove(&mut self, hash: &str) -> Option<TeamBullet> {
        if let Some(bullet) = self.entries.remove(hash) {
            self.access_order.retain(|h| h != hash);
            Some(bullet)
        } else {
            None
        }
    }

    /// Get a bullet by hash (updates access order).
    fn get(&mut self, hash: &str) -> Option<&TeamBullet> {
        if self.entries.contains_key(hash) {
            self.access_order.retain(|h| h != hash);
            self.access_order.push_back(hash.to_string());
            self.entries.get(hash)
        } else {
            None
        }
    }

    /// Search bullets by keyword matching on content, tags, and key_entities.
    ///
    /// Scoring: count of query words that appear in the bullet content,
    /// tags, or key_entities, normalized by total query words.
    fn search(&self, query: &str, top_k: usize) -> Vec<TeamSearchResult> {
        let query_lower = query.to_lowercase();
        let query_words: Vec<&str> = query_lower.split_whitespace().collect();
        if query_words.is_empty() {
            return Vec::new();
        }

        let mut results: Vec<TeamSearchResult> = self
            .entries
            .values()
            .filter_map(|tb| {
                let content_lower = tb.base.content.to_lowercase();
                let tags_lower: Vec<String> =
                    tb.base.tags.iter().map(|t| t.to_lowercase()).collect();
                let entities_lower: Vec<String> = tb
                    .base
                    .key_entities
                    .iter()
                    .map(|e| e.to_lowercase())
                    .collect();

                let matched = query_words
                    .iter()
                    .filter(|w| {
                        content_lower.contains(*w)
                            || tags_lower.iter().any(|t| t.contains(*w))
                            || entities_lower.iter().any(|e| e.contains(*w))
                    })
                    .count();

                if matched > 0 {
                    let score = matched as f64 / query_words.len() as f64;
                    // Carry the TYPED enforcement and the provenance stamped at
                    // insert time (Synced/Verified for sync, LocalAuthored for
                    // locally-created). The merge gate trusts this, never the
                    // freeform metadata map.
                    Some(TeamSearchResult::with_provenance(
                        tb.base.clone(),
                        score,
                        tb.enforcement.clone(),
                        tb.provenance,
                    ))
                } else {
                    None
                }
            })
            .collect();

        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(top_k);
        results
    }

    /// Number of cached entries.
    fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether cache is empty.
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Get all bullets (for persistence).
    fn all_bullets(&self) -> Vec<&TeamBullet> {
        self.entries.values().collect()
    }

    /// Replace all cache contents with new bullets (for full sync recovery /
    /// persistence load). Re-stamps `Synced` provenance: cache content is
    /// server-/disk-sourced and must not be trusted for Mandatory enforcement
    /// without per-bullet verification — defense-in-depth so a disk-cache loader
    /// can never preserve a forged `LocalAuthored` stamp into the trust gate.
    fn replace_all(&mut self, bullets: Vec<TeamBullet>) {
        self.entries.clear();
        self.access_order.clear();
        for mut bullet in bullets {
            bullet.provenance = MandatorySource::Synced;
            self.insert(bullet);
        }
    }
}

/// Team cache storage with background sync support.
pub struct TeamCacheStorage {
    cache: Arc<RwLock<BulletCache>>,
    config: TeamConfig,
    last_sync: Arc<RwLock<Option<DateTime<Utc>>>>,
    /// Active tombstones tracking deleted bullets.
    tombstones: Arc<RwLock<HashMap<String, Tombstone>>>,
}

impl TeamCacheStorage {
    /// Create a new TeamCacheStorage with the given config.
    pub fn new(config: TeamConfig) -> Self {
        let capacity = config.cache_limit;
        Self {
            cache: Arc::new(RwLock::new(BulletCache::new(capacity))),
            config,
            last_sync: Arc::new(RwLock::new(None)),
            tombstones: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Apply a sync response to the cache.
    ///
    /// Handles updates, deletions (from `deleted` field), and tombstones.
    /// Server wins strategy: server data always overwrites local data.
    pub async fn apply_sync(&self, response: SyncResponse) {
        let mut cache = self.cache.write().await;

        let updated_count = response.updated.len();
        let deleted_count = response.deleted.len();
        let tombstone_count = response.tombstones.len();

        // Apply updates (server wins: insert overwrites any existing entry).
        for mut bullet in response.updated {
            // TRUST BOUNDARY: a synced bullet's provenance is NEVER taken from
            // the wire — an attacker could otherwise claim `LocalAuthored` to
            // launder a forged Mandatory bullet through the cache. Stamp
            // `Synced`; the merge gate honors a Synced Mandatory bullet only once
            // a per-bullet HMAC upgrades it to `Verified` (transport milestone).
            // In no-key mode it stays demoted to advisory — fail-closed.
            bullet.provenance = MandatorySource::Synced;
            cache.insert(bullet);
        }
        // Apply deletions from the `deleted` field (backward compat).
        for hash in &response.deleted {
            cache.remove(hash);
        }

        // Apply tombstones from server.
        if !response.tombstones.is_empty() {
            let mut tombstones = self.tombstones.write().await;
            for ts in &response.tombstones {
                cache.remove(&ts.hash);
                tombstones.insert(ts.hash.clone(), ts.clone());
            }
        }

        // Update last sync time.
        let mut last_sync = self.last_sync.write().await;
        *last_sync = Some(response.server_time);

        debug!(
            cached = cache.len(),
            updated = updated_count,
            deleted = deleted_count,
            tombstones = tombstone_count,
            "applied sync response"
        );
    }

    /// Apply tombstones to the cache, removing matching bullets and
    /// storing the tombstone records.
    pub async fn apply_tombstones(&self, new_tombstones: Vec<Tombstone>) {
        let mut cache = self.cache.write().await;
        let mut tombstones = self.tombstones.write().await;

        let count = new_tombstones.len();
        for ts in new_tombstones {
            cache.remove(&ts.hash);
            tombstones.insert(ts.hash.clone(), ts);
        }

        debug!(applied = count, "applied tombstones");
    }

    /// Remove expired tombstones (older than TTL days).
    ///
    /// Returns the number of tombstones cleaned up.
    pub async fn cleanup_expired_tombstones(&self) -> usize {
        self.cleanup_expired_tombstones_with_ttl(TOMBSTONE_TTL_DAYS)
            .await
    }

    /// Remove expired tombstones with a custom TTL.
    ///
    /// Returns the number of tombstones cleaned up.
    pub async fn cleanup_expired_tombstones_with_ttl(&self, ttl_days: i64) -> usize {
        let mut tombstones = self.tombstones.write().await;
        let before = tombstones.len();
        tombstones.retain(|_, ts| !ts.is_expired(ttl_days));
        let removed = before - tombstones.len();

        if removed > 0 {
            debug!(removed = removed, remaining = tombstones.len(), "cleaned up expired tombstones");
        }

        removed
    }

    /// Compute a checksum over all cached bullet hashes.
    ///
    /// The checksum is a SHA-256 hex digest of all bullet hashes
    /// sorted alphabetically and concatenated.
    pub async fn compute_checksum(&self) -> String {
        let cache = self.cache.read().await;
        let mut hashes: Vec<&String> = cache.entries.keys().collect();
        hashes.sort();

        let mut hasher = Sha256::new();
        for h in &hashes {
            hasher.update(h.as_bytes());
        }
        format!("{:x}", hasher.finalize())
    }

    /// Replace the entire cache with new bullets (for full sync recovery).
    ///
    /// This discards all current entries and replaces them with the
    /// provided bullets. Used when a full sync check detects inconsistency.
    pub async fn replace_cache(&self, bullets: Vec<TeamBullet>) {
        let mut cache = self.cache.write().await;
        let old_count = cache.len();
        cache.replace_all(bullets);

        debug!(
            old_count = old_count,
            new_count = cache.len(),
            "replaced cache contents (full sync recovery)"
        );
    }

    /// Get the number of cached bullets.
    pub async fn count(&self) -> usize {
        self.cache.read().await.len()
    }

    /// Get the number of active tombstones.
    pub async fn tombstone_count(&self) -> usize {
        self.tombstones.read().await.len()
    }

    /// Check if a hash has an active tombstone.
    pub async fn has_tombstone(&self, hash: &str) -> bool {
        self.tombstones.read().await.contains_key(hash)
    }

    /// Get the last sync timestamp.
    pub async fn last_sync_time(&self) -> Option<DateTime<Utc>> {
        *self.last_sync.read().await
    }

    /// Get current cache size.
    pub async fn cache_size(&self) -> usize {
        self.cache.read().await.len()
    }

    /// Get the team config.
    pub fn config(&self) -> &TeamConfig {
        &self.config
    }

    /// Get all cached bullets (for persistence).
    pub async fn all_bullets(&self) -> Vec<TeamBullet> {
        let cache = self.cache.read().await;
        cache.all_bullets().into_iter().cloned().collect()
    }
}

#[async_trait]
impl StorageBackend for TeamCacheStorage {
    async fn search(
        &self,
        query: &str,
        top_k: usize,
    ) -> Result<Vec<TeamSearchResult>, MemoryError> {
        let cache = self.cache.read().await;
        Ok(cache.search(query, top_k))
    }

    fn name(&self) -> &str {
        "team-cache"
    }

    fn is_available(&self) -> bool {
        // Available when config has valid server_url and team_id.
        !self.config.server_url.is_empty() && !self.config.team_id.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Enforcement, GovernanceTier};
    use memorus_core::models::bullet::BulletMetadata;

    /// Helper to create a TeamBullet with the given content.
    fn make_team_bullet(content: &str) -> TeamBullet {
        let base = BulletMetadata::new(content.to_string());
        TeamBullet::from_bullet(
            base,
            "test-author".to_string(),
            Enforcement::Suggested,
            GovernanceTier::L1Auto,
        )
    }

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

    // --- BulletCache unit tests ---

    #[test]
    fn test_cache_new() {
        let cache = BulletCache::new(100);
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn test_cache_insert_and_len() {
        let mut cache = BulletCache::new(10);
        let b1 = make_team_bullet("bullet one");
        let b2 = make_team_bullet("bullet two");

        cache.insert(b1);
        assert_eq!(cache.len(), 1);
        assert!(!cache.is_empty());

        cache.insert(b2);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn test_cache_insert_duplicate_updates() {
        let mut cache = BulletCache::new(10);
        let b1 = make_team_bullet("same content");
        let hash = b1.base.hash.clone();
        cache.insert(b1);
        assert_eq!(cache.len(), 1);

        // Insert again with same hash should replace, not add.
        let b2 = make_team_bullet("same content");
        cache.insert(b2);
        assert_eq!(cache.len(), 1);
        assert!(cache.entries.contains_key(&hash));
    }

    #[test]
    fn test_cache_lru_eviction() {
        let mut cache = BulletCache::new(3);

        let b1 = make_team_bullet("first bullet");
        let b2 = make_team_bullet("second bullet");
        let b3 = make_team_bullet("third bullet");
        let b4 = make_team_bullet("fourth bullet");

        let hash1 = b1.base.hash.clone();
        let hash4 = b4.base.hash.clone();

        cache.insert(b1);
        cache.insert(b2);
        cache.insert(b3);
        assert_eq!(cache.len(), 3);

        // Inserting b4 should evict b1 (LRU).
        cache.insert(b4);
        assert_eq!(cache.len(), 3);
        assert!(!cache.entries.contains_key(&hash1), "b1 should be evicted");
        assert!(
            cache.entries.contains_key(&hash4),
            "b4 should be present"
        );
    }

    #[test]
    fn test_cache_get_updates_lru_order() {
        let mut cache = BulletCache::new(3);

        let b1 = make_team_bullet("first");
        let b2 = make_team_bullet("second");
        let b3 = make_team_bullet("third");

        let hash1 = b1.base.hash.clone();
        let hash2 = b2.base.hash.clone();

        cache.insert(b1);
        cache.insert(b2);
        cache.insert(b3);

        // Access b1 to move it to MRU position.
        assert!(cache.get(&hash1).is_some());

        // Now inserting b4 should evict b2 (now the LRU), not b1.
        let b4 = make_team_bullet("fourth");
        cache.insert(b4);
        assert_eq!(cache.len(), 3);
        assert!(
            cache.entries.contains_key(&hash1),
            "b1 was accessed, should NOT be evicted"
        );
        assert!(
            !cache.entries.contains_key(&hash2),
            "b2 is now LRU, should be evicted"
        );
    }

    #[test]
    fn test_cache_get_nonexistent() {
        let mut cache = BulletCache::new(10);
        assert!(cache.get("nonexistent-hash").is_none());
    }

    #[test]
    fn test_cache_remove() {
        let mut cache = BulletCache::new(10);
        let b = make_team_bullet("to be removed");
        let hash = b.base.hash.clone();

        cache.insert(b);
        assert_eq!(cache.len(), 1);

        let removed = cache.remove(&hash);
        assert!(removed.is_some());
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn test_cache_remove_nonexistent() {
        let mut cache = BulletCache::new(10);
        let removed = cache.remove("nonexistent");
        assert!(removed.is_none());
    }

    #[test]
    fn test_cache_search_keyword_match() {
        let mut cache = BulletCache::new(100);
        cache.insert(make_team_bullet("use feature flags for deployment"));
        cache.insert(make_team_bullet("always write unit tests"));
        cache.insert(make_team_bullet("feature branch naming convention"));

        let results = cache.search("feature", 10);
        assert_eq!(results.len(), 2);
        // Both should have score = 1.0 (1 word matched / 1 word query).
        for r in &results {
            assert!((r.score - 1.0).abs() < f64::EPSILON);
        }
    }

    #[test]
    fn test_cache_search_multi_word() {
        let mut cache = BulletCache::new(100);
        cache.insert(make_team_bullet("use feature flags for deployment"));
        cache.insert(make_team_bullet("deployment pipeline configuration"));

        let results = cache.search("feature deployment", 10);
        // "use feature flags for deployment" matches both words -> score 1.0
        // "deployment pipeline configuration" matches 1 of 2 -> score 0.5
        assert_eq!(results.len(), 2);
        assert!((results[0].score - 1.0).abs() < f64::EPSILON);
        assert!((results[1].score - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_cache_search_no_match() {
        let mut cache = BulletCache::new(100);
        cache.insert(make_team_bullet("use feature flags"));

        let results = cache.search("kubernetes", 10);
        assert!(results.is_empty());
    }

    #[test]
    fn test_cache_search_empty_query() {
        let mut cache = BulletCache::new(100);
        cache.insert(make_team_bullet("something"));

        let results = cache.search("", 10);
        assert!(results.is_empty());
    }

    #[test]
    fn test_cache_search_by_tags() {
        let mut cache = BulletCache::new(100);
        cache.insert(make_tagged_bullet("some bullet content", vec!["rust", "testing"]));
        cache.insert(make_tagged_bullet("another bullet", vec!["python"]));

        let results = cache.search("rust", 10);
        assert_eq!(results.len(), 1);
        assert!(results[0].bullet.content.contains("some bullet"));
    }

    #[test]
    fn test_cache_search_top_k_limit() {
        let mut cache = BulletCache::new(100);
        for i in 0..10 {
            cache.insert(make_team_bullet(&format!("rule number {i} about testing")));
        }

        let results = cache.search("testing", 3);
        assert_eq!(results.len(), 3);
    }

    #[test]
    fn test_cache_all_bullets() {
        let mut cache = BulletCache::new(10);
        cache.insert(make_team_bullet("alpha"));
        cache.insert(make_team_bullet("beta"));
        cache.insert(make_team_bullet("gamma"));

        let all = cache.all_bullets();
        assert_eq!(all.len(), 3);
    }

    #[test]
    fn test_cache_replace_all() {
        let mut cache = BulletCache::new(10);
        cache.insert(make_team_bullet("old one"));
        cache.insert(make_team_bullet("old two"));
        assert_eq!(cache.len(), 2);

        let new_bullets = vec![
            make_team_bullet("new alpha"),
            make_team_bullet("new beta"),
            make_team_bullet("new gamma"),
        ];
        cache.replace_all(new_bullets);
        assert_eq!(cache.len(), 3);

        // Old entries should be gone.
        let results = cache.search("old", 10);
        assert!(results.is_empty());

        // New entries should be present.
        let results = cache.search("new", 10);
        assert_eq!(results.len(), 3);
    }

    // --- TeamCacheStorage integration tests ---

    #[tokio::test]
    async fn test_storage_creation() {
        let config = TeamConfig {
            server_url: "https://ace.example.com".to_string(),
            team_id: "test-team".to_string(),
            ..TeamConfig::default()
        };

        let storage = TeamCacheStorage::new(config);
        assert_eq!(storage.cache_size().await, 0);
        assert!(storage.last_sync_time().await.is_none());
        assert_eq!(storage.config().team_id, "test-team");
    }

    #[tokio::test]
    async fn test_storage_name() {
        let storage = TeamCacheStorage::new(TeamConfig::default());
        assert_eq!(storage.name(), "team-cache");
    }

    #[tokio::test]
    async fn test_storage_is_available_with_valid_config() {
        let config = TeamConfig {
            server_url: "https://ace.example.com".to_string(),
            team_id: "my-team".to_string(),
            ..TeamConfig::default()
        };
        let storage = TeamCacheStorage::new(config);
        assert!(storage.is_available());
    }

    #[tokio::test]
    async fn test_storage_is_not_available_empty_url() {
        let config = TeamConfig {
            server_url: String::new(),
            team_id: "my-team".to_string(),
            ..TeamConfig::default()
        };
        let storage = TeamCacheStorage::new(config);
        assert!(!storage.is_available());
    }

    #[tokio::test]
    async fn test_storage_is_not_available_empty_team_id() {
        let config = TeamConfig {
            server_url: "https://ace.example.com".to_string(),
            team_id: String::new(),
            ..TeamConfig::default()
        };
        let storage = TeamCacheStorage::new(config);
        assert!(!storage.is_available());
    }

    #[tokio::test]
    async fn test_apply_sync_updates() {
        let config = TeamConfig {
            server_url: "https://ace.example.com".to_string(),
            team_id: "team".to_string(),
            ..TeamConfig::default()
        };
        let storage = TeamCacheStorage::new(config);

        let b1 = make_team_bullet("rule one");
        let b2 = make_team_bullet("rule two");
        let server_time = Utc::now();

        let response = SyncResponse {
            updated: vec![b1, b2],
            deleted: Vec::new(),
            server_time,
            tombstones: Vec::new(),
            checksum: None,
        };

        storage.apply_sync(response).await;
        assert_eq!(storage.cache_size().await, 2);
        assert!(storage.last_sync_time().await.is_some());
    }

    #[tokio::test]
    async fn test_apply_sync_deletions() {
        let config = TeamConfig {
            server_url: "https://ace.example.com".to_string(),
            team_id: "team".to_string(),
            ..TeamConfig::default()
        };
        let storage = TeamCacheStorage::new(config);

        let b1 = make_team_bullet("will be deleted");
        let hash1 = b1.base.hash.clone();
        let b2 = make_team_bullet("will remain");

        // First sync: add two bullets.
        let resp1 = SyncResponse {
            updated: vec![b1, b2],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(resp1).await;
        assert_eq!(storage.cache_size().await, 2);

        // Second sync: delete one.
        let resp2 = SyncResponse {
            updated: Vec::new(),
            deleted: vec![hash1],
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(resp2).await;
        assert_eq!(storage.cache_size().await, 1);
    }

    #[tokio::test]
    async fn test_apply_sync_updates_last_sync_time() {
        let storage = TeamCacheStorage::new(TeamConfig::default());
        assert!(storage.last_sync_time().await.is_none());

        let server_time = Utc::now();
        let response = SyncResponse {
            updated: Vec::new(),
            deleted: Vec::new(),
            server_time,
            tombstones: Vec::new(),
            checksum: None,
        };

        storage.apply_sync(response).await;
        let last = storage.last_sync_time().await.unwrap();
        assert_eq!(last, server_time);
    }

    #[tokio::test]
    async fn test_storage_search() {
        let config = TeamConfig {
            server_url: "https://ace.example.com".to_string(),
            team_id: "team".to_string(),
            ..TeamConfig::default()
        };
        let storage = TeamCacheStorage::new(config);

        let response = SyncResponse {
            updated: vec![
                make_team_bullet("use feature flags for safe deployment"),
                make_team_bullet("write unit tests for all modules"),
                make_team_bullet("feature branch naming convention"),
            ],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(response).await;

        let results = storage.search("feature", 10).await.unwrap();
        assert_eq!(results.len(), 2);
    }

    #[tokio::test]
    async fn test_storage_cache_size() {
        let storage = TeamCacheStorage::new(TeamConfig::default());
        assert_eq!(storage.cache_size().await, 0);

        let response = SyncResponse {
            updated: vec![
                make_team_bullet("bullet a"),
                make_team_bullet("bullet b"),
            ],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(response).await;
        assert_eq!(storage.cache_size().await, 2);
    }

    #[tokio::test]
    async fn test_lru_eviction_through_storage() {
        let config = TeamConfig {
            cache_limit: 3,
            ..TeamConfig::default()
        };
        let storage = TeamCacheStorage::new(config);

        // Insert 4 bullets into a cache of capacity 3.
        let response = SyncResponse {
            updated: vec![
                make_team_bullet("one"),
                make_team_bullet("two"),
                make_team_bullet("three"),
                make_team_bullet("four"),
            ],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(response).await;

        // Cache should only hold 3 items (one was evicted).
        assert_eq!(storage.cache_size().await, 3);
    }

    #[tokio::test]
    async fn test_all_bullets() {
        let storage = TeamCacheStorage::new(TeamConfig::default());

        let response = SyncResponse {
            updated: vec![
                make_team_bullet("x"),
                make_team_bullet("y"),
                make_team_bullet("z"),
            ],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(response).await;

        let all = storage.all_bullets().await;
        assert_eq!(all.len(), 3);
    }

    #[tokio::test]
    async fn test_concurrent_reads_do_not_block() {
        let config = TeamConfig {
            server_url: "https://ace.example.com".to_string(),
            team_id: "team".to_string(),
            ..TeamConfig::default()
        };
        let storage = Arc::new(TeamCacheStorage::new(config));

        // Populate cache.
        let response = SyncResponse {
            updated: vec![
                make_team_bullet("concurrent test bullet alpha"),
                make_team_bullet("concurrent test bullet beta"),
            ],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(response).await;

        // Spawn multiple concurrent reads.
        let mut handles = Vec::new();
        for _ in 0..5 {
            let s = Arc::clone(&storage);
            handles.push(tokio::spawn(async move {
                s.search("concurrent", 10).await.unwrap()
            }));
        }

        for handle in handles {
            let results = handle.await.unwrap();
            assert_eq!(results.len(), 2);
        }
    }

    // --- Tombstone integration tests ---

    #[tokio::test]
    async fn test_apply_tombstones() {
        let storage = TeamCacheStorage::new(TeamConfig::default());

        let b1 = make_team_bullet("to be tombstoned");
        let hash1 = b1.base.hash.clone();
        let b2 = make_team_bullet("stays alive");

        // Populate cache.
        let resp = SyncResponse {
            updated: vec![b1, b2],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(resp).await;
        assert_eq!(storage.count().await, 2);

        // Apply tombstone.
        storage
            .apply_tombstones(vec![Tombstone::new(hash1.clone())])
            .await;

        assert_eq!(storage.count().await, 1);
        assert!(storage.has_tombstone(&hash1).await);
        assert_eq!(storage.tombstone_count().await, 1);
    }

    #[tokio::test]
    async fn test_sync_with_tombstones() {
        let storage = TeamCacheStorage::new(TeamConfig::default());

        let b1 = make_team_bullet("bullet one for tombstone");
        let hash1 = b1.base.hash.clone();

        // First sync: add bullet.
        let resp1 = SyncResponse {
            updated: vec![b1],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(resp1).await;
        assert_eq!(storage.count().await, 1);

        // Second sync: tombstone arrives.
        let resp2 = SyncResponse {
            updated: Vec::new(),
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: vec![Tombstone::new(hash1.clone())],
            checksum: None,
        };
        storage.apply_sync(resp2).await;
        assert_eq!(storage.count().await, 0);
        assert!(storage.has_tombstone(&hash1).await);
    }

    #[tokio::test]
    async fn test_cleanup_expired_tombstones() {
        let storage = TeamCacheStorage::new(TeamConfig::default());

        // Add an "old" tombstone (simulate 100 days ago).
        let old_time = Utc::now() - chrono::TimeDelta::days(100);
        let old_ts = Tombstone::with_time("old_hash".to_string(), old_time);

        // Add a "fresh" tombstone.
        let fresh_ts = Tombstone::new("fresh_hash".to_string());

        storage
            .apply_tombstones(vec![old_ts, fresh_ts])
            .await;
        assert_eq!(storage.tombstone_count().await, 2);

        // Cleanup with default TTL (90 days).
        let removed = storage.cleanup_expired_tombstones().await;
        assert_eq!(removed, 1);
        assert_eq!(storage.tombstone_count().await, 1);
        assert!(!storage.has_tombstone("old_hash").await);
        assert!(storage.has_tombstone("fresh_hash").await);
    }

    #[tokio::test]
    async fn test_cleanup_expired_tombstones_custom_ttl() {
        let storage = TeamCacheStorage::new(TeamConfig::default());

        let ts = Tombstone::with_time(
            "hash1".to_string(),
            Utc::now() - chrono::TimeDelta::days(5),
        );
        storage.apply_tombstones(vec![ts]).await;

        // TTL of 10 days: should NOT remove.
        let removed = storage.cleanup_expired_tombstones_with_ttl(10).await;
        assert_eq!(removed, 0);
        assert_eq!(storage.tombstone_count().await, 1);

        // TTL of 3 days: should remove.
        let removed = storage.cleanup_expired_tombstones_with_ttl(3).await;
        assert_eq!(removed, 1);
        assert_eq!(storage.tombstone_count().await, 0);
    }

    #[tokio::test]
    async fn test_compute_checksum_empty() {
        let storage = TeamCacheStorage::new(TeamConfig::default());
        let checksum = storage.compute_checksum().await;
        // SHA-256 of empty input.
        assert!(!checksum.is_empty());
        assert_eq!(checksum.len(), 64); // SHA-256 hex = 64 chars.
    }

    #[tokio::test]
    async fn test_compute_checksum_deterministic() {
        let storage = TeamCacheStorage::new(TeamConfig::default());

        let resp = SyncResponse {
            updated: vec![
                make_team_bullet("alpha rule"),
                make_team_bullet("beta rule"),
            ],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(resp).await;

        let checksum1 = storage.compute_checksum().await;
        let checksum2 = storage.compute_checksum().await;
        assert_eq!(checksum1, checksum2);
    }

    #[tokio::test]
    async fn test_compute_checksum_changes_with_content() {
        let storage = TeamCacheStorage::new(TeamConfig::default());

        let b1 = make_team_bullet("first rule");
        let resp1 = SyncResponse {
            updated: vec![b1],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(resp1).await;
        let checksum1 = storage.compute_checksum().await;

        let b2 = make_team_bullet("second rule");
        let resp2 = SyncResponse {
            updated: vec![b2],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(resp2).await;
        let checksum2 = storage.compute_checksum().await;

        assert_ne!(checksum1, checksum2);
    }

    #[tokio::test]
    async fn test_replace_cache() {
        let storage = TeamCacheStorage::new(TeamConfig::default());

        // Populate initial cache.
        let resp = SyncResponse {
            updated: vec![
                make_team_bullet("old alpha"),
                make_team_bullet("old beta"),
            ],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(resp).await;
        assert_eq!(storage.count().await, 2);

        // Replace with new set.
        let new_bullets = vec![
            make_team_bullet("new one"),
            make_team_bullet("new two"),
            make_team_bullet("new three"),
        ];
        storage.replace_cache(new_bullets).await;
        assert_eq!(storage.count().await, 3);

        // Old bullets should be gone.
        let results = storage.search("old", 10).await.unwrap();
        assert!(results.is_empty());

        // New bullets should be present.
        let results = storage.search("new", 10).await.unwrap();
        assert_eq!(results.len(), 3);
    }

    #[tokio::test]
    async fn test_count_method() {
        let storage = TeamCacheStorage::new(TeamConfig::default());
        assert_eq!(storage.count().await, 0);

        let resp = SyncResponse {
            updated: vec![
                make_team_bullet("a"),
                make_team_bullet("b"),
                make_team_bullet("c"),
            ],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(resp).await;
        assert_eq!(storage.count().await, 3);
    }

    #[tokio::test]
    async fn test_server_wins_conflict() {
        let storage = TeamCacheStorage::new(TeamConfig::default());

        // Initial sync: add a bullet.
        let b1 = make_team_bullet("original content");
        let hash = b1.base.hash.clone();

        let resp1 = SyncResponse {
            updated: vec![b1],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(resp1).await;
        assert_eq!(storage.count().await, 1);

        // Server sends update with same hash -- server wins.
        let mut b2 = make_team_bullet("original content"); // same hash
        b2.upvotes = 10; // modified field
        assert_eq!(b2.base.hash, hash);

        let resp2 = SyncResponse {
            updated: vec![b2],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(resp2).await;
        assert_eq!(storage.count().await, 1);

        // Verify the server version is in cache.
        let all = storage.all_bullets().await;
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].upvotes, 10);
    }

    #[tokio::test]
    async fn test_tombstone_prevents_reappearance() {
        let storage = TeamCacheStorage::new(TeamConfig::default());

        let b1 = make_team_bullet("will be tombstoned");
        let hash1 = b1.base.hash.clone();

        // Add and tombstone.
        let resp1 = SyncResponse {
            updated: vec![b1.clone()],
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        };
        storage.apply_sync(resp1).await;

        storage
            .apply_tombstones(vec![Tombstone::new(hash1.clone())])
            .await;
        assert_eq!(storage.count().await, 0);
        assert!(storage.has_tombstone(&hash1).await);
    }
}
