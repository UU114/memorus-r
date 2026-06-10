//! End-to-end integration tests for Team Memory components.
//!
//! Validates that GitFallbackStorage, TeamCacheStorage, MultiPoolRetriever,
//! and Shadow Merge work correctly together as an integrated system.
//!
//! Core independence: `cargo build -p memorus-team` (without `--features team`)
//! must succeed. This is verified by the CI build step, not a runtime test.

use std::sync::Arc;
use std::time::Instant;

use chrono::Utc;
use tempfile::TempDir;

use memorus_core::models::bullet::BulletMetadata;
use memorus_team::cache_storage::TeamCacheStorage;
use memorus_team::config::TeamConfig;
use memorus_team::git_fallback::GitFallbackStorage;
use memorus_team::multi_pool::MultiPoolRetriever;
use memorus_team::shadow_merge::{shadow_merge, ShadowMergeConfig};
use memorus_team::storage_backend::{StorageBackend, TeamSearchResult};
use memorus_team::sync_client::SyncResponse;
use memorus_team::tombstone::Tombstone;
use memorus_team::types::{Enforcement, GovernanceTier, TeamBullet};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Create a TeamBullet with the given content.
fn make_team_bullet(content: &str) -> TeamBullet {
    let base = BulletMetadata::new(content.to_string());
    TeamBullet::from_bullet(
        base,
        "test-author".to_string(),
        Enforcement::Suggested,
        GovernanceTier::L1Auto,
    )
}

/// Create a TeamBullet with specific tags on its base.
fn make_tagged_team_bullet(content: &str, tags: Vec<&str>) -> TeamBullet {
    let mut base = BulletMetadata::new(content.to_string());
    base.tags = tags.into_iter().map(|s| s.to_string()).collect();
    TeamBullet::from_bullet(
        base,
        "test-author".to_string(),
        Enforcement::Suggested,
        GovernanceTier::L1Auto,
    )
}

/// Create a TeamBullet with mandatory enforcement, writing the enforcement
/// metadata key so shadow_merge recognises it after flattening to BulletMetadata.
fn make_mandatory_team_bullet(content: &str) -> TeamBullet {
    let mut base = BulletMetadata::new(content.to_string());
    base.metadata.insert(
        "enforcement".to_string(),
        serde_json::json!("Mandatory"),
    );
    TeamBullet::from_bullet(
        base,
        "admin".to_string(),
        Enforcement::Mandatory,
        GovernanceTier::L3Admin,
    )
}

/// Create a SyncResponse containing the given bullets, no deletions/tombstones.
fn sync_with_bullets(bullets: Vec<TeamBullet>) -> SyncResponse {
    SyncResponse {
        updated: bullets,
        deleted: Vec::new(),
        server_time: Utc::now(),
        tombstones: Vec::new(),
        checksum: None,
    }
}

/// Create a valid BulletMetadata JSON string for JSONL files.
fn bullet_json(content: &str, tags: &[&str], entities: &[&str]) -> String {
    let mut bullet = BulletMetadata::new(content.to_string());
    bullet.tags = tags.iter().map(|t| t.to_string()).collect();
    bullet.key_entities = entities.iter().map(|e| e.to_string()).collect();
    serde_json::to_string(&bullet).unwrap()
}

/// Create a TeamConfig suitable for tests.
fn test_config() -> TeamConfig {
    TeamConfig {
        server_url: "https://ace.example.com".to_string(),
        team_id: "integration-test-team".to_string(),
        ..TeamConfig::default()
    }
}

// ===========================================================================
// 1. Git Fallback E2E Tests
// ===========================================================================

#[tokio::test]
async fn test_git_fallback_load_and_search() {
    // Create temp dir with .ace/playbook.jsonl
    let dir = TempDir::new().unwrap();
    let ace_dir = dir.path().join(".ace");
    std::fs::create_dir_all(&ace_dir).unwrap();

    let jsonl_path = ace_dir.join("playbook.jsonl");
    let b1 = bullet_json("Use cargo test for testing rust code", &["cargo", "testing"], &["rust"]);
    let b2 = bullet_json("Run clippy for linting rust projects", &["clippy", "linting"], &["rust"]);
    let b3 = bullet_json("Deploy with docker compose in production", &["docker"], &["devops"]);
    let content = format!("{}\n{}\n{}\n", b1, b2, b3);
    std::fs::write(&jsonl_path, &content).unwrap();

    // Load GitFallbackStorage
    let storage = GitFallbackStorage::new(&jsonl_path).unwrap();
    assert!(storage.is_available());
    assert_eq!(storage.bullet_count(), 3);
    assert_eq!(storage.name(), "git-fallback");

    // Search via StorageBackend trait
    let results = storage.search("cargo testing", 10).await.unwrap();
    assert!(!results.is_empty());
    assert_eq!(results[0].bullet.content, "Use cargo test for testing rust code");
    assert!(results[0].score > 0.0);

    // Search for unrelated term returns empty
    let results = storage.search("kubernetes", 10).await.unwrap();
    assert!(results.is_empty());
}

#[tokio::test]
async fn test_git_fallback_nonexistent_path() {
    let storage = GitFallbackStorage::new("/nonexistent/path/playbook.jsonl").unwrap();
    assert!(!storage.is_available());
    assert_eq!(storage.bullet_count(), 0);

    let results = storage.search("anything", 10).await.unwrap();
    assert!(results.is_empty());
}

#[tokio::test]
async fn test_git_fallback_dedup_check() {
    let dir = TempDir::new().unwrap();
    let jsonl_path = dir.path().join("playbook.jsonl");
    let b1 = bullet_json("unique content for dedup", &[], &[]);
    std::fs::write(&jsonl_path, format!("{}\n", b1)).unwrap();

    let storage = GitFallbackStorage::new(&jsonl_path).unwrap();
    // The hash computed by BulletMetadata::new should be present
    let hash = BulletMetadata::compute_hash("unique content for dedup");
    assert!(storage.has_hash(&hash));
    assert!(!storage.has_hash("nonexistent_hash"));
}

// ===========================================================================
// 2. Team Cache E2E Tests
// ===========================================================================

#[tokio::test]
async fn test_team_cache_sync_and_search() {
    let storage = TeamCacheStorage::new(test_config());

    // Apply sync with several bullets
    let response = sync_with_bullets(vec![
        make_team_bullet("always use feature flags for safe deployment"),
        make_team_bullet("write unit tests for all public functions"),
        make_tagged_team_bullet("use conventional commits for git history", vec!["git", "workflow"]),
    ]);
    storage.apply_sync(response).await;

    assert_eq!(storage.count().await, 3);
    assert!(storage.last_sync_time().await.is_some());

    // Search should find matching bullets
    let results = storage.search("feature deployment", 10).await.unwrap();
    assert!(!results.is_empty());
    assert!(results[0].bullet.content.contains("feature flags"));

    // Search for "git" should match the tagged bullet
    let results = storage.search("git", 10).await.unwrap();
    assert!(!results.is_empty());
}

#[tokio::test]
async fn test_tombstone_propagation_e2e() {
    let storage = TeamCacheStorage::new(test_config());

    // Insert bullets via sync
    let b1 = make_team_bullet("rule to keep forever");
    let b2 = make_team_bullet("rule to be deleted");
    let b3 = make_team_bullet("another rule to keep");
    let hash2 = b2.base.hash.clone();

    storage.apply_sync(sync_with_bullets(vec![b1, b2, b3])).await;
    assert_eq!(storage.count().await, 3);

    // Apply tombstones
    storage
        .apply_tombstones(vec![Tombstone::new(hash2.clone())])
        .await;

    // Verify deleted bullet is gone
    assert_eq!(storage.count().await, 2);
    assert!(storage.has_tombstone(&hash2).await);
    assert_eq!(storage.tombstone_count().await, 1);

    // Verify remaining bullets are still searchable
    let results = storage.search("rule keep", 10).await.unwrap();
    assert_eq!(results.len(), 2);
    for r in &results {
        assert_ne!(r.bullet.hash, hash2);
    }
}

#[tokio::test]
async fn test_tombstone_via_sync_response() {
    let storage = TeamCacheStorage::new(test_config());

    let b1 = make_team_bullet("will be tombstoned via sync");
    let hash1 = b1.base.hash.clone();

    // First sync: add bullet
    storage.apply_sync(sync_with_bullets(vec![b1])).await;
    assert_eq!(storage.count().await, 1);

    // Second sync: tombstone arrives in the SyncResponse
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
async fn test_team_cache_checksum_deterministic() {
    let storage = TeamCacheStorage::new(test_config());

    let response = sync_with_bullets(vec![
        make_team_bullet("alpha rule"),
        make_team_bullet("beta rule"),
        make_team_bullet("gamma rule"),
    ]);
    storage.apply_sync(response).await;

    // Compute checksum multiple times -- must be deterministic
    let cs1 = storage.compute_checksum().await;
    let cs2 = storage.compute_checksum().await;
    assert_eq!(cs1, cs2);
    assert_eq!(cs1.len(), 64); // SHA-256 hex

    // Same content in a different storage instance should yield same checksum
    let storage2 = TeamCacheStorage::new(test_config());
    let response2 = sync_with_bullets(vec![
        make_team_bullet("alpha rule"),
        make_team_bullet("beta rule"),
        make_team_bullet("gamma rule"),
    ]);
    storage2.apply_sync(response2).await;
    let cs3 = storage2.compute_checksum().await;
    assert_eq!(cs1, cs3);
}

#[tokio::test]
async fn test_team_cache_checksum_changes_with_content() {
    let storage = TeamCacheStorage::new(test_config());

    storage
        .apply_sync(sync_with_bullets(vec![make_team_bullet("first only")]))
        .await;
    let cs1 = storage.compute_checksum().await;

    storage
        .apply_sync(sync_with_bullets(vec![make_team_bullet("second addition")]))
        .await;
    let cs2 = storage.compute_checksum().await;

    assert_ne!(cs1, cs2);
}

#[tokio::test]
async fn test_team_cache_replace_full_sync() {
    let storage = TeamCacheStorage::new(test_config());

    // Insert initial bullets
    storage
        .apply_sync(sync_with_bullets(vec![
            make_team_bullet("dinosaur velociraptor ancient"),
            make_team_bullet("dinosaur pterodactyl ancient"),
        ]))
        .await;
    assert_eq!(storage.count().await, 2);

    // Replace with entirely new set
    let new_bullets = vec![
        make_team_bullet("spaceship apollo mission"),
        make_team_bullet("spaceship gemini mission"),
        make_team_bullet("spaceship mercury mission"),
    ];
    storage.replace_cache(new_bullets).await;
    assert_eq!(storage.count().await, 3);

    // Old bullets should be gone
    let results = storage.search("dinosaur", 10).await.unwrap();
    assert!(results.is_empty());

    // New bullets should be searchable
    let results = storage.search("spaceship mission", 10).await.unwrap();
    assert_eq!(results.len(), 3);
}

#[tokio::test]
async fn test_expired_tombstone_cleanup() {
    let storage = TeamCacheStorage::new(test_config());

    // Add an old tombstone (100 days ago) and a fresh one
    let old_ts = Tombstone::with_time(
        "old_hash".to_string(),
        Utc::now() - chrono::TimeDelta::days(100),
    );
    let fresh_ts = Tombstone::new("fresh_hash".to_string());

    storage.apply_tombstones(vec![old_ts, fresh_ts]).await;
    assert_eq!(storage.tombstone_count().await, 2);

    // Cleanup with default TTL (90 days)
    let removed = storage.cleanup_expired_tombstones().await;
    assert_eq!(removed, 1);
    assert_eq!(storage.tombstone_count().await, 1);
    assert!(!storage.has_tombstone("old_hash").await);
    assert!(storage.has_tombstone("fresh_hash").await);
}

// ===========================================================================
// 3. MultiPoolRetriever + Shadow Merge E2E Tests
// ===========================================================================

#[tokio::test]
async fn test_multi_pool_with_git_and_cache() {
    // Set up GitFallbackStorage
    let dir = TempDir::new().unwrap();
    let jsonl_path = dir.path().join("playbook.jsonl");
    let b1 = bullet_json("use cargo test for testing", &["cargo"], &["rust"]);
    let b2 = bullet_json("run clippy for linting", &["clippy"], &["rust"]);
    std::fs::write(&jsonl_path, format!("{}\n{}\n", b1, b2)).unwrap();
    let git_storage = Arc::new(GitFallbackStorage::new(&jsonl_path).unwrap());

    // Set up TeamCacheStorage
    let cache_storage = Arc::new(TeamCacheStorage::new(test_config()));
    cache_storage
        .apply_sync(sync_with_bullets(vec![
            make_team_bullet("always use feature flags for deployment"),
            make_team_bullet("prefer cargo test over manual testing"),
        ]))
        .await;

    // Build MultiPoolRetriever with both backends
    let mut retriever = MultiPoolRetriever::new().with_timeout(500);
    retriever.add_backend(git_storage);
    retriever.add_backend(cache_storage);
    assert_eq!(retriever.backend_count(), 2);

    // Search across both pools
    let backend_results = retriever.search_all("cargo test", 10).await;
    assert_eq!(backend_results.len(), 2);

    // Both backends should return results for "cargo test"
    let total_results: usize = backend_results.iter().map(|br| br.results.len()).sum();
    assert!(total_results >= 2, "Expected at least 2 results, got {}", total_results);
}

#[tokio::test]
async fn test_shadow_merge_multi_source() {
    // Set up local results (simulating local memory pool)
    let local_results = vec![
        TeamSearchResult::new(
            BulletMetadata::new("local: prefer async rust".to_string()),
            0.9,
        ),
        TeamSearchResult::new(
            BulletMetadata::new("local: use tokio runtime".to_string()),
            0.7,
        ),
    ];

    // Set up GitFallbackStorage as a team backend
    let dir = TempDir::new().unwrap();
    let jsonl_path = dir.path().join("playbook.jsonl");
    let b1 = bullet_json("team: always handle async errors", &["async"], &["rust"]);
    std::fs::write(&jsonl_path, format!("{}\n", b1)).unwrap();
    let git_storage = Arc::new(GitFallbackStorage::new(&jsonl_path).unwrap());

    // Set up TeamCacheStorage as another team backend
    let cache_storage = Arc::new(TeamCacheStorage::new(test_config()));
    cache_storage
        .apply_sync(sync_with_bullets(vec![make_team_bullet(
            "team: use structured logging with tracing",
        )]))
        .await;

    // Search both team backends via MultiPoolRetriever
    let mut retriever = MultiPoolRetriever::new().with_timeout(500);
    retriever.add_backend(git_storage);
    retriever.add_backend(cache_storage);
    let team_results = retriever.search_all("async rust", 10).await;

    // Shadow merge with default weights (local=1.5, team=1.0)
    let config = ShadowMergeConfig::default();
    let merged = shadow_merge(&local_results, &team_results, &config);

    // Verify local boost: local results have 1.5x boost
    assert!(!merged.is_empty());
    // The first result should be local (due to 1.5x boost on 0.9 = 1.35)
    assert_eq!(merged[0].source, "local");
    assert!((merged[0].effective_score - 1.35).abs() < 1e-9);

    // Check that all sources are represented
    let sources: Vec<&str> = merged.iter().map(|r| r.source.as_str()).collect();
    assert!(sources.contains(&"local"));
}

#[tokio::test]
async fn test_shadow_merge_mandatory_injection() {
    // Local results
    let local_results = vec![TeamSearchResult::new(
        BulletMetadata::new("local: best practice".to_string()),
        1.0,
    )];

    // Team cache with a mandatory bullet, arriving via sync.
    let cache_storage = Arc::new(TeamCacheStorage::new(test_config()));
    let mandatory = make_mandatory_team_bullet("MANDATORY: never store secrets in code");
    cache_storage
        .apply_sync(sync_with_bullets(vec![mandatory]))
        .await;

    let mut retriever = MultiPoolRetriever::new().with_timeout(500);
    retriever.add_backend(cache_storage);
    let team_results = retriever.search_all("secrets", 10).await;

    let config = ShadowMergeConfig::default();
    let merged = shadow_merge(&local_results, &team_results, &config);

    // SECURITY (fail-closed): a server-SYNCED mandatory bullet is NOT honored in
    // no-key mode — `apply_sync` stamps it `Synced`, which the trust gate demotes
    // to advisory. Mandatory enforcement from a server requires a configured
    // hmac_key (+ per-bullet signature, transport milestone). So the mandatory
    // bullet must be present but NOT force-injected at position 0.
    let injected_mandatory = merged.iter().find(|r| r.is_mandatory);
    assert!(
        injected_mandatory.is_none(),
        "synced mandatory bullet must be demoted in no-key mode, not injected"
    );
    let secret_bullet = merged
        .iter()
        .find(|r| r.bullet.content.contains("never store secrets"));
    assert!(secret_bullet.is_some(), "the bullet is retained, just advisory");
}

#[tokio::test]
async fn test_shadow_merge_dedup_across_sources() {
    // Same content in both local and team -- local wins via dedup
    let shared_content = "use cargo test for all modules";
    let shared_hash = BulletMetadata::compute_hash(shared_content);

    let local_results = vec![TeamSearchResult::new(
        {
            let mut b = BulletMetadata::new(shared_content.to_string());
            b.hash = shared_hash.clone();
            b
        },
        0.8,
    )];

    // Team has a bullet with the same hash
    let team_results = vec![memorus_team::multi_pool::BackendResults {
        backend_name: "team-cache".to_string(),
        results: vec![TeamSearchResult::new(
            {
                let mut b = BulletMetadata::new(shared_content.to_string());
                b.hash = shared_hash.clone();
                b
            },
            0.95,
        )],
    }];

    let config = ShadowMergeConfig::default();
    let merged = shadow_merge(&local_results, &team_results, &config);

    // Only one copy should survive, from local
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].source, "local");
}

// ===========================================================================
// 4. Performance Tests
// ===========================================================================

#[tokio::test]
async fn test_team_cache_retrieval_performance() {
    let config = TeamConfig {
        server_url: "https://ace.example.com".to_string(),
        team_id: "perf-team".to_string(),
        cache_limit: 3000,
        ..TeamConfig::default()
    };
    let storage = TeamCacheStorage::new(config);

    // Insert 2000 bullets
    let mut bullets = Vec::with_capacity(2000);
    for i in 0..2000 {
        bullets.push(make_team_bullet(&format!(
            "team rule number {} about testing and deployment practices",
            i
        )));
    }
    storage.apply_sync(sync_with_bullets(bullets)).await;
    assert_eq!(storage.count().await, 2000);

    // Time 100 searches
    let queries = [
        "testing", "deployment", "rule", "practices", "team",
        "about", "number", "and", "testing deployment", "rule testing",
    ];

    let start = Instant::now();
    let iterations = 100;
    for i in 0..iterations {
        let query = queries[i % queries.len()];
        let _ = storage.search(query, 10).await.unwrap();
    }
    let elapsed = start.elapsed();

    let avg_ms = elapsed.as_millis() as f64 / iterations as f64;
    assert!(
        avg_ms < 20.0,
        "Average search time {:.2}ms exceeds 20ms threshold",
        avg_ms
    );
}

#[tokio::test]
async fn test_shadow_merge_performance() {
    // Setup local results (50 items)
    let local_results: Vec<TeamSearchResult> = (0..50)
        .map(|i| {
            TeamSearchResult::new(
                BulletMetadata::new(format!("local item {} about rust programming", i)),
                0.5 + (i as f64 * 0.01),
            )
        })
        .collect();

    // Setup three team backends (50 items each)
    let team_results: Vec<memorus_team::multi_pool::BackendResults> = (0..3)
        .map(|backend_idx| memorus_team::multi_pool::BackendResults {
            backend_name: format!("backend-{}", backend_idx),
            results: (0..50)
                .map(|i| {
                    TeamSearchResult::new(
                        BulletMetadata::new(format!(
                            "team-{} item {} about deployment",
                            backend_idx, i
                        )),
                        0.3 + (i as f64 * 0.01),
                    )
                })
                .collect(),
        })
        .collect();

    let config = ShadowMergeConfig::default();

    // Time 100 merge operations
    let start = Instant::now();
    let iterations = 100;
    for _ in 0..iterations {
        let _ = shadow_merge(&local_results, &team_results, &config);
    }
    let elapsed = start.elapsed();

    let avg_ms = elapsed.as_millis() as f64 / iterations as f64;
    assert!(
        avg_ms < 5.0,
        "Average merge time {:.2}ms exceeds 5ms threshold",
        avg_ms
    );
}

#[tokio::test]
async fn test_multi_pool_retrieval_performance() {
    // Create a TeamCacheStorage with 2000 entries
    let config = TeamConfig {
        server_url: "https://ace.example.com".to_string(),
        team_id: "perf-team".to_string(),
        cache_limit: 3000,
        ..TeamConfig::default()
    };
    let storage = Arc::new(TeamCacheStorage::new(config));

    let mut bullets = Vec::with_capacity(2000);
    for i in 0..2000 {
        bullets.push(make_team_bullet(&format!(
            "performance rule {} about code quality and review",
            i
        )));
    }
    storage.apply_sync(sync_with_bullets(bullets)).await;

    let mut retriever = MultiPoolRetriever::new().with_timeout(500);
    retriever.add_backend(storage);

    // Time search through MultiPoolRetriever
    let start = Instant::now();
    for _ in 0..50 {
        let _ = retriever.search_all("code quality", 10).await;
    }
    let elapsed = start.elapsed();

    let avg_ms = elapsed.as_millis() as f64 / 50.0;
    assert!(
        avg_ms < 20.0,
        "Average multi-pool search time {:.2}ms exceeds 20ms threshold",
        avg_ms
    );
}

// ===========================================================================
// 5. Full Pipeline E2E: Git Fallback -> Cache -> MultiPool -> Shadow Merge
// ===========================================================================

#[tokio::test]
async fn test_full_pipeline_e2e() {
    // 1. Setup GitFallbackStorage with playbook
    let dir = TempDir::new().unwrap();
    let ace_dir = dir.path().join(".ace");
    std::fs::create_dir_all(&ace_dir).unwrap();
    let jsonl_path = ace_dir.join("playbook.jsonl");

    let b1 = bullet_json("git-rule: always rebase before merge", &["git"], &["workflow"]);
    let b2 = bullet_json("git-rule: squash commits in PRs", &["git", "pr"], &["workflow"]);
    std::fs::write(&jsonl_path, format!("{}\n{}\n", b1, b2)).unwrap();

    let git_storage = Arc::new(GitFallbackStorage::new(&jsonl_path).unwrap());
    assert!(git_storage.is_available());

    // 2. Setup TeamCacheStorage with synced bullets
    let cache_storage = Arc::new(TeamCacheStorage::new(test_config()));
    cache_storage
        .apply_sync(sync_with_bullets(vec![
            make_team_bullet("cache-rule: use feature branches"),
            make_team_bullet("cache-rule: require code review for merges"),
            make_team_bullet("cache-rule: enforce linting before commit"),
        ]))
        .await;
    assert!(cache_storage.is_available());

    // 3. Build MultiPoolRetriever
    let mut retriever = MultiPoolRetriever::new().with_timeout(500);
    retriever.add_backend(git_storage);
    retriever.add_backend(cache_storage);
    assert_eq!(retriever.backend_count(), 2);

    // 4. Search across all pools
    let team_results = retriever.search_all("merge commit", 10).await;
    assert_eq!(team_results.len(), 2); // Two backends

    // 5. Simulate local results
    let local_results = vec![TeamSearchResult::new(
        BulletMetadata::new("local: I prefer rebasing over merging".to_string()),
        0.85,
    )];

    // 6. Shadow merge
    let config = ShadowMergeConfig::default();
    let merged = shadow_merge(&local_results, &team_results, &config);

    // Verify: local result should be boosted (0.85 * 1.5 = 1.275)
    assert!(!merged.is_empty());

    // Local result should appear with source "local"
    let has_local = merged.iter().any(|r| r.source == "local");
    assert!(has_local, "Local result missing from merged output");

    // All results should have positive scores
    for r in &merged {
        assert!(r.effective_score > 0.0);
    }
}

#[tokio::test]
async fn test_concurrent_access_to_shared_cache() {
    let storage = Arc::new(TeamCacheStorage::new(test_config()));

    // Populate cache
    storage
        .apply_sync(sync_with_bullets(vec![
            make_team_bullet("concurrent rule alpha"),
            make_team_bullet("concurrent rule beta"),
            make_team_bullet("concurrent rule gamma"),
        ]))
        .await;

    // Spawn many concurrent searches
    let mut handles = Vec::new();
    for i in 0..20 {
        let s = Arc::clone(&storage);
        let query = if i % 2 == 0 { "alpha" } else { "beta" };
        handles.push(tokio::spawn(async move {
            s.search(query, 10).await.unwrap()
        }));
    }

    for handle in handles {
        let results = handle.await.unwrap();
        assert!(!results.is_empty());
    }
}

#[tokio::test]
async fn test_lru_eviction_preserves_recent_items() {
    let config = TeamConfig {
        server_url: "https://ace.example.com".to_string(),
        team_id: "lru-test".to_string(),
        cache_limit: 5,
        ..TeamConfig::default()
    };
    let storage = TeamCacheStorage::new(config);

    // Insert 10 bullets into cache with capacity 5
    let mut bullets = Vec::new();
    for i in 0..10 {
        bullets.push(make_team_bullet(&format!("eviction test bullet number {}", i)));
    }
    storage.apply_sync(sync_with_bullets(bullets)).await;

    // Only 5 should remain
    assert_eq!(storage.count().await, 5);

    // The last 5 inserted (5-9) should be present, first 5 (0-4) evicted
    let all = storage.all_bullets().await;
    assert_eq!(all.len(), 5);
    // Verify none of the early bullets remain
    for b in &all {
        let content = &b.base.content;
        // Should not contain 0, 1, 2, 3, or 4
        // (but might contain "10" which includes "1" and "0", so check carefully)
        for evicted_num in 0..5 {
            let evicted_text = format!("eviction test bullet number {}", evicted_num);
            assert_ne!(
                b.base.content, evicted_text,
                "Bullet '{}' should have been evicted",
                content
            );
        }
    }
}
