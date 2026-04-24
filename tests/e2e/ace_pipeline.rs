//! Workspace-level end-to-end tests for the ACE pipeline.
//!
//! Validates the complete flow: AsyncMemory add/search/update/delete/history
//! backed by MockVectorStore + MockEmbedder, combined with ACE engine
//! Reflector -> Curator -> Decay -> Generator verification.

use chrono::{Duration, Utc};
use memorus_ace::curator::Curator;
use memorus_ace::decay::{DecayConfig, DecayEngine};
use memorus_ace::generator::{Generator, GeneratorConfig, SearchConfig, SearchMode};
use memorus_ace::reflector::rules::InteractionEvent;
use memorus_ace::reflector::stage4_distill::CandidateBullet;
use memorus_ace::reflector::{Reflector, ReflectorConfig, ReflectorMode};
use memorus_core::config::MemorusConfig;
use memorus_core::memory::{AsyncMemory, MemoryEvent};
use memorus_core::models::BulletMetadata;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn make_event(user: &str, assistant: &str, tools: Vec<&str>) -> InteractionEvent {
    InteractionEvent {
        user_message: user.to_string(),
        assistant_response: assistant.to_string(),
        tool_calls: tools.into_iter().map(String::from).collect(),
        timestamp: Utc::now(),
        conversation_id: None,
        turn_offset: None,
    }
}

fn candidate_to_bullet(candidate: &CandidateBullet) -> BulletMetadata {
    BulletMetadata {
        content: candidate.content.clone(),
        knowledge_type: candidate.knowledge_type.clone(),
        section: candidate.section.clone(),
        instructivity_score: candidate.instructivity_score,
        related_tools: candidate.related_tools.clone(),
        related_files: candidate.related_files.clone(),
        key_entities: candidate.key_entities.clone(),
        tags: candidate.tags.clone(),
        distilled_rule: candidate.distilled_rule.clone(),
        source_type: candidate.source_type.clone(),
        embedding: candidate.embedding.clone(),
        created_at: Utc::now(),
        updated_at: Utc::now(),
        decay_weight: 1.0,
        ..BulletMetadata::default()
    }
}

// ===========================================================================
// Test 1: Full Pipeline — AsyncMemory add -> search -> verify
// ===========================================================================

#[tokio::test(flavor = "multi_thread")]
async fn test_async_memory_add_and_search() {
    let memory = AsyncMemory::default_async().await.unwrap();

    // Add a memory
    let result = memory
        .add(
            "Rust ownership model ensures memory safety through borrow checker",
            Some("user-1"),
            None,
            None,
            None,
            false,
        )
        .await
        .unwrap();

    assert_eq!(result.results.len(), 1);
    assert!(matches!(result.results[0].event, MemoryEvent::Add));

    // Search should find it
    let found = memory
        .search("memory safety", Some(5), None, None, None)
        .await
        .unwrap();
    assert!(!found.is_empty(), "search should return results");
    assert!(found[0].score > 0.0, "score should be positive");
}

// ===========================================================================
// Test 2: Full CRUD Lifecycle
// ===========================================================================

#[tokio::test(flavor = "multi_thread")]
async fn test_full_crud_lifecycle() {
    let memory = AsyncMemory::default_async().await.unwrap();

    // Add
    let added = memory
        .add("Tokio async runtime uses work-stealing scheduler", Some("user-1"), None, None, None, false)
        .await
        .unwrap();
    let mem_id = &added.results[0].id;

    // Get
    let bullet = memory.get(mem_id).await.unwrap();
    assert!(bullet.content.contains("Tokio"));

    // Update
    let update_result = memory
        .update(mem_id, "Tokio async runtime uses work-stealing scheduler with io_uring support")
        .await
        .unwrap();
    assert!(matches!(update_result.event, MemoryEvent::Update));

    // Verify update
    let updated = memory.get(mem_id).await.unwrap();
    assert!(updated.content.contains("io_uring"));

    // Get all
    let all = memory.get_all(Some("user-1"), None, None, None).await.unwrap();
    assert_eq!(all.len(), 1);

    // Delete
    memory.delete(mem_id).await.unwrap();
    let result = memory.get(mem_id).await;
    assert!(result.is_err(), "deleted memory should not be found");
}

// ===========================================================================
// Test 3: History Tracking (Add -> Update -> Verify)
// ===========================================================================

#[tokio::test(flavor = "multi_thread")]
#[cfg(feature = "history-sqlite")]
async fn test_history_tracking_e2e() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = MemorusConfig::default();
    config.memory.history.enabled = true;
    config.memory.history.db_path = dir
        .path()
        .join("history.db")
        .to_string_lossy()
        .to_string();

    let memory = AsyncMemory::new(config).await.unwrap();

    // Add
    let added = memory
        .add("Original knowledge", Some("user-1"), None, None, None, false)
        .await
        .unwrap();
    let id = &added.results[0].id;

    // Update
    memory
        .update(id, "Updated knowledge with more details")
        .await
        .unwrap();

    // Check history
    let history = memory.history(id).await.unwrap();
    assert_eq!(history.len(), 2, "should have 2 history entries (add + update)");
    assert!(matches!(history[0].event, MemoryEvent::Add));
    assert!(matches!(history[1].event, MemoryEvent::Update));
    assert!(history[0].new_memory.is_some());
    assert!(history[1].old_memory.is_some());
    assert!(history[1].new_memory.is_some());
}

// ===========================================================================
// Test 4: Multi-User Isolation via Concurrent Tasks
// ===========================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_concurrent_multi_user_isolation() {
    let memory = AsyncMemory::default_async().await.unwrap();
    let memory = std::sync::Arc::new(memory);

    let mut handles = Vec::new();

    for user_idx in 0..3 {
        let mem = memory.clone();
        let handle = tokio::spawn(async move {
            let user_id = format!("user-{user_idx}");
            let content = format!("Knowledge specific to {user_id}: item {user_idx}");

            // Add memory for this user
            let result = mem
                .add(&content, Some(&user_id), None, None, None, false)
                .await
                .unwrap();
            assert_eq!(result.results.len(), 1);

            // Get all for this user
            let user_memories = mem
                .get_all(Some(&user_id), None, None, None)
                .await
                .unwrap();
            assert_eq!(
                user_memories.len(),
                1,
                "user-{user_idx} should have exactly 1 memory, got {}",
                user_memories.len()
            );
            assert_eq!(user_memories[0].user_id.as_deref(), Some(user_id.as_str()));
        });
        handles.push(handle);
    }

    // Wait for all tasks
    for handle in handles {
        handle.await.unwrap();
    }

    // Verify total count
    let all = memory.get_all(None, None, None, None).await.unwrap();
    assert_eq!(all.len(), 3, "should have 3 total memories from 3 users");
}

// ===========================================================================
// Test 5: AsyncMemory Add Multiple and Get All
// ===========================================================================

#[tokio::test(flavor = "multi_thread")]
async fn test_add_multiple_and_get_all() {
    let memory = AsyncMemory::default_async().await.unwrap();

    let contents = [
        "Use cargo test for running test suites",
        "Docker containers provide isolation",
        "Git rebase keeps history clean",
    ];

    for content in &contents {
        memory
            .add(content, Some("user-1"), None, None, None, false)
            .await
            .unwrap();
    }

    let all = memory
        .get_all(Some("user-1"), None, None, None)
        .await
        .unwrap();
    assert_eq!(all.len(), 3, "should have 3 memories");
}

// ===========================================================================
// Test 6: Reset Clears All Data
// ===========================================================================

#[tokio::test(flavor = "multi_thread")]
async fn test_reset_clears_data() {
    let memory = AsyncMemory::default_async().await.unwrap();

    memory
        .add("Data to clear", Some("user-1"), None, None, None, false)
        .await
        .unwrap();
    memory
        .add("More data to clear", Some("user-2"), None, None, None, false)
        .await
        .unwrap();

    let all = memory.get_all(None, None, None, None).await.unwrap();
    assert_eq!(all.len(), 2);

    memory.reset().await.unwrap();

    let all = memory.get_all(None, None, None, None).await.unwrap();
    assert!(all.is_empty(), "all data should be cleared after reset");
}

// ===========================================================================
// Test 7: ACE Engines Work Together — Full Four-Engine Pipeline
// ===========================================================================

#[test]
fn test_ace_four_engine_pipeline() {
    // 1. Reflector: extract knowledge
    let reflector = Reflector::default();
    let event = make_event(
        "I got an error when compiling the Rust project",
        "Fix this by updating the version of tokio dependency in Cargo.toml",
        vec!["cargo"],
    );
    let candidates = reflector.reflect(&event, &[]);
    assert!(!candidates.is_empty(), "reflector should produce candidates");

    // 2. Curator: deduplicate against empty memory
    let curator = Curator::default();
    let curate_result = curator.curate(candidates.clone(), &[]);
    assert_eq!(curate_result.to_add.len(), candidates.len());

    // Store bullets
    let mut stored: Vec<BulletMetadata> = curate_result
        .to_add
        .iter()
        .map(candidate_to_bullet)
        .collect();

    // 3. Decay: verify all bullets are healthy (fresh)
    let decay = DecayEngine::default();
    let sweep = decay.sweep(&stored).unwrap();
    assert_eq!(sweep.stats.active_count, stored.len());
    assert_eq!(sweep.stats.archived_count, 0);

    // Apply weights
    for update in &sweep.updated {
        if let Some(b) = stored.iter_mut().find(|b| b.id == update.id) {
            b.decay_weight = update.new_weight;
        }
    }

    // 4. Generator: search should find relevant bullets
    let generator = Generator::new(GeneratorConfig::default());
    let config = SearchConfig::default();
    let results = generator.search("error tokio dependency", None, &stored, &config);
    assert!(!results.is_empty(), "generator should find stored bullets");
    assert!(results[0].final_score > 0.0);
}

// ===========================================================================
// Test 8: Degradation Mode — Rules Fallback When LLM Unavailable
// ===========================================================================

#[test]
fn test_degradation_rules_only_mode() {
    // Configure reflector in rules-only mode (simulates LLM unavailable)
    let config = ReflectorConfig {
        mode: ReflectorMode::Rules,
        ..ReflectorConfig::default()
    };
    let reflector = Reflector::new(config);

    // Various interaction types
    let events = vec![
        make_event(
            "I got an error in the project",
            "Fix this by checking the dependency versions",
            vec![],
        ),
        make_event(
            "Update the settings in config.yaml",
            "Changed the config value to enable the feature",
            vec![],
        ),
        make_event(
            "How to use the new docker tool?",
            "Run the docker command for container deployment",
            vec!["docker"],
        ),
    ];

    let mut all_bullets = Vec::new();
    for event in &events {
        let candidates = reflector.reflect(event, &[]);
        // Rules mode should produce output for matching patterns
        if !candidates.is_empty() {
            for c in &candidates {
                assert!(!c.content.is_empty(), "bullet content should not be empty");
                assert!(c.instructivity_score > 0, "score should be positive");
            }
            all_bullets.extend(candidates);
        }
    }

    assert!(
        !all_bullets.is_empty(),
        "rules mode should produce bullets for matching interactions"
    );

    // Verify bullets are usable in Generator (degraded search mode)
    let stored: Vec<BulletMetadata> = all_bullets.iter().map(candidate_to_bullet).collect();
    let generator = Generator::new(GeneratorConfig::default());
    let config = SearchConfig::default();
    let results = generator.search("error fix", None, &stored, &config);
    assert!(
        !results.is_empty(),
        "degraded mode should still return search results"
    );
    assert_eq!(results[0].mode, SearchMode::Degraded);
}

// ===========================================================================
// Test 9: Concurrent Add and Search Operations
// ===========================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_concurrent_add_and_search() {
    let memory = AsyncMemory::default_async().await.unwrap();
    let memory = std::sync::Arc::new(memory);

    // Phase 1: concurrent adds
    let mut add_handles = Vec::new();
    for i in 0..5 {
        let mem = memory.clone();
        add_handles.push(tokio::spawn(async move {
            mem.add(
                &format!("Concurrent knowledge item number {i} about cargo build"),
                Some(&format!("user-{i}")),
                None,
                None,
                None,
                false,
            )
            .await
            .unwrap();
        }));
    }

    for handle in add_handles {
        handle.await.unwrap();
    }

    // Phase 2: concurrent searches
    let mut search_handles = Vec::new();
    for i in 0..3 {
        let mem = memory.clone();
        search_handles.push(tokio::spawn(async move {
            let results = mem.search("cargo build", Some(10), None, None, None).await.unwrap();
            assert!(
                !results.is_empty(),
                "concurrent search {i} should return results"
            );
        }));
    }

    for handle in search_handles {
        handle.await.unwrap();
    }
}

// ===========================================================================
// Test 10: Performance — AsyncMemory Search Latency
// ===========================================================================

#[tokio::test(flavor = "multi_thread")]
async fn test_performance_async_memory_search() {
    let memory = AsyncMemory::default_async().await.unwrap();

    // Add 100 memories
    for i in 0..100 {
        memory
            .add(
                &format!("Knowledge item {i}: use cargo build --release for optimized output"),
                Some("user-perf"),
                None,
                None,
                None,
                false,
            )
            .await
            .unwrap();
    }

    // Warm up
    let _ = memory.search("cargo build", Some(10), None, None, None).await.unwrap();

    let start = std::time::Instant::now();
    let results = memory
        .search("cargo build", Some(10), None, None, None)
        .await
        .unwrap();
    let elapsed = start.elapsed();

    assert!(!results.is_empty());

    // Debug: allow 100ms; Release: < 10ms
    let limit_ms: u128 = if cfg!(debug_assertions) { 100 } else { 10 };
    assert!(
        elapsed.as_millis() < limit_ms,
        "search latency should be < {limit_ms}ms, got {}ms",
        elapsed.as_millis()
    );
}

// ===========================================================================
// Test 11: Decay Sweep — Archived Bullets Below Threshold
// ===========================================================================

#[test]
fn test_decay_sweep_archives_below_threshold() {
    let config = DecayConfig {
        half_life: 30.0,
        boost_factor: 0.1,
        protection_days: 7.0,
        permanent_threshold: 15,
        archive_threshold: 0.1, // Higher threshold to archive more easily
        recall_boost_enabled: true,
    };
    let decay = DecayEngine::new(config);

    // Create an old bullet with no recalls
    let mut bullet = BulletMetadata::new("old forgotten knowledge".to_string());
    bullet.created_at = Utc::now() - Duration::days(120);
    bullet.updated_at = bullet.created_at;
    bullet.decay_weight = 1.0;
    bullet.recall_count = 0;

    let result = decay.sweep(&[bullet]).unwrap();

    assert_eq!(result.archived.len(), 1, "old bullet should be archived");
    assert!(
        result.archived[0].final_weight < 0.1,
        "archived weight should be below threshold"
    );
    assert!(result.archived[0].reason.contains("below threshold"));
}

// ===========================================================================
// Test 12: Delete All by User
// ===========================================================================

#[tokio::test(flavor = "multi_thread")]
async fn test_delete_all_by_user() {
    let memory = AsyncMemory::default_async().await.unwrap();

    // Add for multiple users
    memory
        .add("User 1 fact A", Some("user-1"), None, None, None, false)
        .await
        .unwrap();
    memory
        .add("User 1 fact B", Some("user-1"), None, None, None, false)
        .await
        .unwrap();
    memory
        .add("User 2 fact A", Some("user-2"), None, None, None, false)
        .await
        .unwrap();

    // Delete all for user-1
    memory.delete_all(Some("user-1"), None, None).await.unwrap();

    // Verify user-1 memories are gone
    let user1 = memory
        .get_all(Some("user-1"), None, None, None)
        .await
        .unwrap();
    assert!(user1.is_empty(), "user-1 memories should be deleted");

    // Verify user-2 memories remain
    let user2 = memory
        .get_all(Some("user-2"), None, None, None)
        .await
        .unwrap();
    assert_eq!(user2.len(), 1, "user-2 memories should remain");
}

// ===========================================================================
// Test 13: Generator Search with Min Score Filter
// ===========================================================================

#[test]
fn test_generator_min_score_filter() {
    let generator = Generator::new(GeneratorConfig::default());

    let bullets = vec![
        {
            let mut b = BulletMetadata::new("cargo build for Rust compilation".to_string());
            b.decay_weight = 1.0;
            b.created_at = Utc::now();
            b.updated_at = Utc::now();
            b
        },
        {
            let mut b = BulletMetadata::new("completely unrelated xyz topic".to_string());
            b.decay_weight = 1.0;
            b.created_at = Utc::now();
            b.updated_at = Utc::now();
            b
        },
    ];

    let config = SearchConfig {
        limit: 10,
        min_score: 0.1,
        ..SearchConfig::default()
    };

    let results = generator.search("cargo build", None, &bullets, &config);

    for result in &results {
        assert!(
            result.final_score >= 0.1,
            "all results should meet min_score threshold, got {}",
            result.final_score
        );
    }
}

// ===========================================================================
// Test 14: Shutdown is Clean
// ===========================================================================

#[tokio::test(flavor = "multi_thread")]
async fn test_clean_shutdown() {
    let memory = AsyncMemory::default_async().await.unwrap();

    memory
        .add("Data before shutdown", None, None, None, None, false)
        .await
        .unwrap();

    // Shutdown should not panic
    memory.shutdown().await.unwrap();
}

// ===========================================================================
// Test 15: Builder Pattern Construction
// ===========================================================================

#[tokio::test(flavor = "multi_thread")]
async fn test_builder_pattern() {
    let memory = AsyncMemory::builder()
        .config(MemorusConfig::default())
        .build()
        .await
        .unwrap();

    let added = memory
        .add("Builder test memory", Some("user-builder"), None, None, None, false)
        .await
        .unwrap();
    assert_eq!(added.results.len(), 1);

    let found = memory.search("builder", Some(5), None, None, None).await.unwrap();
    assert!(!found.is_empty());
}
