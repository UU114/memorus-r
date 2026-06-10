//! ACE engine integration tests: Reflector -> Curator -> Decay -> Generator pipeline.
//!
//! These tests verify the interaction between all four ACE engines
//! in realistic scenarios without external dependencies (no LLM, no network).

use std::collections::HashMap;

use chrono::{Duration, Utc};
use memorus_ace::curator::{Curator, CuratorConfig};
use memorus_ace::decay::{DecayConfig, DecayEngine};
use memorus_ace::generator::{Generator, GeneratorConfig, SearchConfig, SearchMode};
use memorus_ace::reflector::rules::InteractionEvent;
use memorus_ace::reflector::{Reflector, ReflectorConfig};
use memorus_core::models::BulletMetadata;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Build an InteractionEvent from user/assistant text and optional tool calls.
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

/// Convert a CandidateBullet into a BulletMetadata for storage simulation.
fn candidate_to_bullet(
    candidate: &memorus_ace::reflector::stage4_distill::CandidateBullet,
) -> BulletMetadata {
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

/// Build a BulletMetadata with specific age and recall count for decay testing.
fn make_aged_bullet(content: &str, age_days: i64, recall_count: u32) -> BulletMetadata {
    let created = Utc::now() - Duration::days(age_days);
    BulletMetadata {
        content: content.to_string(),
        created_at: created,
        updated_at: created,
        recall_count,
        decay_weight: 1.0,
        ..BulletMetadata::default()
    }
}

// ---------------------------------------------------------------------------
// Test 1: Full Pipeline — Reflector -> Curator -> Generator
// ---------------------------------------------------------------------------

#[test]
fn test_full_pipeline_reflector_curator_generator() {
    // Stage 1 & 2 & 3 & 4: Reflector produces bullets from interaction events
    let reflector = Reflector::default();

    let event1 = make_event(
        "I got an error when running cargo build",
        "You can fix this by updating the dependency version in Cargo.toml",
        vec![],
    );
    let event2 = make_event(
        "How do I configure the new docker deployment?",
        "Update the config settings in docker-compose.yaml to enable the feature",
        vec!["docker"],
    );

    let bullets1 = reflector.reflect(&event1, &[]);
    let bullets2 = reflector.reflect(&event2, std::slice::from_ref(&event1));

    assert!(!bullets1.is_empty(), "event1 should produce bullets");
    assert!(!bullets2.is_empty(), "event2 should produce bullets");

    // Stage 5: Curator deduplication
    let curator = Curator::default();
    let all_candidates: Vec<_> = bullets1.iter().chain(bullets2.iter()).cloned().collect();
    let existing: Vec<BulletMetadata> = Vec::new();
    let curate_result = curator.curate(all_candidates.clone(), &existing);

    // All candidates should be added since there's no existing memory
    assert_eq!(
        curate_result.to_add.len(),
        all_candidates.len(),
        "all candidates should be novel when memory is empty"
    );
    assert!(curate_result.to_merge.is_empty());
    assert!(curate_result.to_skip.is_empty());

    // Simulate storage: convert candidates to BulletMetadata
    let stored: Vec<BulletMetadata> = curate_result
        .to_add
        .iter()
        .map(candidate_to_bullet)
        .collect();

    // Stage 6: Generator search over stored bullets
    let generator = Generator::new(GeneratorConfig::default());
    let search_config = SearchConfig::default();

    // Search for error-related content
    let results = generator.search("error fix dependency", None, &stored, &search_config);
    assert!(
        !results.is_empty(),
        "search should return results from stored bullets"
    );
    assert!(
        results[0].final_score > 0.0,
        "top result should have positive score"
    );

    // Search for docker-related content
    let results = generator.search("docker config deployment", None, &stored, &search_config);
    assert!(
        !results.is_empty(),
        "search for docker should return results"
    );
}

// ---------------------------------------------------------------------------
// Test 2: Curator Dedup with Pre-existing Memory
// ---------------------------------------------------------------------------

#[test]
fn test_curator_dedup_with_existing_memory() {
    let reflector = Reflector::default();

    // First interaction -> produce bullets
    let event1 = make_event(
        "I got an error when running cargo build",
        "Fix this by updating the dependency version",
        vec![],
    );
    let bullets1 = reflector.reflect(&event1, &[]);
    assert!(!bullets1.is_empty());

    // Store them
    let existing: Vec<BulletMetadata> = bullets1.iter().map(candidate_to_bullet).collect();

    // Duplicate interaction -> should detect overlap. With the converged
    // dedup threshold (0.9, up from 0.8), only genuine near-duplicates merge:
    // the token-overlap similarity of a true repeat must exceed 0.9, so we
    // replay the SAME interaction rather than a loosely-paraphrased one.
    let event2 = make_event(
        "I got an error when running cargo build",
        "Fix this by updating the dependency version",
        vec![],
    );
    let bullets2 = reflector.reflect(&event2, &[event1]);
    assert!(!bullets2.is_empty());

    let curator = Curator::default();
    let curate_result = curator.curate(bullets2.clone(), &existing);

    // With token overlap fallback, similar content should be deduplicated
    let total_new = curate_result.to_add.len();
    let total_merged = curate_result.to_merge.len();
    let total_skipped = curate_result.to_skip.len();

    // At least some dedup should occur (skip or merge)
    assert!(
        total_merged + total_skipped > 0 || total_new < bullets2.len(),
        "repeated interactions should trigger dedup: add={total_new}, merge={total_merged}, skip={total_skipped}"
    );
}

// ---------------------------------------------------------------------------
// Test 3: Decay Sweep Verification
// ---------------------------------------------------------------------------

#[test]
fn test_decay_sweep_classification() {
    let decay = DecayEngine::default();

    // Create bullets with various ages
    let fresh = make_aged_bullet("fresh knowledge", 3, 0);
    let medium = make_aged_bullet("medium age knowledge", 30, 2);
    let old = make_aged_bullet("ancient knowledge", 365, 0);
    let frequently_recalled = make_aged_bullet("well-known knowledge", 200, 20);

    let all_bullets = vec![fresh, medium, old, frequently_recalled];
    let result = decay.sweep(&all_bullets).unwrap();

    // Fresh bullet: protected, should be in updated list
    assert_eq!(result.stats.active_count, 2, "fresh + medium should be active");

    // Ancient bullet with no recalls: should be archived
    assert_eq!(result.stats.archived_count, 1, "ancient bullet should be archived");

    // Frequently recalled: should be permanent
    assert_eq!(result.stats.permanent_count, 1, "high-recall bullet should be permanent");

    assert_eq!(result.stats.total_processed, 4);

    // Verify weight decrease for medium-age bullet
    let medium_update = result.updated.iter().find(|u| u.age_days > 20.0).unwrap();
    assert!(
        medium_update.new_weight < 1.0,
        "medium-age bullet weight should be < 1.0, got {}",
        medium_update.new_weight
    );
    assert!(
        medium_update.new_weight > 0.0,
        "medium-age bullet weight should be > 0.0"
    );
}

// ---------------------------------------------------------------------------
// Test 4: Decay Weight Decreases Over Time
// ---------------------------------------------------------------------------

#[test]
fn test_decay_weight_decreases_with_age() {
    let decay = DecayEngine::default();

    let b7 = make_aged_bullet("age 7", 7, 0);
    let b30 = make_aged_bullet("age 30", 30, 0);
    let b60 = make_aged_bullet("age 60", 60, 0);
    let b90 = make_aged_bullet("age 90", 90, 0);

    let w7 = decay.calculate_weight(&b7);
    let w30 = decay.calculate_weight(&b30);
    let w60 = decay.calculate_weight(&b60);
    let w90 = decay.calculate_weight(&b90);

    // Protection period: 7 days -> weight = 1.0 still (just at boundary)
    // After protection: weight should monotonically decrease
    assert!(w30 < w7, "w30({w30}) should be < w7({w7})");
    assert!(w60 < w30, "w60({w60}) should be < w30({w30})");
    assert!(w90 < w60, "w90({w90}) should be < w60({w60})");
}

// ---------------------------------------------------------------------------
// Test 5: Recall Boost Counteracts Decay
// ---------------------------------------------------------------------------

#[test]
fn test_recall_boost_counteracts_decay() {
    let decay = DecayEngine::default();

    let no_recall = make_aged_bullet("no recall", 30, 0);
    let some_recall = make_aged_bullet("some recall", 30, 5);
    let high_recall = make_aged_bullet("high recall", 30, 10);

    let w_none = decay.calculate_weight(&no_recall);
    let w_some = decay.calculate_weight(&some_recall);
    let w_high = decay.calculate_weight(&high_recall);

    assert!(w_some > w_none, "recall boost should increase weight");
    assert!(w_high > w_some, "more recalls should increase weight further");
}

// ---------------------------------------------------------------------------
// Test 6: Generator Degraded Mode (No Embeddings)
// ---------------------------------------------------------------------------

#[test]
fn test_generator_degraded_mode() {
    let generator = Generator::new(GeneratorConfig::default());

    // Create bullets with keyword-rich content but no embeddings
    let bullets = vec![
        {
            let mut b = BulletMetadata::new("Use cargo build --release for optimized builds".to_string());
            b.decay_weight = 1.0;
            b.created_at = Utc::now();
            b.updated_at = Utc::now();
            b
        },
        {
            let mut b = BulletMetadata::new("Python virtualenv helps manage dependencies".to_string());
            b.decay_weight = 1.0;
            b.created_at = Utc::now();
            b.updated_at = Utc::now();
            b
        },
    ];

    let config = SearchConfig::default();

    // No query_embedding -> degraded mode
    let results = generator.search("cargo build release", None, &bullets, &config);
    assert!(!results.is_empty());
    assert_eq!(results[0].mode, SearchMode::Degraded);

    // The cargo bullet should rank higher
    assert!(
        results[0].bullet.content.contains("cargo"),
        "keyword-matching bullet should rank first"
    );
    assert!(results[0].final_score > 0.0);
}

// ---------------------------------------------------------------------------
// Test 7: Generator Full Mode with Embeddings
// ---------------------------------------------------------------------------

#[test]
fn test_generator_full_mode_with_embeddings() {
    let generator = Generator::new(GeneratorConfig::default());

    let bullets = vec![
        {
            let mut b = BulletMetadata::new("memory safety through ownership".to_string());
            b.decay_weight = 1.0;
            b.created_at = Utc::now();
            b.updated_at = Utc::now();
            b.embedding = Some(vec![1.0, 0.0, 0.0]);
            b
        },
        {
            let mut b = BulletMetadata::new("garbage collection in Java".to_string());
            b.decay_weight = 1.0;
            b.created_at = Utc::now();
            b.updated_at = Utc::now();
            b.embedding = Some(vec![0.0, 1.0, 0.0]);
            b
        },
    ];

    let query_emb = vec![1.0, 0.0, 0.0]; // Aligned with first bullet
    let config = SearchConfig::default();

    let results = generator.search("memory safety", Some(&query_emb), &bullets, &config);
    assert!(!results.is_empty());
    assert_eq!(results[0].mode, SearchMode::Full);

    // First bullet should rank higher (semantic + keyword match)
    assert!(
        results[0].bullet.content.contains("memory safety"),
        "semantically similar bullet should rank first"
    );
    assert!(results[0].scores.semantic_score > 0.0);
}

// ---------------------------------------------------------------------------
// Test 8: Full Pipeline with Decay Integration
// ---------------------------------------------------------------------------

#[test]
fn test_pipeline_with_decay_reranking() {
    let reflector = Reflector::default();
    let decay = DecayEngine::default();
    let generator = Generator::new(GeneratorConfig::default());

    // Produce bullets from interactions
    let event = make_event(
        "I got an error building the project",
        "Fix this by checking the dependency configuration",
        vec!["cargo"],
    );
    let candidates = reflector.reflect(&event, &[]);
    assert!(!candidates.is_empty());

    // Store and simulate aging
    let mut bullets: Vec<BulletMetadata> = candidates.iter().map(candidate_to_bullet).collect();

    // Age some bullets artificially
    for bullet in &mut bullets {
        bullet.created_at = Utc::now() - Duration::days(45);
        bullet.updated_at = bullet.created_at;
    }

    // Run decay sweep
    let sweep_result = decay.sweep(&bullets).unwrap();
    assert!(sweep_result.stats.total_processed > 0);

    // Apply decay weights to bullets
    for update in &sweep_result.updated {
        if let Some(bullet) = bullets.iter_mut().find(|b| b.id == update.id) {
            bullet.decay_weight = update.new_weight;
        }
    }

    // Verify decay weights are applied
    for bullet in &bullets {
        assert!(
            bullet.decay_weight < 1.0,
            "aged bullet should have decayed weight, got {}",
            bullet.decay_weight
        );
    }

    // Generator should still find bullets but with lower scores
    let config = SearchConfig::default();
    let results = generator.search("error dependency", None, &bullets, &config);
    assert!(
        !results.is_empty(),
        "decayed bullets should still be findable"
    );
    // Decay weight affects final score
    assert!(
        results[0].scores.decay_weight < 1.0,
        "decay weight in score breakdown should reflect the decayed value"
    );
}

// ---------------------------------------------------------------------------
// Test 9: Performance — Reflector Rules Mode
// ---------------------------------------------------------------------------

#[test]
fn test_performance_reflector_rules_mode() {
    let reflector = Reflector::new(ReflectorConfig::default());
    let event = make_event(
        "I got an error in the config.toml settings",
        "Fix this by changing the config value in the settings panel",
        vec!["cargo"],
    );
    let history: Vec<InteractionEvent> = (0..5)
        .map(|i| {
            make_event(
                &format!("past message {i}"),
                &format!("past reply {i}"),
                vec![],
            )
        })
        .collect();

    // Warm up
    let _ = reflector.reflect(&event, &history);

    let start = std::time::Instant::now();
    for _ in 0..100 {
        let _ = reflector.reflect(&event, &history);
    }
    let elapsed = start.elapsed();
    let avg_ms = elapsed.as_millis() as f64 / 100.0;

    // Debug builds: allow up to 50ms; Release builds: < 5ms
    let limit_ms: f64 = if cfg!(debug_assertions) { 50.0 } else { 5.0 };
    assert!(
        avg_ms < limit_ms,
        "average reflect latency should be < {limit_ms}ms, got {avg_ms:.2}ms"
    );
}

// ---------------------------------------------------------------------------
// Test 10: Performance — Generator Search
// ---------------------------------------------------------------------------

#[test]
fn test_performance_generator_search() {
    let generator = Generator::new(GeneratorConfig::default());

    // Create 100 bullets
    let bullets: Vec<BulletMetadata> = (0..100)
        .map(|i| {
            let mut b = BulletMetadata::new(format!(
                "Use cargo build variant {i} for optimized compilation workflow"
            ));
            b.decay_weight = 1.0;
            b.created_at = Utc::now();
            b.updated_at = Utc::now();
            b.related_tools = vec!["cargo".to_string()];
            b.key_entities = vec!["rust".to_string()];
            b.tags = vec![format!("item:{i}")];
            b
        })
        .collect();

    let config = SearchConfig {
        limit: 10,
        ..SearchConfig::default()
    };

    // Warm up
    let _ = generator.search("cargo build optimization", None, &bullets, &config);

    let start = std::time::Instant::now();
    for _ in 0..100 {
        let _ = generator.search("cargo build optimization", None, &bullets, &config);
    }
    let elapsed = start.elapsed();
    let avg_ms = elapsed.as_millis() as f64 / 100.0;

    // Debug builds: allow up to 50ms; Release builds: < 10ms
    let limit_ms: f64 = if cfg!(debug_assertions) { 50.0 } else { 10.0 };
    assert!(
        avg_ms < limit_ms,
        "average search latency (100 bullets) should be < {limit_ms}ms, got {avg_ms:.2}ms"
    );
}

// ---------------------------------------------------------------------------
// Test 11: Reflector Fallback — Rules Mode Always Works
// ---------------------------------------------------------------------------

#[test]
fn test_reflector_rules_mode_fallback() {
    // Rules mode requires no LLM and should always produce output for matching events
    let config = ReflectorConfig {
        mode: memorus_ace::reflector::ReflectorMode::Rules,
        ..ReflectorConfig::default()
    };
    let reflector = Reflector::new(config);

    let event = make_event(
        "I got an error when running the build process",
        "Fix this by updating the package dependency versions",
        vec![],
    );
    let bullets = reflector.reflect(&event, &[]);

    assert!(
        !bullets.is_empty(),
        "rules mode should always produce bullets for matching events"
    );
    for bullet in &bullets {
        assert!(!bullet.content.is_empty());
        assert!(bullet.instructivity_score > 0);
    }
}

// ---------------------------------------------------------------------------
// Test 12: Curator Conflict Detection
// ---------------------------------------------------------------------------

#[test]
fn test_curator_conflict_detection() {
    let curator = Curator::new(CuratorConfig {
        conflict_detection: true,
        ..CuratorConfig::default()
    });

    // Create contradictory content with controlled embeddings
    let candidate = memorus_ace::reflector::stage4_distill::CandidateBullet {
        content: "Do not use unwrap in production code".to_string(),
        code_content: None,
        knowledge_type: memorus_core::models::KnowledgeType::Pitfall,
        section: memorus_core::models::Section::Debugging,
        instructivity_score: 80,
        related_tools: vec![],
        related_files: vec![],
        key_entities: vec![],
        tags: vec![],
        distilled_rule: None,
        source_type: memorus_core::models::SourceType::Interaction,
        memory_category: memorus_core::models::MemoryCategory::General,
        metadata: HashMap::new(),
        embedding: Some(vec![1.0, 0.0, 0.0]),
        sources: Vec::new(),
        anchors: Vec::new(),
    };

    let mut existing = BulletMetadata::new("Use unwrap in production code".to_string());
    existing.embedding = Some(vec![0.7, 0.7, 0.0]); // similarity ~0.707

    let result = curator.curate(vec![candidate], &[existing]);

    // Candidate should be added (similarity < dedup_threshold)
    assert_eq!(result.to_add.len(), 1);
    // Conflict should be detected (negation pattern)
    assert!(
        !result.conflicts.is_empty(),
        "contradictory statements should trigger conflict detection"
    );
}

// ---------------------------------------------------------------------------
// Test 13: End-to-End — Multiple Interactions Build Up Memory
// ---------------------------------------------------------------------------

#[test]
fn test_multiple_interactions_build_memory() {
    let reflector = Reflector::default();
    let curator = Curator::default();
    let generator = Generator::new(GeneratorConfig::default());

    let mut stored_bullets: Vec<BulletMetadata> = Vec::new();

    // Interaction 1: Error fix
    let event1 = make_event(
        "I got an error compiling the project",
        "Fix this by adding the missing dependency to the build file",
        vec!["cargo"],
    );
    let candidates1 = reflector.reflect(&event1, &[]);
    let curate1 = curator.curate(candidates1, &stored_bullets);
    for c in &curate1.to_add {
        stored_bullets.push(candidate_to_bullet(c));
    }

    let count_after_1 = stored_bullets.len();
    assert!(count_after_1 > 0);

    // Interaction 2: Config change
    let event2 = make_event(
        "Please update the settings in config.yaml",
        "Changed the config value to enable the feature flag",
        vec![],
    );
    let candidates2 = reflector.reflect(&event2, std::slice::from_ref(&event1));
    let curate2 = curator.curate(candidates2, &stored_bullets);
    for c in &curate2.to_add {
        stored_bullets.push(candidate_to_bullet(c));
    }

    let count_after_2 = stored_bullets.len();
    assert!(
        count_after_2 > count_after_1,
        "second interaction should add new bullets"
    );

    // Interaction 3: New tool usage
    let event3 = make_event(
        "How do I use this new tool for monitoring?",
        "You can run the prometheus command to set up monitoring",
        vec!["prometheus"],
    );
    let candidates3 = reflector.reflect(&event3, &[event1.clone(), event2.clone()]);
    let curate3 = curator.curate(candidates3, &stored_bullets);
    for c in &curate3.to_add {
        stored_bullets.push(candidate_to_bullet(c));
    }

    let count_after_3 = stored_bullets.len();
    assert!(
        count_after_3 > count_after_2,
        "third interaction should add new bullets"
    );

    // Verify memory is searchable across all topics
    let config = SearchConfig::default();

    let error_results = generator.search("error dependency", None, &stored_bullets, &config);
    assert!(!error_results.is_empty(), "should find error-related bullets");

    let config_results = generator.search("config settings", None, &stored_bullets, &config);
    assert!(
        !config_results.is_empty(),
        "should find config-related bullets"
    );

    let tool_results = generator.search("prometheus monitoring", None, &stored_bullets, &config);
    assert!(!tool_results.is_empty(), "should find tool-related bullets");
}

// ---------------------------------------------------------------------------
// Test 14: Decay Engine Custom Configuration
// ---------------------------------------------------------------------------

#[test]
fn test_decay_custom_config() {
    let config = DecayConfig {
        half_life: 10.0,
        boost_factor: 0.0,
        protection_days: 0.0,
        permanent_threshold: 100,
        archive_threshold: 0.4,
        recall_boost_enabled: false,
    };
    let decay = DecayEngine::new(config);

    let b10 = make_aged_bullet("10 days old", 10, 0);
    let b20 = make_aged_bullet("20 days old", 20, 0);

    let result = decay.sweep(&[b10, b20]).unwrap();

    // 10 days: weight = 2^(-10/10) = 0.5, above 0.4 -> active
    // 20 days: weight = 2^(-20/10) = 0.25, below 0.4 -> archived
    assert_eq!(result.stats.active_count, 1);
    assert_eq!(result.stats.archived_count, 1);
}

// ---------------------------------------------------------------------------
// Test 15: Generator Score Breakdown Consistency
// ---------------------------------------------------------------------------

#[test]
fn test_generator_score_breakdown_fields() {
    let generator = Generator::new(GeneratorConfig::default());

    let bullets = vec![{
        let mut b = BulletMetadata::new("cargo build optimization tips for Rust".to_string());
        b.decay_weight = 0.8;
        b.created_at = Utc::now() - Duration::days(3);
        b.updated_at = b.created_at;
        b.related_tools = vec!["cargo".to_string()];
        b.key_entities = vec!["rust".to_string()];
        b
    }];

    let config = SearchConfig::default();
    let results = generator.search("cargo build", None, &bullets, &config);

    assert_eq!(results.len(), 1);
    let breakdown = &results[0].scores;

    // Keyword score should be positive (exact match on "cargo" and "build")
    assert!(
        breakdown.keyword_score > 0.0,
        "keyword_score should be > 0, got {}",
        breakdown.keyword_score
    );

    // Decay weight should reflect the bullet's value
    assert!(
        (breakdown.decay_weight - 0.8).abs() < f64::EPSILON,
        "decay_weight should be 0.8, got {}",
        breakdown.decay_weight
    );

    // Recency boost should be > 1.0 for 3-day-old bullet (within 7-day window)
    assert!(
        breakdown.recency_boost > 1.0,
        "recency_boost should be > 1.0 for recent bullet, got {}",
        breakdown.recency_boost
    );
}
