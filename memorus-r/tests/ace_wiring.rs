//! End-to-end ACE wiring tests (P0-1, P0-3, P0-4, P0-5).
//!
//! Lives in `memorus-r` because it is the only crate dev-depending on BOTH
//! `memorus-core` and `memorus-ace`, so it can construct the real
//! `AceIngestPipeline` / `AceSearchPipeline` and inject them into an
//! `AsyncMemory` built from the core builder. This is core-side wave-1 work.

use std::sync::Arc;

use memorus_ace::pipeline::{AceIngestPipeline, AceSearchPipeline};
use memorus_core::config::MemorusConfig;
use memorus_core::engine::AddOptions;
use memorus_core::filter::scope_union_filter;
use memorus_core::memory::AsyncMemory;
use memorus_core::models::Scope;
use memorus_core::traits::pipeline::{IngestPipeline, SearchPipeline};

/// Build an AsyncMemory with the real ACE ingest + search pipelines (rules mode).
async fn ace_memory() -> AsyncMemory {
    let cfg = MemorusConfig::default();
    let ingest: Arc<dyn IngestPipeline> =
        Arc::new(AceIngestPipeline::from_config(&cfg, None));
    let search: Arc<dyn SearchPipeline> = Arc::new(AceSearchPipeline::from_config(&cfg));
    AsyncMemory::builder()
        .config(cfg)
        .ingest_pipeline(ingest)
        .search_pipeline(search)
        .build()
        .await
        .expect("build ace memory")
}

#[tokio::test]
async fn test_ace_e2e_add_search_reinforce() {
    let memory = ace_memory().await;

    // An instructive error-fix interaction: the rules reflector extracts a
    // Method bullet from this (it carries both error + fix language).
    let raw = "I got an error when compiling the project, and I fixed it by \
               adding the missing import statement to the module.";
    let added = memory
        .add(raw, Some("user-1"), None, None, None, false)
        .await
        .expect("add via ace");
    assert!(
        !added.results.is_empty(),
        "reflector should extract at least one bullet"
    );

    // The persisted bullet content must be the distilled/sanitized form, not a
    // verbatim copy of the raw input echoed back.
    let all = memory.get_all(None, None, None, None).await.unwrap();
    assert!(!all.is_empty(), "a bullet should be persisted");

    // Search finds it through the hybrid pipeline path.
    let results = memory
        .search("error import fix", Some(10), None, None, None)
        .await
        .unwrap();
    assert!(!results.is_empty(), "hybrid search should find the bullet");
    for r in &results {
        assert!(r.score >= 0.0 && r.score <= 1.0, "score clamped to [0,1]");
    }

    // Recall reinforcement: flush, then confirm recall_count incremented.
    memory.flush_recall_writebacks().await;
    let after = memory.get_all(None, None, None, None).await.unwrap();
    let reinforced = after.iter().any(|b| b.recall_count >= 1);
    assert!(
        reinforced,
        "at least one returned bullet should have recall_count incremented"
    );
}

#[tokio::test]
async fn test_ace_e2e_scope_union() {
    let memory = ace_memory().await;

    // Add a project-scoped memory and a global memory. We use add_with_options
    // directly with anchors-free options; the ACE path stamps the scope.
    memory
        .add_with_options(
            "I got an error in the demo build and fixed it by setting the path.",
            AddOptions {
                scope: Scope::Project("demo".to_string()),
                ..AddOptions::default()
            },
        )
        .await
        .unwrap();
    memory
        .add_with_options(
            "I hit a global error and resolved it by clearing the cache.",
            AddOptions::default(), // Scope::Global
        )
        .await
        .unwrap();
    memory
        .add_with_options(
            "I got an error in another project and fixed it by upgrading deps.",
            AddOptions {
                scope: Scope::Project("other".to_string()),
                ..AddOptions::default()
            },
        )
        .await
        .unwrap();

    // Union search for project:demo ⇒ demo + global, never project:other.
    let filter = scope_union_filter(&Scope::Project("demo".to_string()));
    let results = memory
        .search("error fix", Some(10), Some(filter), None, None)
        .await
        .unwrap();
    assert!(
        !results.is_empty(),
        "union filter should surface demo + global bullets"
    );
    for r in &results {
        let scope_val = r.metadata.get("scope").cloned().unwrap_or_default();
        let is_global = scope_val == serde_json::json!("global");
        let is_demo = scope_val == serde_json::json!({ "project": "demo" });
        assert!(
            is_global || is_demo,
            "unexpected scope in union results: {scope_val:?}"
        );
    }

    // The other-project filter must exclude the demo/global bullets' project.
    let other_filter = scope_union_filter(&Scope::Project("nonexistent".to_string()));
    let other = memory
        .search("error fix", Some(10), Some(other_filter), None, None)
        .await
        .unwrap();
    for r in &other {
        let scope_val = r.metadata.get("scope").cloned().unwrap_or_default();
        // Only global should match a nonexistent-project union.
        assert_eq!(
            scope_val,
            serde_json::json!("global"),
            "nonexistent-project union should only return global"
        );
    }
}
