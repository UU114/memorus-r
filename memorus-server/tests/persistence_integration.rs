//! Persistence integration tests for the stateful server wiring.
//!
//! Builds an `AsyncMemory` on a temp on-disk sqlite path via the server's
//! config-driven factory, mutates it (add + decay-sweep persist + delete),
//! then re-opens a FRESH memory on the SAME path and asserts the changes
//! survived. Fully offline — sqlite + MockEmbedder, no LLM/network.

use std::sync::Arc;

use memorus_core::config::{MemorusConfig, VectorStoreConfig};
use memorus_core::engine::MetadataPatchEntry;
use memorus_core::memory::AsyncMemory;
use memorus_core::models::SourceRef;
use memorus_server::mcp::McpServer;
use memorus_server::memory_factory::{build_memory_from_config, is_persistent_store};
use serde_json::{json, Value};

/// Build a config selecting a persistent sqlite store at `db_path`.
fn sqlite_config(db_path: &str) -> MemorusConfig {
    let mut config = MemorusConfig::default();
    config.memory.vector_store = VectorStoreConfig {
        provider: "sqlite".to_string(),
        collection_name: "memories".to_string(),
        url: None,
        api_key: None,
        path: Some(db_path.to_string()),
        embedding_dims: Some(384),
        extra: Default::default(),
    };
    config
}

/// Drive an MCP tool and return the parsed JSON result.
async fn mcp_call(server: &mut McpServer, name: &str, args: Value) -> Value {
    // Ensure the initialize handshake is complete (idempotent) before tool use.
    server
        .handle_message(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
        .await;
    let msg = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": { "name": name, "arguments": args }
    });
    let raw = serde_json::to_string(&msg).unwrap();
    let resp = server.handle_message(&raw).await.unwrap();
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    serde_json::from_str(text).unwrap()
}

#[test]
fn test_is_persistent_store_classification() {
    // mock -> transient
    let mut c = MemorusConfig::default();
    c.memory.vector_store.provider = "mock".to_string();
    assert!(!is_persistent_store(&c));

    // sqlite without path -> transient (:memory:)
    let mut c = MemorusConfig::default();
    c.memory.vector_store.provider = "sqlite".to_string();
    c.memory.vector_store.path = None;
    assert!(!is_persistent_store(&c));

    // sqlite with path -> persistent
    let c = sqlite_config("/tmp/whatever.db");
    assert!(is_persistent_store(&c));
}

#[tokio::test(flavor = "multi_thread")]
async fn test_add_survives_reopen_on_sqlite_path() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("mem.db");
    let db_path = db.to_string_lossy().to_string();

    // First instance: add a bullet.
    {
        let mem = build_memory_from_config(sqlite_config(&db_path))
            .await
            .unwrap();
        mem.add("Persistent fact: sqlite survives restart", None, None, None, None, false)
            .await
            .unwrap();
        let all = mem.get_all(None, None, None, None).await.unwrap();
        assert_eq!(all.len(), 1, "bullet added in first instance");
    }

    // Second instance on the SAME path: the bullet must still be there.
    let mem2 = build_memory_from_config(sqlite_config(&db_path))
        .await
        .unwrap();
    let all = mem2.get_all(None, None, None, None).await.unwrap();
    assert_eq!(all.len(), 1, "bullet must persist across a fresh open");
    assert!(all[0].content.contains("Persistent fact"));
}

#[tokio::test(flavor = "multi_thread")]
async fn test_decay_sweep_persists_true_on_sqlite() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sweep.db");
    let db_path = db.to_string_lossy().to_string();

    let mem = Arc::new(
        build_memory_from_config(sqlite_config(&db_path))
            .await
            .unwrap(),
    );
    mem.add("Decay subject one", None, None, None, None, false)
        .await
        .unwrap();

    let mut server = McpServer::from_memory(mem.clone());
    let result = mcp_call(&mut server, "run_decay_sweep", json!({})).await;

    // On a persistent backend the honesty flag flips to true.
    assert_eq!(
        result.get("persisted").and_then(|v| v.as_bool()),
        Some(true),
        "decay sweep on sqlite must report persisted=true"
    );
    assert!(result.get("persisted_weight_updates").is_some());
    assert!(result.get("persisted_archived").is_some());
}

#[tokio::test(flavor = "multi_thread")]
async fn test_decay_sweep_persisted_false_on_mock() {
    // A mock store (default) keeps the honest persisted=false.
    let mem = Arc::new(AsyncMemory::default_async().await.unwrap());
    mem.add("Mock decay subject", None, None, None, None, false)
        .await
        .unwrap();
    let mut server = McpServer::from_memory(mem);
    let result = mcp_call(&mut server, "run_decay_sweep", json!({})).await;
    assert_eq!(
        result.get("persisted").and_then(|v| v.as_bool()),
        Some(false),
        "decay sweep on mock store must stay honest (persisted=false)"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_persist_decay_sweep_weight_update_survives_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("weights.db");
    let db_path = db.to_string_lossy().to_string();

    let bullet_id;
    {
        let mem = build_memory_from_config(sqlite_config(&db_path))
            .await
            .unwrap();
        mem.add("Weight persistence subject", None, None, None, None, false)
            .await
            .unwrap();
        let all = mem.get_all(None, None, None, None).await.unwrap();
        bullet_id = all[0].id;

        // Persist a recomputed weight for this active bullet.
        let (updated, archived) = mem
            .persist_decay_sweep(&[(bullet_id, 0.4242)], &[])
            .await
            .unwrap();
        assert_eq!(updated, 1, "one weight rewrite applied");
        assert_eq!(archived, 0);
    }

    // Re-open on the same path: the rewritten weight must be durable.
    let mem2 = build_memory_from_config(sqlite_config(&db_path))
        .await
        .unwrap();
    let all = mem2.get_all(None, None, None, None).await.unwrap();
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].id, bullet_id);
    assert!(
        (all[0].decay_weight - 0.4242).abs() < 1e-6,
        "persisted decay_weight must survive reopen, got {}",
        all[0].decay_weight
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_persist_metadata_patch_sources_survive_reopen() {
    // A metadata patch (provenance source enrichment from a consolidate merge)
    // must rewrite the winner's payload in place and survive a fresh open —
    // mirroring the decay-sweep persistence guarantee. All other fields on the
    // bullet must be preserved by the whole-payload rewrite.
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("patch.db");
    let db_path = db.to_string_lossy().to_string();

    let bullet_id;
    {
        let mem = build_memory_from_config(sqlite_config(&db_path))
            .await
            .unwrap();
        mem.add("Patch subject content", None, None, None, None, false)
            .await
            .unwrap();
        let all = mem.get_all(None, None, None, None).await.unwrap();
        bullet_id = all[0].id;
        assert!(all[0].sources.is_empty(), "fresh bullet starts with no sources");

        // Apply a metadata patch enriching provenance + supersede markers.
        let now = chrono::Utc::now();
        let src = SourceRef {
            conversation_id: "conv-1".to_string(),
            turn_hash: SourceRef::compute_turn_hash("turn text"),
            turn_offset: 0,
            timestamp: now,
            role: "user".to_string(),
        };
        let entry = MetadataPatchEntry {
            sources: Some(vec![src]),
            supersedes: Some(vec![uuid::Uuid::new_v4()]),
            updated_at: Some(now),
            ..Default::default()
        };
        let patched = mem
            .persist_metadata_patch(&[(bullet_id, entry)])
            .await
            .unwrap();
        assert_eq!(patched, 1, "one metadata patch applied");
    }

    // Re-open on the same path: the patched sources must be durable, and the
    // bullet's original content must be preserved by the whole-payload rewrite.
    let mem2 = build_memory_from_config(sqlite_config(&db_path))
        .await
        .unwrap();
    let all = mem2.get_all(None, None, None, None).await.unwrap();
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].id, bullet_id);
    assert!(
        all[0].content.contains("Patch subject content"),
        "non-patched fields must be preserved across rewrite"
    );
    assert_eq!(
        all[0].sources.len(),
        1,
        "patched provenance source must survive reopen"
    );
    assert_eq!(all[0].sources[0].conversation_id, "conv-1");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_persist_decay_sweep_archive_delete_survives_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("archive.db");
    let db_path = db.to_string_lossy().to_string();

    let archive_id;
    let keep_id;
    {
        let mem = build_memory_from_config(sqlite_config(&db_path))
            .await
            .unwrap();
        mem.add("Archive me", None, None, None, None, false)
            .await
            .unwrap();
        mem.add("Keep me", None, None, None, None, false)
            .await
            .unwrap();
        let all = mem.get_all(None, None, None, None).await.unwrap();
        assert_eq!(all.len(), 2);
        archive_id = all
            .iter()
            .find(|b| b.content.contains("Archive"))
            .unwrap()
            .id;
        keep_id = all.iter().find(|b| b.content.contains("Keep")).unwrap().id;

        // Archive (delete) one bullet by its UUID through the persist path.
        let (updated, archived) =
            mem.persist_decay_sweep(&[], &[archive_id]).await.unwrap();
        assert_eq!(updated, 0);
        assert_eq!(archived, 1, "archive delete resolved + applied");
    }

    // Re-open: the archived bullet is gone, the kept bullet remains.
    let mem2 = build_memory_from_config(sqlite_config(&db_path))
        .await
        .unwrap();
    let all = mem2.get_all(None, None, None, None).await.unwrap();
    assert_eq!(all.len(), 1, "archived bullet must be durably deleted");
    assert_eq!(all[0].id, keep_id);
}
