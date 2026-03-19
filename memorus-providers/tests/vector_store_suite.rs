//! Unified integration test suite for all VectorStore backends.
//!
//! Uses a macro to generate identical test cases for each backend,
//! ensuring consistent behavior across all implementations.
//!
//! Run always-available backends:
//!   cargo test -p memorus-providers --test vector_store_suite --features sqlite,faiss
//!
//! Run with external backends (requires running services):
//!   TEST_QDRANT=1 cargo test -p memorus-providers --test vector_store_suite --features sqlite,faiss,qdrant

use memorus_core::config::VectorStoreConfig;
use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::traits::vector_store::{
    mock::MockVectorStore, Payload, VectorStore,
};
use serde_json::json;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Test data generation helpers
// ---------------------------------------------------------------------------

/// Generate a deterministic vector of given dimension using a seed.
fn gen_vector(dim: usize, seed: usize) -> Vec<f32> {
    (0..dim)
        .map(|i| ((i + seed) as f32 * 0.1).sin())
        .collect()
}

/// Generate a payload with index, category, and text fields.
fn gen_payload(index: usize) -> Payload {
    let mut p = Payload::new();
    p.insert("index".to_string(), json!(index));
    p.insert(
        "category".to_string(),
        json!(["A", "B", "C"][index % 3]),
    );
    p.insert("text".to_string(), json!(format!("document {index}")));
    p
}

/// Generate a unique collection name to avoid test interference.
fn unique_col(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::new_v4().simple())
}

// ---------------------------------------------------------------------------
// Test suite macro — generates a module of standard tests for a backend
// ---------------------------------------------------------------------------

/// Generate the standard VectorStore test suite for a backend that is always
/// available (no environment-variable gate).
macro_rules! vector_store_test_suite {
    // Variant: always-available backend
    ($name:ident, $setup:expr) => {
        mod $name {
            use super::*;

            async fn setup() -> Box<dyn VectorStore> {
                let factory: fn() -> std::pin::Pin<
                    Box<dyn std::future::Future<Output = Box<dyn VectorStore>> + Send>,
                > = $setup;
                factory().await
            }

            #[tokio::test]
            async fn test_create_collection() {
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();
                let info = store.col_info(&col).await.unwrap();
                assert_eq!(info.name, col);
                assert_eq!(info.count, 0);
                // cleanup
                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_insert_and_get() {
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();

                let vecs = vec![gen_vector(8, 42)];
                let payloads = vec![gen_payload(0)];
                let ids = store.insert(&col, &vecs, &payloads).await.unwrap();
                assert_eq!(ids.len(), 1);

                let record = store.get(&col, &ids[0]).await.unwrap();
                assert!(record.is_some(), "inserted record should be retrievable");
                let record = record.unwrap();
                assert_eq!(record.id, ids[0]);
                assert_eq!(record.payload.get("index"), Some(&json!(0)));

                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_insert_batch() {
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();

                let count = 50;
                let vecs: Vec<Vec<f32>> =
                    (0..count).map(|i| gen_vector(8, i)).collect();
                let payloads: Vec<Payload> =
                    (0..count).map(gen_payload).collect();
                let ids = store.insert(&col, &vecs, &payloads).await.unwrap();
                assert_eq!(ids.len(), count);

                let info = store.col_info(&col).await.unwrap();
                assert_eq!(info.count, count as u64);

                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_search_basic() {
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();

                let vecs: Vec<Vec<f32>> =
                    (0..10).map(|i| gen_vector(8, i)).collect();
                let payloads: Vec<Payload> =
                    (0..10).map(gen_payload).collect();
                store.insert(&col, &vecs, &payloads).await.unwrap();

                let query = gen_vector(8, 0);
                let results =
                    store.search(&col, &query, 5, None).await.unwrap();
                assert!(
                    !results.is_empty(),
                    "search should return at least one result"
                );
                assert!(
                    results.len() <= 5,
                    "search should respect limit"
                );

                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_search_with_filter_eq() {
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();

                let vecs: Vec<Vec<f32>> =
                    (0..9).map(|i| gen_vector(8, i)).collect();
                let payloads: Vec<Payload> =
                    (0..9).map(gen_payload).collect();
                store.insert(&col, &vecs, &payloads).await.unwrap();

                // Filter: category == "A" (indices 0, 3, 6)
                let filter = FilterExpression::Comparison {
                    field: "category".to_string(),
                    op: CompareOp::Eq,
                    value: json!("A"),
                };

                let results = store
                    .search(&col, &gen_vector(8, 0), 20, Some(&filter))
                    .await
                    .unwrap();

                for r in &results {
                    assert_eq!(
                        r.payload.get("category"),
                        Some(&json!("A")),
                        "filtered results must match category=A"
                    );
                }

                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_search_with_filter_and() {
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();

                let vecs: Vec<Vec<f32>> =
                    (0..9).map(|i| gen_vector(8, i)).collect();
                let payloads: Vec<Payload> =
                    (0..9).map(gen_payload).collect();
                store.insert(&col, &vecs, &payloads).await.unwrap();

                // Filter: category == "A" AND index == 0
                let filter = FilterExpression::And(vec![
                    FilterExpression::Comparison {
                        field: "category".to_string(),
                        op: CompareOp::Eq,
                        value: json!("A"),
                    },
                    FilterExpression::Comparison {
                        field: "index".to_string(),
                        op: CompareOp::Eq,
                        value: json!(0),
                    },
                ]);

                let results = store
                    .search(&col, &gen_vector(8, 0), 20, Some(&filter))
                    .await
                    .unwrap();

                for r in &results {
                    assert_eq!(r.payload.get("category"), Some(&json!("A")));
                    assert_eq!(r.payload.get("index"), Some(&json!(0)));
                }

                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_search_empty() {
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();

                let query = gen_vector(8, 0);
                let results =
                    store.search(&col, &query, 5, None).await.unwrap();
                assert!(
                    results.is_empty(),
                    "search on empty collection should return no results"
                );

                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_update_payload() {
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();

                let ids = store
                    .insert(&col, &[gen_vector(8, 0)], &[gen_payload(0)])
                    .await
                    .unwrap();

                let mut new_payload = Payload::new();
                new_payload.insert("index".to_string(), json!(999));
                new_payload.insert("category".to_string(), json!("Z"));
                new_payload.insert("text".to_string(), json!("updated"));

                store
                    .update(&col, &ids[0], None, Some(&new_payload))
                    .await
                    .unwrap();

                let record =
                    store.get(&col, &ids[0]).await.unwrap().unwrap();
                assert_eq!(record.payload.get("index"), Some(&json!(999)));
                assert_eq!(
                    record.payload.get("category"),
                    Some(&json!("Z"))
                );

                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_update_vector() {
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();

                let ids = store
                    .insert(&col, &[gen_vector(8, 0)], &[gen_payload(0)])
                    .await
                    .unwrap();

                let new_vec = gen_vector(8, 99);
                store
                    .update(&col, &ids[0], Some(&new_vec), None)
                    .await
                    .unwrap();

                let record =
                    store.get(&col, &ids[0]).await.unwrap().unwrap();
                if let Some(v) = &record.vector {
                    // Vector should have been updated
                    assert_eq!(v.len(), 8);
                    // Check it matches the new vector (float comparison)
                    for (a, b) in v.iter().zip(new_vec.iter()) {
                        assert!(
                            (a - b).abs() < 1e-5,
                            "vector element mismatch: {a} vs {b}"
                        );
                    }
                }
                // Some backends may not return vectors in get(); that's acceptable.

                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_delete() {
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();

                let ids = store
                    .insert(&col, &[gen_vector(8, 0)], &[gen_payload(0)])
                    .await
                    .unwrap();

                // Verify it exists
                assert!(store.get(&col, &ids[0]).await.unwrap().is_some());

                // Delete
                store.delete(&col, &ids).await.unwrap();

                // Verify it's gone
                let record = store.get(&col, &ids[0]).await.unwrap();
                assert!(
                    record.is_none(),
                    "deleted record should not be retrievable"
                );

                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_delete_nonexistent() {
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();

                // Deleting a nonexistent ID should not error
                let result = store
                    .delete(&col, &["nonexistent-id-12345".to_string()])
                    .await;
                assert!(
                    result.is_ok(),
                    "deleting nonexistent ID should not error"
                );

                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_list_collections() {
                let store = setup().await;
                let col1 = unique_col(stringify!($name));
                let col2 = unique_col(stringify!($name));

                store.create_col(&col1, 8).await.unwrap();
                store.create_col(&col2, 8).await.unwrap();

                let cols = store.list_cols().await.unwrap();
                assert!(
                    cols.contains(&col1),
                    "list_cols should contain {col1}"
                );
                assert!(
                    cols.contains(&col2),
                    "list_cols should contain {col2}"
                );

                let _ = store.delete_col(&col1).await;
                let _ = store.delete_col(&col2).await;
            }

            #[tokio::test]
            async fn test_delete_collection() {
                let store = setup().await;
                let col = unique_col(stringify!($name));

                store.create_col(&col, 8).await.unwrap();
                let cols_before = store.list_cols().await.unwrap();
                assert!(cols_before.contains(&col));

                store.delete_col(&col).await.unwrap();
                let cols_after = store.list_cols().await.unwrap();
                assert!(
                    !cols_after.contains(&col),
                    "deleted collection should not appear in list_cols"
                );
            }

            #[tokio::test]
            async fn test_reset() {
                let store = setup().await;
                let col1 = unique_col(stringify!($name));
                let col2 = unique_col(stringify!($name));

                store.create_col(&col1, 8).await.unwrap();
                store.create_col(&col2, 8).await.unwrap();

                store.reset().await.unwrap();

                let cols = store.list_cols().await.unwrap();
                assert!(
                    !cols.contains(&col1),
                    "after reset, col1 should be gone"
                );
                assert!(
                    !cols.contains(&col2),
                    "after reset, col2 should be gone"
                );
            }

            #[tokio::test]
            async fn test_score_ordering() {
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();

                let vecs: Vec<Vec<f32>> =
                    (0..10).map(|i| gen_vector(8, i)).collect();
                let payloads: Vec<Payload> =
                    (0..10).map(gen_payload).collect();
                store.insert(&col, &vecs, &payloads).await.unwrap();

                let query = gen_vector(8, 0);
                let results =
                    store.search(&col, &query, 10, None).await.unwrap();

                // Scores should be in descending order
                // (higher score = more similar)
                for w in results.windows(2) {
                    assert!(
                        w[0].score >= w[1].score,
                        "results should be sorted by score desc: {} >= {}",
                        w[0].score,
                        w[1].score
                    );
                }

                let _ = store.delete_col(&col).await;
            }
        }
    };

    // Variant: env-gated backend (skip if env var is not set)
    ($name:ident, $setup:expr, env = $env:expr) => {
        mod $name {
            use super::*;

            fn should_run() -> bool {
                std::env::var($env).is_ok()
            }

            async fn setup() -> Box<dyn VectorStore> {
                let factory: fn() -> std::pin::Pin<
                    Box<dyn std::future::Future<Output = Box<dyn VectorStore>> + Send>,
                > = $setup;
                factory().await
            }

            #[tokio::test]
            async fn test_create_collection() {
                if !should_run() {
                    eprintln!("Skipping {}::test_create_collection (set {} to enable)", stringify!($name), $env);
                    return;
                }
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();
                let info = store.col_info(&col).await.unwrap();
                assert_eq!(info.name, col);
                assert_eq!(info.count, 0);
                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_insert_and_get() {
                if !should_run() {
                    eprintln!("Skipping {}::test_insert_and_get (set {} to enable)", stringify!($name), $env);
                    return;
                }
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();
                let ids = store
                    .insert(&col, &[gen_vector(8, 42)], &[gen_payload(0)])
                    .await
                    .unwrap();
                assert_eq!(ids.len(), 1);
                let record = store.get(&col, &ids[0]).await.unwrap();
                assert!(record.is_some());
                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_search_basic() {
                if !should_run() {
                    eprintln!("Skipping {}::test_search_basic (set {} to enable)", stringify!($name), $env);
                    return;
                }
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();
                let vecs: Vec<Vec<f32>> =
                    (0..10).map(|i| gen_vector(8, i)).collect();
                let payloads: Vec<Payload> =
                    (0..10).map(gen_payload).collect();
                store.insert(&col, &vecs, &payloads).await.unwrap();
                let results = store
                    .search(&col, &gen_vector(8, 0), 5, None)
                    .await
                    .unwrap();
                assert!(!results.is_empty());
                assert!(results.len() <= 5);
                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_delete() {
                if !should_run() {
                    eprintln!("Skipping {}::test_delete (set {} to enable)", stringify!($name), $env);
                    return;
                }
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();
                let ids = store
                    .insert(&col, &[gen_vector(8, 0)], &[gen_payload(0)])
                    .await
                    .unwrap();
                store.delete(&col, &ids).await.unwrap();
                let record = store.get(&col, &ids[0]).await.unwrap();
                assert!(record.is_none());
                let _ = store.delete_col(&col).await;
            }

            #[tokio::test]
            async fn test_reset() {
                if !should_run() {
                    eprintln!("Skipping {}::test_reset (set {} to enable)", stringify!($name), $env);
                    return;
                }
                let store = setup().await;
                let col = unique_col(stringify!($name));
                store.create_col(&col, 8).await.unwrap();
                store.reset().await.unwrap();
                let cols = store.list_cols().await.unwrap();
                assert!(!cols.contains(&col));
            }
        }
    };
}

// ===========================================================================
// Backend instantiations
// ===========================================================================

// --- MockVectorStore (always available) ---
vector_store_test_suite!(mock_vector_store, || -> std::pin::Pin<
    Box<dyn std::future::Future<Output = Box<dyn VectorStore>> + Send>,
> {
    Box::pin(async { Box::new(MockVectorStore::new()) as Box<dyn VectorStore> })
});

// --- SQLite backend (feature = "sqlite") ---
#[cfg(feature = "sqlite")]
vector_store_test_suite!(sqlite_vector_store, || -> std::pin::Pin<
    Box<dyn std::future::Future<Output = Box<dyn VectorStore>> + Send>,
> {
    Box::pin(async {
        use memorus_providers::vector::SqliteVectorStore;
        let config = VectorStoreConfig {
            provider: "sqlite".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: None,
            path: None, // in-memory
            embedding_dims: None,
            extra: HashMap::new(),
        };
        Box::new(SqliteVectorStore::new(&config).unwrap()) as Box<dyn VectorStore>
    })
});

// --- FAISS backend (feature = "faiss") ---
#[cfg(feature = "faiss")]
vector_store_test_suite!(faiss_vector_store, || -> std::pin::Pin<
    Box<dyn std::future::Future<Output = Box<dyn VectorStore>> + Send>,
> {
    Box::pin(async {
        use memorus_providers::vector::FaissVectorStore;
        let config = VectorStoreConfig {
            provider: "faiss".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: None,
            path: None, // no persistence
            embedding_dims: None,
            extra: HashMap::new(),
        };
        Box::new(FaissVectorStore::new(&config).unwrap()) as Box<dyn VectorStore>
    })
});

// --- LanceDB backend (feature = "lancedb") ---
#[cfg(feature = "lancedb")]
vector_store_test_suite!(lancedb_vector_store, || -> std::pin::Pin<
    Box<dyn std::future::Future<Output = Box<dyn VectorStore>> + Send>,
> {
    Box::pin(async {
        use memorus_providers::vector::LanceDbVectorStore;
        let config = VectorStoreConfig {
            provider: "lancedb".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: HashMap::new(),
        };
        Box::new(LanceDbVectorStore::new(&config).unwrap()) as Box<dyn VectorStore>
    })
});

// --- HNSW backend (feature = "hnsw") ---
#[cfg(feature = "hnsw")]
vector_store_test_suite!(hnsw_vector_store, || -> std::pin::Pin<
    Box<dyn std::future::Future<Output = Box<dyn VectorStore>> + Send>,
> {
    Box::pin(async {
        use memorus_providers::vector::HnswVectorStore;
        let config = VectorStoreConfig {
            provider: "hnsw".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: HashMap::new(),
        };
        Box::new(HnswVectorStore::new(&config).unwrap()) as Box<dyn VectorStore>
    })
});
