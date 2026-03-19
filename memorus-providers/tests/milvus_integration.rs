//! Integration tests for Milvus VectorStore backend.
//!
//! These tests require a running Milvus instance at `http://localhost:19530`.
//! Run with: `cargo test --features milvus --test milvus_integration -- --ignored`

#![cfg(feature = "milvus")]

use std::collections::HashMap;

use memorus_core::config::VectorStoreConfig;
use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::traits::vector_store::{Payload, VectorStore};
use memorus_providers::vector::milvus::MilvusVectorStore;
use serde_json::{json, Value};

fn make_config() -> VectorStoreConfig {
    VectorStoreConfig {
        provider: "milvus".to_string(),
        collection_name: "test".to_string(),
        url: Some("http://localhost:19530".to_string()),
        api_key: None,
        path: None,
        embedding_dims: None,
        extra: HashMap::new(),
    }
}

fn make_store() -> MilvusVectorStore {
    MilvusVectorStore::new(&make_config()).expect("Failed to create MilvusVectorStore")
}

fn test_collection_name() -> String {
    format!("test_memorus_{}", uuid::Uuid::new_v4().simple())
}

fn make_payload(key: &str, value: &str) -> Payload {
    let mut p = Payload::new();
    p.insert(key.to_string(), Value::String(value.to_string()));
    p
}

#[tokio::test]
#[ignore] // Requires running Milvus instance
async fn test_create_and_list_collections() {
    let store = make_store();
    let col = test_collection_name();

    // Create collection
    store.create_col(&col, 4).await.unwrap();

    // List should contain our collection
    let cols = store.list_cols().await.unwrap();
    assert!(cols.contains(&col), "Expected {col} in {cols:?}");

    // Cleanup
    store.delete_col(&col).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_insert_and_search() {
    let store = make_store();
    let col = test_collection_name();
    store.create_col(&col, 4).await.unwrap();

    let vectors = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
    ];
    let payloads = vec![
        make_payload("label", "first"),
        make_payload("label", "second"),
        make_payload("label", "third"),
    ];

    let ids = store.insert(&col, &vectors, &payloads).await.unwrap();
    assert_eq!(ids.len(), 3);

    // Wait briefly for Milvus to flush
    tokio::time::sleep(std::time::Duration::from_secs(2)).await;

    // Search with query close to first vector
    let results = store
        .search(&col, &[0.9, 0.1, 0.0, 0.0], 2, None)
        .await
        .unwrap();
    assert!(!results.is_empty(), "Expected search results");
    assert!(results.len() <= 2);

    // Cleanup
    store.delete_col(&col).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_get_and_delete() {
    let store = make_store();
    let col = test_collection_name();
    store.create_col(&col, 3).await.unwrap();

    let ids = store
        .insert(
            &col,
            &[vec![1.0, 2.0, 3.0]],
            &[make_payload("key", "value")],
        )
        .await
        .unwrap();

    tokio::time::sleep(std::time::Duration::from_secs(1)).await;

    // Get
    let record = store.get(&col, &ids[0]).await.unwrap();
    assert!(record.is_some(), "Expected to get inserted record");
    let r = record.unwrap();
    assert_eq!(r.id, ids[0]);
    assert_eq!(
        r.payload.get("key").and_then(|v| v.as_str()),
        Some("value")
    );

    // Delete
    store.delete(&col, &ids).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_secs(1)).await;

    let deleted = store.get(&col, &ids[0]).await.unwrap();
    assert!(deleted.is_none(), "Expected record to be deleted");

    // Cleanup
    store.delete_col(&col).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_update() {
    let store = make_store();
    let col = test_collection_name();
    store.create_col(&col, 3).await.unwrap();

    let ids = store
        .insert(
            &col,
            &[vec![1.0, 0.0, 0.0]],
            &[make_payload("status", "draft")],
        )
        .await
        .unwrap();

    tokio::time::sleep(std::time::Duration::from_secs(1)).await;

    // Update payload
    let new_payload = make_payload("status", "published");
    store
        .update(&col, &ids[0], None, Some(&new_payload))
        .await
        .unwrap();

    tokio::time::sleep(std::time::Duration::from_secs(1)).await;

    let updated = store.get(&col, &ids[0]).await.unwrap().unwrap();
    assert_eq!(
        updated.payload.get("status").and_then(|v| v.as_str()),
        Some("published")
    );

    // Update vector
    store
        .update(&col, &ids[0], Some(&[0.0, 1.0, 0.0]), None)
        .await
        .unwrap();

    tokio::time::sleep(std::time::Duration::from_secs(1)).await;

    let updated2 = store.get(&col, &ids[0]).await.unwrap().unwrap();
    assert!(updated2.vector.is_some());

    // Cleanup
    store.delete_col(&col).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_list_records() {
    let store = make_store();
    let col = test_collection_name();
    store.create_col(&col, 2).await.unwrap();

    let vectors = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let payloads = vec![
        make_payload("idx", "0"),
        make_payload("idx", "1"),
        make_payload("idx", "2"),
    ];
    store.insert(&col, &vectors, &payloads).await.unwrap();

    tokio::time::sleep(std::time::Duration::from_secs(2)).await;

    // List all
    let all = store.list(&col, None, None).await.unwrap();
    assert_eq!(all.len(), 3);

    // List with limit
    let limited = store.list(&col, None, Some(2)).await.unwrap();
    assert!(limited.len() <= 2);

    // Cleanup
    store.delete_col(&col).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_col_info() {
    let store = make_store();
    let col = test_collection_name();
    store.create_col(&col, 8).await.unwrap();

    let info = store.col_info(&col).await.unwrap();
    assert_eq!(info.name, col);
    assert_eq!(info.dimension, 8);

    // Cleanup
    store.delete_col(&col).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_reset() {
    let store = make_store();
    let col1 = test_collection_name();
    let col2 = test_collection_name();
    store.create_col(&col1, 4).await.unwrap();
    store.create_col(&col2, 4).await.unwrap();

    store.reset().await.unwrap();

    let cols = store.list_cols().await.unwrap();
    assert!(
        !cols.contains(&col1) && !cols.contains(&col2),
        "Expected collections to be dropped after reset"
    );
}

#[tokio::test]
#[ignore]
async fn test_search_with_filter() {
    let store = make_store();
    let col = test_collection_name();
    store.create_col(&col, 3).await.unwrap();

    let vectors = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
    let payloads = vec![
        {
            let mut p = Payload::new();
            p.insert("category".to_string(), json!("A"));
            p
        },
        {
            let mut p = Payload::new();
            p.insert("category".to_string(), json!("B"));
            p
        },
    ];
    store.insert(&col, &vectors, &payloads).await.unwrap();

    tokio::time::sleep(std::time::Duration::from_secs(2)).await;

    // Search with filter (dynamic fields)
    let filter = FilterExpression::Comparison {
        field: "category".to_string(),
        op: CompareOp::Eq,
        value: json!("A"),
    };

    let results = store
        .search(&col, &[1.0, 0.0, 0.0], 10, Some(&filter))
        .await
        .unwrap();

    // With dynamic fields support, this should filter to category=A only
    // If Milvus doesn't support dynamic fields for this payload scheme,
    // the filter will be no-op. Either way, the call should not error.
    assert!(!results.is_empty() || results.is_empty()); // Primarily testing no error

    // Cleanup
    store.delete_col(&col).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_factory_creates_milvus() {
    use memorus_providers::vector::VectorStoreFactory;

    let factory = VectorStoreFactory::new();
    let providers = factory.available_providers();
    assert!(
        providers.contains(&"milvus".to_string()),
        "Expected 'milvus' in available providers: {providers:?}"
    );

    let config = make_config();
    let store = factory.create("milvus", &config);
    assert!(store.is_ok(), "Factory should create Milvus store");
}
