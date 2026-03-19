//! Integration tests for ChromaDB VectorStore backend.
//! These tests require a running ChromaDB instance at localhost:8000.
//! Run with: cargo test --features chroma -- --ignored

#![cfg(feature = "chroma")]

use memorus_core::config::VectorStoreConfig;
use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::traits::vector_store::{Payload, VectorStore};
use memorus_providers::vector::ChromaVectorStore;
use serde_json::Value;
use std::collections::HashMap;

fn make_config() -> VectorStoreConfig {
    VectorStoreConfig {
        provider: "chroma".to_string(),
        collection_name: "test".to_string(),
        url: Some("http://localhost:8000".to_string()),
        api_key: None,
        path: None,
        embedding_dims: None,
        extra: HashMap::new(),
    }
}

fn test_collection_name() -> String {
    format!("test_chroma_{}", uuid::Uuid::new_v4().simple())
}

#[tokio::test]
#[ignore]
async fn test_chroma_create_and_delete_col() {
    let config = make_config();
    let store = ChromaVectorStore::new(&config).unwrap();
    let col_name = test_collection_name();

    // Create
    store.create_col(&col_name, 3).await.unwrap();

    // List should contain it
    let cols = store.list_cols().await.unwrap();
    assert!(cols.contains(&col_name));

    // Delete
    store.delete_col(&col_name).await.unwrap();

    // List should not contain it
    let cols = store.list_cols().await.unwrap();
    assert!(!cols.contains(&col_name));
}

#[tokio::test]
#[ignore]
async fn test_chroma_insert_and_search() {
    let config = make_config();
    let store = ChromaVectorStore::new(&config).unwrap();
    let col_name = test_collection_name();

    store.create_col(&col_name, 3).await.unwrap();

    let vectors = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
    let mut p1 = Payload::new();
    p1.insert("tag".to_string(), Value::String("first".to_string()));
    let mut p2 = Payload::new();
    p2.insert("tag".to_string(), Value::String("second".to_string()));
    let payloads = vec![p1, p2];

    let ids = store.insert(&col_name, &vectors, &payloads).await.unwrap();
    assert_eq!(ids.len(), 2);

    // Search
    let results = store
        .search(&col_name, &[1.0, 0.0, 0.0], 2, None)
        .await
        .unwrap();
    assert!(!results.is_empty());

    // Cleanup
    store.delete_col(&col_name).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_chroma_get_update_delete() {
    let config = make_config();
    let store = ChromaVectorStore::new(&config).unwrap();
    let col_name = test_collection_name();

    store.create_col(&col_name, 3).await.unwrap();

    let mut payload = Payload::new();
    payload.insert("key".to_string(), Value::String("value1".to_string()));
    let ids = store
        .insert(&col_name, &[vec![1.0, 0.0, 0.0]], &[payload])
        .await
        .unwrap();

    // Get
    let record = store.get(&col_name, &ids[0]).await.unwrap();
    assert!(record.is_some());

    // Update payload
    let mut new_payload = Payload::new();
    new_payload.insert("key".to_string(), Value::String("value2".to_string()));
    store
        .update(&col_name, &ids[0], None, Some(&new_payload))
        .await
        .unwrap();

    // Delete
    store.delete(&col_name, &ids).await.unwrap();

    // Get should return None (empty)
    let record = store.get(&col_name, &ids[0]).await.unwrap();
    assert!(record.is_none());

    // Cleanup
    store.delete_col(&col_name).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_chroma_search_with_filter() {
    let config = make_config();
    let store = ChromaVectorStore::new(&config).unwrap();
    let col_name = test_collection_name();

    store.create_col(&col_name, 3).await.unwrap();

    let mut p1 = Payload::new();
    p1.insert("category".to_string(), Value::String("a".to_string()));
    let mut p2 = Payload::new();
    p2.insert("category".to_string(), Value::String("b".to_string()));

    store
        .insert(
            &col_name,
            &[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
            &[p1, p2],
        )
        .await
        .unwrap();

    let filter = FilterExpression::Comparison {
        field: "category".to_string(),
        op: CompareOp::Eq,
        value: Value::String("a".to_string()),
    };

    let results = store
        .search(&col_name, &[1.0, 0.0, 0.0], 10, Some(&filter))
        .await
        .unwrap();

    // Should only find the vector with category "a"
    assert_eq!(results.len(), 1);

    // Cleanup
    store.delete_col(&col_name).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_chroma_col_info() {
    let config = make_config();
    let store = ChromaVectorStore::new(&config).unwrap();
    let col_name = test_collection_name();

    store.create_col(&col_name, 3).await.unwrap();
    store
        .insert(&col_name, &[vec![1.0, 0.0, 0.0]], &[Payload::new()])
        .await
        .unwrap();

    let info = store.col_info(&col_name).await.unwrap();
    assert_eq!(info.name, col_name);
    assert_eq!(info.count, 1);

    // Cleanup
    store.delete_col(&col_name).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_chroma_reset() {
    let config = make_config();
    let store = ChromaVectorStore::new(&config).unwrap();
    let col_name = test_collection_name();

    store.create_col(&col_name, 3).await.unwrap();
    store.reset().await.unwrap();

    let cols = store.list_cols().await.unwrap();
    assert!(!cols.contains(&col_name));
}
