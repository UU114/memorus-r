//! Integration tests for Weaviate VectorStore backend.
//! These tests require a running Weaviate instance at localhost:8080.
//! Run with: cargo test --features weaviate -- --ignored

#![cfg(feature = "weaviate")]

use memorus_core::config::VectorStoreConfig;
use memorus_core::traits::vector_store::{Payload, VectorStore};
use memorus_providers::vector::WeaviateVectorStore;
use serde_json::Value;
use std::collections::HashMap;

fn make_config() -> VectorStoreConfig {
    VectorStoreConfig {
        provider: "weaviate".to_string(),
        collection_name: "test".to_string(),
        url: Some("http://localhost:8080".to_string()),
        api_key: None,
        path: None,
        embedding_dims: None,
        extra: HashMap::new(),
    }
}

fn test_class_name() -> String {
    // Weaviate class names must start with uppercase
    format!("Testcls{}", uuid::Uuid::new_v4().simple())
}

#[tokio::test]
#[ignore]
async fn test_weaviate_create_and_delete_col() {
    let config = make_config();
    let store = WeaviateVectorStore::new(&config).unwrap();
    let class_name = test_class_name();

    // Create
    store.create_col(&class_name, 3).await.unwrap();

    // List should contain it
    let cols = store.list_cols().await.unwrap();
    // Weaviate capitalizes, so the class will be listed with capital first letter
    assert!(cols.iter().any(|c| c.eq_ignore_ascii_case(&class_name)));

    // Delete
    store.delete_col(&class_name).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_weaviate_insert_and_search() {
    let config = make_config();
    let store = WeaviateVectorStore::new(&config).unwrap();
    let class_name = test_class_name();

    store.create_col(&class_name, 3).await.unwrap();

    let mut p1 = Payload::new();
    p1.insert("tag".to_string(), Value::String("first".to_string()));
    let mut p2 = Payload::new();
    p2.insert("tag".to_string(), Value::String("second".to_string()));

    let ids = store
        .insert(&class_name, &[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]], &[p1, p2])
        .await
        .unwrap();
    assert_eq!(ids.len(), 2);

    // Search
    let results = store
        .search(&class_name, &[1.0, 0.0, 0.0], 2, None)
        .await
        .unwrap();
    assert!(!results.is_empty());

    // Cleanup
    store.delete_col(&class_name).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_weaviate_get_update_delete() {
    let config = make_config();
    let store = WeaviateVectorStore::new(&config).unwrap();
    let class_name = test_class_name();

    store.create_col(&class_name, 3).await.unwrap();

    let mut payload = Payload::new();
    payload.insert("key".to_string(), Value::String("value1".to_string()));
    let ids = store
        .insert(&class_name, &[vec![1.0, 0.0, 0.0]], &[payload])
        .await
        .unwrap();

    // Get
    let record = store.get(&class_name, &ids[0]).await.unwrap();
    assert!(record.is_some());

    // Update
    let mut new_payload = Payload::new();
    new_payload.insert("key".to_string(), Value::String("value2".to_string()));
    store
        .update(&class_name, &ids[0], None, Some(&new_payload))
        .await
        .unwrap();

    // Delete
    store.delete(&class_name, &ids).await.unwrap();

    // Cleanup
    store.delete_col(&class_name).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_weaviate_list() {
    let config = make_config();
    let store = WeaviateVectorStore::new(&config).unwrap();
    let class_name = test_class_name();

    store.create_col(&class_name, 3).await.unwrap();

    store
        .insert(
            &class_name,
            &[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
            &[Payload::new(), Payload::new()],
        )
        .await
        .unwrap();

    let records = store.list(&class_name, None, Some(10)).await.unwrap();
    assert_eq!(records.len(), 2);

    // Cleanup
    store.delete_col(&class_name).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_weaviate_col_info() {
    let config = make_config();
    let store = WeaviateVectorStore::new(&config).unwrap();
    let class_name = test_class_name();

    store.create_col(&class_name, 3).await.unwrap();
    store
        .insert(&class_name, &[vec![1.0, 0.0, 0.0]], &[Payload::new()])
        .await
        .unwrap();

    let info = store.col_info(&class_name).await.unwrap();
    assert_eq!(info.count, 1);

    // Cleanup
    store.delete_col(&class_name).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_weaviate_reset() {
    let config = make_config();
    let store = WeaviateVectorStore::new(&config).unwrap();
    let class_name = test_class_name();

    store.create_col(&class_name, 3).await.unwrap();
    store.reset().await.unwrap();

    let cols = store.list_cols().await.unwrap();
    assert!(cols.is_empty());
}
