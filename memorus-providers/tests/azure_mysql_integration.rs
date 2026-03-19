//! Integration tests for Azure MySQL VectorStore backend.
//! These tests require a running MySQL instance.
//! Run with: cargo test --features azure-mysql -- --ignored
//!
//! Set AZURE_MYSQL_TEST_URL environment variable, e.g.:
//!   AZURE_MYSQL_TEST_URL=mysql://user:pass@localhost/memorus_test

#![cfg(feature = "azure-mysql")]

use memorus_core::config::VectorStoreConfig;
use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::traits::vector_store::{Payload, VectorStore};
use memorus_providers::vector::AzureMysqlVectorStore;
use serde_json::Value;
use std::collections::HashMap;

fn make_config() -> VectorStoreConfig {
    let url = std::env::var("AZURE_MYSQL_TEST_URL")
        .unwrap_or_else(|_| "mysql://root:root@localhost/memorus_test".to_string());
    VectorStoreConfig {
        provider: "azure-mysql".to_string(),
        collection_name: "test".to_string(),
        url: Some(url),
        api_key: None,
        path: None,
        embedding_dims: None,
        extra: HashMap::new(),
    }
}

fn test_collection_name() -> String {
    format!("test_mysql_{}", uuid::Uuid::new_v4().simple())
}

#[tokio::test]
#[ignore]
async fn test_azure_mysql_create_and_delete_col() {
    let config = make_config();
    let store = AzureMysqlVectorStore::new(&config).unwrap();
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
async fn test_azure_mysql_insert_and_search() {
    let config = make_config();
    let store = AzureMysqlVectorStore::new(&config).unwrap();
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

    // Search - closest to [1,0,0] should be the first vector (cosine similarity)
    let results = store
        .search(&col_name, &[1.0, 0.0, 0.0], 2, None)
        .await
        .unwrap();
    assert!(!results.is_empty());
    // First result should have highest similarity
    assert!(results[0].score > results.last().unwrap().score || results.len() == 1);

    // Cleanup
    store.delete_col(&col_name).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_azure_mysql_get_update_delete() {
    let config = make_config();
    let store = AzureMysqlVectorStore::new(&config).unwrap();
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
    let record = record.unwrap();
    assert_eq!(record.id, ids[0]);
    assert!(record.vector.is_some());
    assert_eq!(record.vector.unwrap().len(), 3);

    // Update payload
    let mut new_payload = Payload::new();
    new_payload.insert("key".to_string(), Value::String("value2".to_string()));
    store
        .update(&col_name, &ids[0], None, Some(&new_payload))
        .await
        .unwrap();

    let updated = store.get(&col_name, &ids[0]).await.unwrap().unwrap();
    assert_eq!(
        updated.payload.get("key").unwrap(),
        &Value::String("value2".to_string())
    );

    // Delete
    store.delete(&col_name, &ids).await.unwrap();
    let record = store.get(&col_name, &ids[0]).await.unwrap();
    assert!(record.is_none());

    // Cleanup
    store.delete_col(&col_name).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_azure_mysql_search_with_filter() {
    let config = make_config();
    let store = AzureMysqlVectorStore::new(&config).unwrap();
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

    assert_eq!(results.len(), 1);

    // Cleanup
    store.delete_col(&col_name).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_azure_mysql_col_info() {
    let config = make_config();
    let store = AzureMysqlVectorStore::new(&config).unwrap();
    let col_name = test_collection_name();

    store.create_col(&col_name, 3).await.unwrap();
    store
        .insert(&col_name, &[vec![1.0, 0.0, 0.0]], &[Payload::new()])
        .await
        .unwrap();

    let info = store.col_info(&col_name).await.unwrap();
    assert_eq!(info.name, col_name);
    assert_eq!(info.count, 1);
    assert_eq!(info.dimension, 3);

    // Cleanup
    store.delete_col(&col_name).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_azure_mysql_list_with_filter() {
    let config = make_config();
    let store = AzureMysqlVectorStore::new(&config).unwrap();
    let col_name = test_collection_name();

    store.create_col(&col_name, 3).await.unwrap();

    let mut p1 = Payload::new();
    p1.insert("status".to_string(), Value::String("active".to_string()));
    let mut p2 = Payload::new();
    p2.insert("status".to_string(), Value::String("archived".to_string()));

    store
        .insert(
            &col_name,
            &[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
            &[p1, p2],
        )
        .await
        .unwrap();

    let filter = FilterExpression::Comparison {
        field: "status".to_string(),
        op: CompareOp::Eq,
        value: Value::String("active".to_string()),
    };

    let records = store.list(&col_name, Some(&filter), None).await.unwrap();
    assert_eq!(records.len(), 1);

    // Cleanup
    store.delete_col(&col_name).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_azure_mysql_reset() {
    let config = make_config();
    let store = AzureMysqlVectorStore::new(&config).unwrap();
    let col_name = test_collection_name();

    store.create_col(&col_name, 3).await.unwrap();
    store.reset().await.unwrap();

    let cols = store.list_cols().await.unwrap();
    assert!(!cols.contains(&col_name));
}
