//! Integration tests for Pinecone VectorStore backend.
//! These tests require a Pinecone account and API key.
//! Set environment variables:
//!   PINECONE_API_KEY - your API key
//!   PINECONE_DATA_URL - your index data plane URL
//! Run with: cargo test --features pinecone -- --ignored

#![cfg(feature = "pinecone")]

use memorus_core::config::VectorStoreConfig;
use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::traits::vector_store::{Payload, VectorStore};
use memorus_providers::vector::PineconeVectorStore;
use serde_json::Value;
use std::collections::HashMap;

fn make_config() -> Option<VectorStoreConfig> {
    let api_key = std::env::var("PINECONE_API_KEY").ok()?;
    let data_url = std::env::var("PINECONE_DATA_URL").ok()?;

    Some(VectorStoreConfig {
        provider: "pinecone".to_string(),
        collection_name: "test".to_string(),
        url: Some(data_url),
        api_key: Some(api_key),
        path: None,
        embedding_dims: None,
        extra: HashMap::new(),
    })
}

fn test_namespace() -> String {
    format!("test-ns-{}", uuid::Uuid::new_v4().simple())
}

#[tokio::test]
#[ignore]
async fn test_pinecone_insert_and_search() {
    let config = match make_config() {
        Some(c) => c,
        None => {
            eprintln!("Skipping: PINECONE_API_KEY / PINECONE_DATA_URL not set");
            return;
        }
    };
    let store = PineconeVectorStore::new(&config).unwrap();
    let ns = test_namespace();

    let mut p1 = Payload::new();
    p1.insert("label".to_string(), Value::String("vec1".to_string()));
    let mut p2 = Payload::new();
    p2.insert("label".to_string(), Value::String("vec2".to_string()));

    // Insert (dimension must match the Pinecone index dimension)
    let ids = store
        .insert(&ns, &[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]], &[p1, p2])
        .await
        .unwrap();
    assert_eq!(ids.len(), 2);

    // Wait for indexing
    tokio::time::sleep(std::time::Duration::from_secs(3)).await;

    // Search
    let results = store
        .search(&ns, &[1.0, 0.0, 0.0], 2, None)
        .await
        .unwrap();
    assert!(!results.is_empty());

    // Cleanup
    store.delete(&ns, &ids).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_pinecone_get_and_update() {
    let config = match make_config() {
        Some(c) => c,
        None => {
            eprintln!("Skipping: PINECONE_API_KEY / PINECONE_DATA_URL not set");
            return;
        }
    };
    let store = PineconeVectorStore::new(&config).unwrap();
    let ns = test_namespace();

    let mut payload = Payload::new();
    payload.insert("key".to_string(), Value::String("v1".to_string()));
    let ids = store
        .insert(&ns, &[vec![1.0, 0.0, 0.0]], &[payload])
        .await
        .unwrap();

    // Wait for indexing
    tokio::time::sleep(std::time::Duration::from_secs(3)).await;

    // Get
    let record = store.get(&ns, &ids[0]).await.unwrap();
    assert!(record.is_some());

    // Update
    let mut new_payload = Payload::new();
    new_payload.insert("key".to_string(), Value::String("v2".to_string()));
    store
        .update(&ns, &ids[0], None, Some(&new_payload))
        .await
        .unwrap();

    // Cleanup
    store.delete(&ns, &ids).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_pinecone_search_with_filter() {
    let config = match make_config() {
        Some(c) => c,
        None => {
            eprintln!("Skipping: PINECONE_API_KEY / PINECONE_DATA_URL not set");
            return;
        }
    };
    let store = PineconeVectorStore::new(&config).unwrap();
    let ns = test_namespace();

    let mut p1 = Payload::new();
    p1.insert("category".to_string(), Value::String("alpha".to_string()));
    let mut p2 = Payload::new();
    p2.insert("category".to_string(), Value::String("beta".to_string()));

    let ids = store
        .insert(
            &ns,
            &[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
            &[p1, p2],
        )
        .await
        .unwrap();

    // Wait for indexing
    tokio::time::sleep(std::time::Duration::from_secs(3)).await;

    let filter = FilterExpression::Comparison {
        field: "category".to_string(),
        op: CompareOp::Eq,
        value: Value::String("alpha".to_string()),
    };

    let results = store
        .search(&ns, &[1.0, 0.0, 0.0], 10, Some(&filter))
        .await
        .unwrap();
    assert_eq!(results.len(), 1);

    // Cleanup
    store.delete(&ns, &ids).await.unwrap();
}

#[tokio::test]
#[ignore]
async fn test_pinecone_list_indexes() {
    let config = match make_config() {
        Some(c) => c,
        None => {
            eprintln!("Skipping: PINECONE_API_KEY / PINECONE_DATA_URL not set");
            return;
        }
    };
    let store = PineconeVectorStore::new(&config).unwrap();

    let indexes = store.list_cols().await.unwrap();
    // Should return at least an empty list without error
    // Verify list returns without error (may be empty)
    let _ = indexes.len();
}

#[tokio::test]
#[ignore]
async fn test_pinecone_col_info() {
    let config = match make_config() {
        Some(c) => c,
        None => {
            eprintln!("Skipping: PINECONE_API_KEY / PINECONE_DATA_URL not set");
            return;
        }
    };
    let store = PineconeVectorStore::new(&config).unwrap();

    // This requires knowing the index name; use the first available
    let indexes = store.list_cols().await.unwrap();
    if let Some(idx) = indexes.first() {
        let info = store.col_info(idx).await.unwrap();
        assert_eq!(info.name, *idx);
        assert!(info.dimension > 0);
    }
}
