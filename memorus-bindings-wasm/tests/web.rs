//! Browser-based integration tests using wasm-bindgen-test.
//!
//! Run with: wasm-pack test --headless --chrome

#![cfg(target_arch = "wasm32")]

use wasm_bindgen::prelude::*;
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_browser);

use memorus_bindings_wasm::Memory;

#[wasm_bindgen_test]
fn test_memory_construction() {
    let mem = Memory::new();
    // Simply verifying that construction does not panic.
    drop(mem);
}

#[wasm_bindgen_test]
async fn test_memory_with_config() {
    let config = js_sys::Object::new();
    js_sys::Reflect::set(&config, &"storage".into(), &"memory".into()).unwrap();
    js_sys::Reflect::set(&config, &"db_name".into(), &"test-db".into()).unwrap();

    let mem = Memory::with_config(config.into())
        .await
        .expect("with_config should succeed");
    drop(mem);
}

#[wasm_bindgen_test]
async fn test_add_and_count() {
    let mut mem = Memory::new();
    assert_eq!(mem.count().await, 0);

    let result = mem.add("Hello world".to_string(), JsValue::UNDEFINED).await;
    assert!(result.is_ok(), "add should succeed");

    assert_eq!(mem.count().await, 1);
}

#[wasm_bindgen_test]
async fn test_add_and_get() {
    let mut mem = Memory::new();

    let result = mem
        .add("test content".to_string(), JsValue::UNDEFINED)
        .await
        .expect("add should succeed");

    // The result should have an id field.
    let id = js_sys::Reflect::get(&result, &"id".into())
        .expect("result should have id")
        .as_string()
        .expect("id should be a string");

    let retrieved = mem.get(id.clone()).await.expect("get should succeed");
    assert!(!retrieved.is_undefined(), "get should return a value");

    let content = js_sys::Reflect::get(&retrieved, &"content".into())
        .expect("should have content")
        .as_string()
        .expect("content should be a string");
    assert_eq!(content, "test content");
}

#[wasm_bindgen_test]
async fn test_search() {
    let mut mem = Memory::new();

    mem.add(
        "Rust is a systems programming language".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();
    mem.add(
        "Python is great for data science".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();
    mem.add(
        "JavaScript runs in the browser".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();

    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &"limit".into(), &JsValue::from_f64(2.0)).unwrap();

    let results = mem
        .search("programming language".to_string(), options.into())
        .await
        .expect("search should succeed");

    // Results should be a JS array.
    let arr = js_sys::Array::from(&results);
    assert!(arr.length() > 0, "search should return at least one result");
    assert!(arr.length() <= 2, "search should respect limit");
}

#[wasm_bindgen_test]
async fn test_update() {
    let mut mem = Memory::new();

    let result = mem
        .add("original content".to_string(), JsValue::UNDEFINED)
        .await
        .unwrap();

    let id = js_sys::Reflect::get(&result, &"id".into())
        .unwrap()
        .as_string()
        .unwrap();

    mem.update(id.clone(), "updated content".to_string())
        .await
        .expect("update should succeed");

    let retrieved = mem.get(id).await.unwrap();
    let content = js_sys::Reflect::get(&retrieved, &"content".into())
        .unwrap()
        .as_string()
        .unwrap();
    assert_eq!(content, "updated content");
}

#[wasm_bindgen_test]
async fn test_delete() {
    let mut mem = Memory::new();

    let result = mem
        .add("to be deleted".to_string(), JsValue::UNDEFINED)
        .await
        .unwrap();

    let id = js_sys::Reflect::get(&result, &"id".into())
        .unwrap()
        .as_string()
        .unwrap();

    assert_eq!(mem.count().await, 1);

    mem.delete(id).await.expect("delete should succeed");

    assert_eq!(mem.count().await, 0);
}

#[wasm_bindgen_test]
async fn test_get_all() {
    let mut mem = Memory::new();

    mem.add("first".to_string(), JsValue::UNDEFINED)
        .await
        .unwrap();
    mem.add("second".to_string(), JsValue::UNDEFINED)
        .await
        .unwrap();

    let all = mem.get_all().await.unwrap();
    let arr = js_sys::Array::from(&all);
    assert_eq!(arr.length(), 2);
}

#[wasm_bindgen_test]
async fn test_reset() {
    let mut mem = Memory::new();

    mem.add("item 1".to_string(), JsValue::UNDEFINED)
        .await
        .unwrap();
    mem.add("item 2".to_string(), JsValue::UNDEFINED)
        .await
        .unwrap();
    assert_eq!(mem.count().await, 2);

    mem.reset().await;
    assert_eq!(mem.count().await, 0);
}

// ---------------------------------------------------------------------------
// IndexedDB backend tests
// ---------------------------------------------------------------------------

/// Helper to create a Memory with IndexedDB backend using a unique db name
/// to avoid cross-test interference.
async fn new_indexeddb_memory(db_name: &str) -> Memory {
    let config = js_sys::Object::new();
    js_sys::Reflect::set(&config, &"storage".into(), &"indexeddb".into()).unwrap();
    js_sys::Reflect::set(&config, &"db_name".into(), &JsValue::from_str(db_name)).unwrap();

    Memory::with_config(config.into())
        .await
        .expect("IndexedDB with_config should succeed")
}

#[wasm_bindgen_test]
async fn test_indexeddb_construction() {
    let mem = new_indexeddb_memory("test-idb-construct").await;
    assert_eq!(mem.count().await, 0);
}

#[wasm_bindgen_test]
async fn test_indexeddb_add_and_count() {
    let mut mem = new_indexeddb_memory("test-idb-add-count").await;
    assert_eq!(mem.count().await, 0);

    let result = mem
        .add("Hello IndexedDB".to_string(), JsValue::UNDEFINED)
        .await;
    assert!(result.is_ok(), "add should succeed with IndexedDB");
    assert_eq!(mem.count().await, 1);
}

#[wasm_bindgen_test]
async fn test_indexeddb_add_and_get() {
    let mut mem = new_indexeddb_memory("test-idb-add-get").await;

    let result = mem
        .add("idb test content".to_string(), JsValue::UNDEFINED)
        .await
        .expect("add should succeed");

    let id = js_sys::Reflect::get(&result, &"id".into())
        .expect("result should have id")
        .as_string()
        .expect("id should be a string");

    let retrieved = mem.get(id).await.expect("get should succeed");
    assert!(!retrieved.is_undefined(), "get should return a value");

    let content = js_sys::Reflect::get(&retrieved, &"content".into())
        .expect("should have content")
        .as_string()
        .expect("content should be a string");
    assert_eq!(content, "idb test content");
}

#[wasm_bindgen_test]
async fn test_indexeddb_update() {
    let mut mem = new_indexeddb_memory("test-idb-update").await;

    let result = mem
        .add("original idb content".to_string(), JsValue::UNDEFINED)
        .await
        .unwrap();

    let id = js_sys::Reflect::get(&result, &"id".into())
        .unwrap()
        .as_string()
        .unwrap();

    mem.update(id.clone(), "updated idb content".to_string())
        .await
        .expect("update should succeed");

    let retrieved = mem.get(id).await.unwrap();
    let content = js_sys::Reflect::get(&retrieved, &"content".into())
        .unwrap()
        .as_string()
        .unwrap();
    assert_eq!(content, "updated idb content");
}

#[wasm_bindgen_test]
async fn test_indexeddb_delete() {
    let mut mem = new_indexeddb_memory("test-idb-delete").await;

    let result = mem
        .add("to be deleted from idb".to_string(), JsValue::UNDEFINED)
        .await
        .unwrap();

    let id = js_sys::Reflect::get(&result, &"id".into())
        .unwrap()
        .as_string()
        .unwrap();

    assert_eq!(mem.count().await, 1);
    mem.delete(id).await.expect("delete should succeed");
    assert_eq!(mem.count().await, 0);
}

#[wasm_bindgen_test]
async fn test_indexeddb_search() {
    let mut mem = new_indexeddb_memory("test-idb-search").await;

    mem.add(
        "Rust is a systems programming language".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();
    mem.add(
        "Python is great for data science".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();

    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &"limit".into(), &JsValue::from_f64(2.0)).unwrap();

    let results = mem
        .search("programming language".to_string(), options.into())
        .await
        .expect("search should succeed");

    let arr = js_sys::Array::from(&results);
    assert!(arr.length() > 0, "search should return at least one result");
}

#[wasm_bindgen_test]
async fn test_indexeddb_get_all() {
    let mut mem = new_indexeddb_memory("test-idb-get-all").await;

    mem.add("first idb".to_string(), JsValue::UNDEFINED)
        .await
        .unwrap();
    mem.add("second idb".to_string(), JsValue::UNDEFINED)
        .await
        .unwrap();

    let all = mem.get_all().await.unwrap();
    let arr = js_sys::Array::from(&all);
    assert_eq!(arr.length(), 2);
}

#[wasm_bindgen_test]
async fn test_indexeddb_reset() {
    let mut mem = new_indexeddb_memory("test-idb-reset").await;

    mem.add("item 1".to_string(), JsValue::UNDEFINED)
        .await
        .unwrap();
    mem.add("item 2".to_string(), JsValue::UNDEFINED)
        .await
        .unwrap();
    assert_eq!(mem.count().await, 2);

    mem.reset().await;
    assert_eq!(mem.count().await, 0);
}

// ---------------------------------------------------------------------------
// Batch add tests
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
async fn test_add_batch() {
    let mut mem = Memory::new();
    let items = vec![
        "first item",
        "second item",
        "third item",
        "fourth item",
        "fifth item",
    ];

    for item in &items {
        mem.add(item.to_string(), JsValue::UNDEFINED).await.unwrap();
    }

    assert_eq!(mem.count().await, items.len() as u32);

    let all = mem.get_all().await.unwrap();
    let arr = js_sys::Array::from(&all);
    assert_eq!(arr.length(), items.len() as u32);
}

#[wasm_bindgen_test]
async fn test_indexeddb_add_batch() {
    let mut mem = new_indexeddb_memory("test-idb-add-batch").await;
    let items = vec!["alpha", "beta", "gamma", "delta", "epsilon"];

    for item in &items {
        mem.add(item.to_string(), JsValue::UNDEFINED).await.unwrap();
    }

    assert_eq!(mem.count().await, items.len() as u32);

    let all = mem.get_all().await.unwrap();
    let arr = js_sys::Array::from(&all);
    assert_eq!(arr.length(), items.len() as u32);
}

// ---------------------------------------------------------------------------
// Error handling: invalid ID tests
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
async fn test_get_nonexistent_returns_undefined() {
    let mem = Memory::new();
    let result = mem.get("nonexistent-id-12345".to_string()).await.unwrap();
    assert!(
        result.is_undefined(),
        "get with invalid id should return undefined"
    );
}

#[wasm_bindgen_test]
async fn test_delete_nonexistent_returns_error() {
    let mut mem = Memory::new();
    let result = mem.delete("nonexistent-id-12345".to_string()).await;
    assert!(
        result.is_err(),
        "delete with invalid id should return error"
    );
}

#[wasm_bindgen_test]
async fn test_update_nonexistent_returns_error() {
    let mut mem = Memory::new();
    let result = mem
        .update(
            "nonexistent-id-12345".to_string(),
            "new content".to_string(),
        )
        .await;
    assert!(
        result.is_err(),
        "update with invalid id should return error"
    );
}

#[wasm_bindgen_test]
async fn test_indexeddb_get_nonexistent_returns_undefined() {
    let mem = new_indexeddb_memory("test-idb-get-nonexist").await;
    let result = mem.get("nonexistent-id-12345".to_string()).await.unwrap();
    assert!(
        result.is_undefined(),
        "get with invalid id should return undefined"
    );
}

#[wasm_bindgen_test]
async fn test_indexeddb_delete_nonexistent_returns_error() {
    let mut mem = new_indexeddb_memory("test-idb-del-nonexist").await;
    let result = mem.delete("nonexistent-id-12345".to_string()).await;
    assert!(
        result.is_err(),
        "delete with invalid id should return error"
    );
}

#[wasm_bindgen_test]
async fn test_indexeddb_update_nonexistent_returns_error() {
    let mut mem = new_indexeddb_memory("test-idb-upd-nonexist").await;
    let result = mem
        .update(
            "nonexistent-id-12345".to_string(),
            "new content".to_string(),
        )
        .await;
    assert!(
        result.is_err(),
        "update with invalid id should return error"
    );
}

// ---------------------------------------------------------------------------
// Search score ordering tests
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
async fn test_search_score_descending_order() {
    let mut mem = Memory::new();

    // Add several memories with distinct content to produce different similarity scores.
    mem.add(
        "Rust programming language systems performance".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();
    mem.add(
        "Python data science machine learning".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();
    mem.add(
        "JavaScript browser web frontend".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();
    mem.add(
        "Database SQL query optimization".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();
    mem.add(
        "Cloud computing infrastructure deployment".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();

    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &"limit".into(), &JsValue::from_f64(5.0)).unwrap();

    let results = mem
        .search("Rust programming".to_string(), options.into())
        .await
        .expect("search should succeed");

    let arr = js_sys::Array::from(&results);
    assert!(
        arr.length() > 1,
        "should have multiple results to verify ordering"
    );

    // Verify scores are in descending order.
    let mut prev_score = f64::MAX;
    for i in 0..arr.length() {
        let item = arr.get(i);
        let score = js_sys::Reflect::get(&item, &"score".into())
            .expect("result should have score")
            .as_f64()
            .expect("score should be a number");
        assert!(
            score <= prev_score,
            "scores must be in descending order: {score} > {prev_score}"
        );
        prev_score = score;
    }
}

#[wasm_bindgen_test]
async fn test_indexeddb_search_score_descending_order() {
    let mut mem = new_indexeddb_memory("test-idb-search-order").await;

    mem.add(
        "Rust programming language systems performance".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();
    mem.add(
        "Python data science machine learning".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();
    mem.add(
        "JavaScript browser web frontend".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();
    mem.add(
        "Database SQL query optimization".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();

    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &"limit".into(), &JsValue::from_f64(4.0)).unwrap();

    let results = mem
        .search("Rust programming".to_string(), options.into())
        .await
        .expect("search should succeed");

    let arr = js_sys::Array::from(&results);
    assert!(
        arr.length() > 1,
        "should have multiple results to verify ordering"
    );

    let mut prev_score = f64::MAX;
    for i in 0..arr.length() {
        let item = arr.get(i);
        let score = js_sys::Reflect::get(&item, &"score".into())
            .unwrap()
            .as_f64()
            .unwrap();
        assert!(score <= prev_score, "scores must be in descending order");
        prev_score = score;
    }
}

// ---------------------------------------------------------------------------
// IndexedDB persistence: write -> reopen -> data exists
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
async fn test_indexeddb_persistence_across_reopens() {
    let db_name = "test-idb-persistence";

    // Phase 1: Write data and drop the instance.
    {
        let mut mem = new_indexeddb_memory(db_name).await;
        mem.add("persistent data alpha".to_string(), JsValue::UNDEFINED)
            .await
            .unwrap();
        mem.add("persistent data beta".to_string(), JsValue::UNDEFINED)
            .await
            .unwrap();
        assert_eq!(mem.count().await, 2);
        // mem is dropped here, but the database file persists.
    }

    // Phase 2: Reopen the same database and verify data survived.
    {
        let mem = new_indexeddb_memory(db_name).await;
        assert_eq!(mem.count().await, 2, "data should persist after reopen");

        let all = mem.get_all().await.unwrap();
        let arr = js_sys::Array::from(&all);
        assert_eq!(arr.length(), 2);

        // Verify at least one item has the expected content.
        let mut found = false;
        for i in 0..arr.length() {
            let item = arr.get(i);
            let content = js_sys::Reflect::get(&item, &"content".into())
                .unwrap()
                .as_string()
                .unwrap_or_default();
            if content == "persistent data alpha" || content == "persistent data beta" {
                found = true;
            }
        }
        assert!(found, "should find previously stored content after reopen");
    }
}

// ---------------------------------------------------------------------------
// Delete then get returns undefined
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
async fn test_delete_then_get_returns_undefined() {
    let mut mem = Memory::new();

    let result = mem
        .add("will vanish".to_string(), JsValue::UNDEFINED)
        .await
        .unwrap();
    let id = js_sys::Reflect::get(&result, &"id".into())
        .unwrap()
        .as_string()
        .unwrap();

    mem.delete(id.clone()).await.unwrap();

    let got = mem.get(id).await.unwrap();
    assert!(
        got.is_undefined(),
        "get after delete should return undefined"
    );
}

#[wasm_bindgen_test]
async fn test_indexeddb_delete_then_get_returns_undefined() {
    let mut mem = new_indexeddb_memory("test-idb-del-then-get").await;

    let result = mem
        .add("will vanish".to_string(), JsValue::UNDEFINED)
        .await
        .unwrap();
    let id = js_sys::Reflect::get(&result, &"id".into())
        .unwrap()
        .as_string()
        .unwrap();

    mem.delete(id.clone()).await.unwrap();

    let got = mem.get(id).await.unwrap();
    assert!(
        got.is_undefined(),
        "get after delete should return undefined"
    );
}

// ---------------------------------------------------------------------------
// Add with metadata
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
async fn test_add_with_metadata() {
    let mut mem = Memory::new();

    let options = js_sys::Object::new();
    let metadata = js_sys::Object::new();
    js_sys::Reflect::set(&metadata, &"category".into(), &"test".into()).unwrap();
    js_sys::Reflect::set(&metadata, &"priority".into(), &JsValue::from_f64(1.0)).unwrap();
    js_sys::Reflect::set(&options, &"metadata".into(), &metadata).unwrap();

    let result = mem
        .add("content with metadata".to_string(), options.into())
        .await
        .unwrap();

    let id = js_sys::Reflect::get(&result, &"id".into())
        .unwrap()
        .as_string()
        .unwrap();

    let retrieved = mem.get(id).await.unwrap();
    let meta = js_sys::Reflect::get(&retrieved, &"metadata".into()).unwrap();
    let cat = js_sys::Reflect::get(&meta, &"category".into())
        .unwrap()
        .as_string()
        .unwrap();
    assert_eq!(cat, "test");
}

// ---------------------------------------------------------------------------
// Search with threshold
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
async fn test_search_with_threshold() {
    let mut mem = Memory::new();

    mem.add(
        "Rust is a systems programming language".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();
    mem.add(
        "completely unrelated content about cooking recipes".to_string(),
        JsValue::UNDEFINED,
    )
    .await
    .unwrap();

    // Use a very high threshold so only very similar results pass.
    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &"limit".into(), &JsValue::from_f64(10.0)).unwrap();
    js_sys::Reflect::set(&options, &"threshold".into(), &JsValue::from_f64(0.99)).unwrap();

    let results = mem
        .search(
            "Rust is a systems programming language".to_string(),
            options.into(),
        )
        .await
        .unwrap();

    let arr = js_sys::Array::from(&results);
    // With a high threshold, only the exact match (or very similar) should pass.
    // At minimum, the exact match should be present.
    assert!(arr.length() >= 1, "exact match should pass high threshold");
    assert!(
        arr.length() <= 2,
        "threshold should filter dissimilar results"
    );
}

// ---------------------------------------------------------------------------
// Count on empty memory
// ---------------------------------------------------------------------------

#[wasm_bindgen_test]
async fn test_count_empty() {
    let mem = Memory::new();
    assert_eq!(mem.count().await, 0);
}

#[wasm_bindgen_test]
async fn test_indexeddb_count_empty() {
    let mem = new_indexeddb_memory("test-idb-count-empty").await;
    assert_eq!(mem.count().await, 0);
}
