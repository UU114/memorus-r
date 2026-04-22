//! IndexedDB storage backend for WASM.
//!
//! Provides persistent bullet storage using the browser's IndexedDB API.
//! All IndexedDB operations are bridged to Rust async via Promise wrappers.
//! Search is brute-force cosine similarity over all stored embeddings.

use std::collections::HashMap;

use js_sys::{Array, Promise, Reflect};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    Event, IdbDatabase, IdbFactory, IdbIndexParameters, IdbObjectStore,
    IdbObjectStoreParameters, IdbOpenDbRequest, IdbRequest, IdbTransactionMode,
};

use crate::conversions::WasmBullet;
use crate::memory_store::SearchHit;

/// Default IndexedDB database name.
const DEFAULT_DB_NAME: &str = "memorus-r";
/// Database schema version.
const DB_VERSION: u32 = 1;
/// Object store name for bullets.
const STORE_NAME: &str = "bullets";

// ---------------------------------------------------------------------------
// Internal record stored in IndexedDB
// ---------------------------------------------------------------------------

/// The full record shape stored in the "bullets" object store.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredBullet {
    pub id: String,
    pub content: String,
    pub hash: String,
    pub metadata: HashMap<String, serde_json::Value>,
    pub created_at: String,
    pub updated_at: String,
    pub embedding: Vec<f32>,
}

impl StoredBullet {
    /// Convert to a WasmBullet (without embedding) for external consumption.
    fn to_wasm_bullet(&self) -> WasmBullet {
        WasmBullet {
            id: self.id.clone(),
            content: self.content.clone(),
            hash: self.hash.clone(),
            memory_category: "general".to_string(),
            metadata: self.metadata.clone(),
            created_at: self.created_at.clone(),
            updated_at: self.updated_at.clone(),
            last_verified_at: None,
            embedding: None,
        }
    }
}

// ---------------------------------------------------------------------------
// IndexedDbStore
// ---------------------------------------------------------------------------

/// Persistent storage backend using browser IndexedDB.
pub struct IndexedDbStore {
    db: IdbDatabase,
}

impl IndexedDbStore {
    /// Open (or create) an IndexedDB database with the given name.
    ///
    /// If `db_name` is `None`, uses the default name "memorus-r".
    /// Creates the "bullets" object store and indexes on first open.
    pub async fn open(db_name: Option<&str>) -> Result<Self, JsError> {
        let name = db_name.unwrap_or(DEFAULT_DB_NAME);
        let factory = get_idb_factory()?;

        let open_request: IdbOpenDbRequest = factory
            .open_with_u32(name, DB_VERSION)
            .map_err(|e| JsError::new(&format!("IdbFactory::open failed: {e:?}")))?;

        // Set up onupgradeneeded to create the object store and indexes.
        let on_upgrade = Closure::once(move |event: Event| {
            let target: IdbOpenDbRequest = event
                .target()
                .unwrap()
                .dyn_into()
                .unwrap();
            let db: IdbDatabase = target.result().unwrap().dyn_into().unwrap();

            // Only create the store if it doesn't already exist.
            if !db.object_store_names().contains(STORE_NAME) {
                let params = IdbObjectStoreParameters::new();
                params.set_key_path(&JsValue::from_str("id"));

                let store: IdbObjectStore = db
                    .create_object_store_with_optional_parameters(STORE_NAME, &params)
                    .expect("failed to create object store");

                // Create unique index on hash for deduplication.
                let idx_params = IdbIndexParameters::new();
                idx_params.set_unique(true);
                store
                    .create_index_with_str_and_optional_parameters(
                        "idx_hash",
                        "hash",
                        &idx_params,
                    )
                    .expect("failed to create idx_hash");

                // Create non-unique index on created_at for ordering.
                let idx_params2 = IdbIndexParameters::new();
                idx_params2.set_unique(false);
                store
                    .create_index_with_str_and_optional_parameters(
                        "idx_created",
                        "created_at",
                        &idx_params2,
                    )
                    .expect("failed to create idx_created");
            }
        });
        open_request.set_onupgradeneeded(Some(on_upgrade.as_ref().unchecked_ref()));
        on_upgrade.forget();

        // Wait for the open request to complete.
        let db_jsvalue = JsFuture::from(idb_request_to_promise(open_request.unchecked_ref()))
            .await
            .map_err(|e| JsError::new(&format!("IndexedDB open failed: {e:?}")))?;

        let db: IdbDatabase = db_jsvalue
            .dyn_into()
            .map_err(|_| JsError::new("open result is not an IdbDatabase"))?;

        Ok(Self { db })
    }

    /// Insert a bullet with its embedding into IndexedDB.
    pub async fn insert(
        &self,
        bullet: WasmBullet,
        embedding: Vec<f32>,
    ) -> Result<(), JsError> {
        let record = StoredBullet {
            id: bullet.id,
            content: bullet.content,
            hash: bullet.hash,
            metadata: bullet.metadata,
            created_at: bullet.created_at,
            updated_at: bullet.updated_at,
            embedding,
        };

        let store = self.rw_store()?;
        let js_val = serde_wasm_bindgen::to_value(&record)
            .map_err(|e| JsError::new(&format!("serialize record: {e}")))?;

        let request = store
            .put(&js_val)
            .map_err(|e| JsError::new(&format!("IdbObjectStore::put: {e:?}")))?;

        JsFuture::from(idb_request_to_promise(&request))
            .await
            .map_err(|e| JsError::new(&format!("insert failed: {e:?}")))?;

        Ok(())
    }

    /// Retrieve a bullet by id. Returns None if not found.
    pub async fn get(&self, id: &str) -> Result<Option<WasmBullet>, JsError> {
        let store = self.ro_store()?;
        let request = store
            .get(&JsValue::from_str(id))
            .map_err(|e| JsError::new(&format!("IdbObjectStore::get: {e:?}")))?;

        let result = JsFuture::from(idb_request_to_promise(&request))
            .await
            .map_err(|e| JsError::new(&format!("get failed: {e:?}")))?;

        if result.is_undefined() || result.is_null() {
            return Ok(None);
        }

        let stored: StoredBullet = serde_wasm_bindgen::from_value(result)
            .map_err(|e| JsError::new(&format!("deserialize bullet: {e}")))?;

        Ok(Some(stored.to_wasm_bullet()))
    }

    /// Retrieve all bullets from IndexedDB.
    pub async fn get_all(&self) -> Result<Vec<WasmBullet>, JsError> {
        let store = self.ro_store()?;
        let request = store
            .get_all()
            .map_err(|e| JsError::new(&format!("IdbObjectStore::get_all: {e:?}")))?;

        let result = JsFuture::from(idb_request_to_promise(&request))
            .await
            .map_err(|e| JsError::new(&format!("get_all failed: {e:?}")))?;

        let array: Array = result
            .dyn_into()
            .map_err(|_| JsError::new("get_all result is not an Array"))?;

        let mut bullets = Vec::with_capacity(array.length() as usize);
        for i in 0..array.length() {
            let item = array.get(i);
            let stored: StoredBullet = serde_wasm_bindgen::from_value(item)
                .map_err(|e| JsError::new(&format!("deserialize bullet[{i}]: {e}")))?;
            bullets.push(stored.to_wasm_bullet());
        }

        Ok(bullets)
    }

    /// Delete a bullet by id. Returns true if a record was deleted.
    pub async fn delete(&self, id: &str) -> Result<bool, JsError> {
        // Check if it exists first.
        let exists = self.get(id).await?.is_some();
        if !exists {
            return Ok(false);
        }

        let store = self.rw_store()?;
        let request = store
            .delete(&JsValue::from_str(id))
            .map_err(|e| JsError::new(&format!("IdbObjectStore::delete: {e:?}")))?;

        JsFuture::from(idb_request_to_promise(&request))
            .await
            .map_err(|e| JsError::new(&format!("delete failed: {e:?}")))?;

        Ok(true)
    }

    /// Update an existing bullet's content, hash, and embedding.
    /// Optionally replaces metadata if provided.
    /// Returns true if the bullet existed and was updated.
    pub async fn update(
        &self,
        id: &str,
        content: String,
        hash: String,
        metadata: Option<HashMap<String, serde_json::Value>>,
        embedding: Vec<f32>,
    ) -> Result<bool, JsError> {
        // Load the existing record to preserve fields we're not updating.
        let store = self.ro_store()?;
        let request = store
            .get(&JsValue::from_str(id))
            .map_err(|e| JsError::new(&format!("IdbObjectStore::get: {e:?}")))?;

        let result = JsFuture::from(idb_request_to_promise(&request))
            .await
            .map_err(|e| JsError::new(&format!("update-get failed: {e:?}")))?;

        if result.is_undefined() || result.is_null() {
            return Ok(false);
        }

        let mut stored: StoredBullet = serde_wasm_bindgen::from_value(result)
            .map_err(|e| JsError::new(&format!("deserialize for update: {e}")))?;

        stored.content = content;
        stored.hash = hash;
        stored.updated_at = now_iso();
        stored.embedding = embedding;
        if let Some(meta) = metadata {
            stored.metadata = meta;
        }

        let rw_store = self.rw_store()?;
        let js_val = serde_wasm_bindgen::to_value(&stored)
            .map_err(|e| JsError::new(&format!("serialize updated record: {e}")))?;

        let put_request = rw_store
            .put(&js_val)
            .map_err(|e| JsError::new(&format!("IdbObjectStore::put: {e:?}")))?;

        JsFuture::from(idb_request_to_promise(&put_request))
            .await
            .map_err(|e| JsError::new(&format!("update-put failed: {e:?}")))?;

        Ok(true)
    }

    /// Return the number of stored bullets.
    pub async fn count(&self) -> Result<u32, JsError> {
        let store = self.ro_store()?;
        let request = store
            .count()
            .map_err(|e| JsError::new(&format!("IdbObjectStore::count: {e:?}")))?;

        let result = JsFuture::from(idb_request_to_promise(&request))
            .await
            .map_err(|e| JsError::new(&format!("count failed: {e:?}")))?;

        Ok(result.as_f64().unwrap_or(0.0) as u32)
    }

    /// Remove all bullets from the store.
    pub async fn clear(&self) -> Result<(), JsError> {
        let store = self.rw_store()?;
        let request = store
            .clear()
            .map_err(|e| JsError::new(&format!("IdbObjectStore::clear: {e:?}")))?;

        JsFuture::from(idb_request_to_promise(&request))
            .await
            .map_err(|e| JsError::new(&format!("clear failed: {e:?}")))?;

        Ok(())
    }

    /// Brute-force cosine similarity search over all stored embeddings.
    ///
    /// Loads all records, computes cosine similarity in Rust, and returns
    /// the top-K results that meet the threshold.
    pub async fn search(
        &self,
        query_embedding: &[f32],
        limit: usize,
        threshold: f32,
    ) -> Result<Vec<SearchHit>, JsError> {
        let store = self.ro_store()?;
        let request = store
            .get_all()
            .map_err(|e| JsError::new(&format!("IdbObjectStore::get_all: {e:?}")))?;

        let result = JsFuture::from(idb_request_to_promise(&request))
            .await
            .map_err(|e| JsError::new(&format!("search-get_all failed: {e:?}")))?;

        let array: Array = result
            .dyn_into()
            .map_err(|_| JsError::new("get_all result is not an Array"))?;

        let mut hits: Vec<SearchHit> = Vec::new();

        for i in 0..array.length() {
            let item = array.get(i);
            let stored: StoredBullet = serde_wasm_bindgen::from_value(item)
                .map_err(|e| JsError::new(&format!("deserialize for search[{i}]: {e}")))?;

            let score = cosine_similarity(query_embedding, &stored.embedding);
            if score >= threshold {
                hits.push(SearchHit {
                    id: stored.id,
                    score,
                });
            }
        }

        // Sort descending by score.
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(limit);

        Ok(hits)
    }

    // -----------------------------------------------------------------------
    // Internal helpers for opening transactions
    // -----------------------------------------------------------------------

    /// Open a read-only transaction and return the object store.
    fn ro_store(&self) -> Result<IdbObjectStore, JsError> {
        let tx = self
            .db
            .transaction_with_str_and_mode(STORE_NAME, IdbTransactionMode::Readonly)
            .map_err(|e| JsError::new(&format!("open readonly txn: {e:?}")))?;
        tx.object_store(STORE_NAME)
            .map_err(|e| JsError::new(&format!("open store (ro): {e:?}")))
    }

    /// Open a readwrite transaction and return the object store.
    fn rw_store(&self) -> Result<IdbObjectStore, JsError> {
        let tx = self
            .db
            .transaction_with_str_and_mode(STORE_NAME, IdbTransactionMode::Readwrite)
            .map_err(|e| JsError::new(&format!("open readwrite txn: {e:?}")))?;
        tx.object_store(STORE_NAME)
            .map_err(|e| JsError::new(&format!("open store (rw): {e:?}")))
    }
}

// ---------------------------------------------------------------------------
// Promise wrapper for IDBRequest
// ---------------------------------------------------------------------------

/// Wrap an IDBRequest (event-based) into a JS Promise that Rust can await.
///
/// IDBRequest does not implement the Promise interface directly, so we
/// create a Promise that resolves/rejects based on onsuccess/onerror events.
fn idb_request_to_promise(request: &IdbRequest) -> Promise {
    let request_ref = request.clone();

    Promise::new(&mut |resolve, reject| {
        // Clone inside the FnMut to move into the inner Closure::once.
        let req_success = request_ref.clone();
        let req_error = request_ref.clone();

        let onsuccess = Closure::once(move |_event: Event| {
            let result = req_success.result().unwrap_or(JsValue::UNDEFINED);
            resolve
                .call1(&JsValue::NULL, &result)
                .unwrap_or(JsValue::UNDEFINED);
        });
        let onerror = Closure::once(move |_event: Event| {
            let error = req_error
                .error()
                .ok()
                .flatten()
                .map(JsValue::from)
                .unwrap_or(JsValue::from_str("unknown IndexedDB error"));
            reject
                .call1(&JsValue::NULL, &error)
                .unwrap_or(JsValue::UNDEFINED);
        });

        request_ref.set_onsuccess(Some(onsuccess.as_ref().unchecked_ref()));
        request_ref.set_onerror(Some(onerror.as_ref().unchecked_ref()));

        // Leak closures so they remain alive until the callback fires.
        onsuccess.forget();
        onerror.forget();
    })
}

// ---------------------------------------------------------------------------
// Utility functions
// ---------------------------------------------------------------------------

/// Get the global IdbFactory (window.indexedDB).
fn get_idb_factory() -> Result<IdbFactory, JsError> {
    let global = js_sys::global();

    // Try window.indexedDB first (browser context).
    let idb = Reflect::get(&global, &JsValue::from_str("indexedDB"))
        .map_err(|e| JsError::new(&format!("cannot access indexedDB: {e:?}")))?;

    if idb.is_undefined() || idb.is_null() {
        return Err(JsError::new(
            "indexedDB is not available in this environment",
        ));
    }

    idb.dyn_into::<IdbFactory>()
        .map_err(|_| JsError::new("indexedDB is not an IdbFactory"))
}

/// Compute cosine similarity between two vectors.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

/// Return the current time as an ISO-8601 string using js_sys::Date.
fn now_iso() -> String {
    let date = js_sys::Date::new_0();
    date.to_iso_string().as_string().unwrap_or_default()
}
