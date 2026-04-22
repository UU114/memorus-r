//! memorus-bindings-wasm: WASM bindings for the Memorus AI memory engine.
//!
//! Provides a self-contained, browser-compatible Memory class that stores
//! bullets in memory (or IndexedDB) and supports semantic search via cosine
//! similarity.
//! Does NOT depend on memorus-core (which requires tokio/sqlite/onnx).

pub mod conversions;
pub mod fetch_embedder;
pub mod indexeddb;
pub mod memory_store;

use wasm_bindgen::prelude::*;

use crate::conversions::{
    WasmBullet, WasmConfig, WasmSearchResult, from_js, parse_limit, parse_metadata,
    parse_threshold, simple_hash, to_js,
};
use crate::fetch_embedder::FetchEmbedder;
use crate::indexeddb::IndexedDbStore;
use crate::memory_store::{InMemoryStore, SearchHit};

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------

/// Called automatically when the WASM module is instantiated.
/// Sets up console_error_panic_hook for better panic messages in devtools.
#[wasm_bindgen(start)]
pub fn init() {
    console_error_panic_hook::set_once();
}

// ---------------------------------------------------------------------------
// StorageBackend — dispatches operations to the chosen backend
// ---------------------------------------------------------------------------

/// Backend storage abstraction supporting in-memory and IndexedDB.
enum StorageBackend {
    Memory(InMemoryStore),
    IndexedDb(IndexedDbStore),
}

// ---------------------------------------------------------------------------
// Memory — the main public API
// ---------------------------------------------------------------------------

/// Browser-compatible AI memory engine.
///
/// Stores memory bullets in an in-memory HashMap or IndexedDB, and supports
/// semantic vector search using a configurable embedding provider (remote API
/// or deterministic mock).
#[wasm_bindgen]
pub struct Memory {
    store: StorageBackend,
    embedder: FetchEmbedder,
}

impl Default for Memory {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl Memory {
    /// Create a new Memory instance with default settings (in-memory store,
    /// mock embedder).
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            store: StorageBackend::Memory(InMemoryStore::new()),
            embedder: FetchEmbedder::default(),
        }
    }

    /// Create a Memory instance from a JS configuration object.
    ///
    /// Accepted config fields:
    /// - `storage` (string): "memory" (default) or "indexeddb".
    /// - `db_name` (string): IndexedDB database name (default "memorus-r").
    /// - `embedding_url` (string): OpenAI-compatible embedding API URL.
    /// - `embedding_api_key` (string): Bearer token for the API.
    /// - `embedding_dimension` (number): vector dimension (default 384).
    #[wasm_bindgen(js_name = "withConfig")]
    pub async fn with_config(config: JsValue) -> Result<Memory, JsError> {
        let cfg: WasmConfig = from_js(config)?;
        let embedder = FetchEmbedder::new(
            cfg.embedding_url,
            cfg.embedding_api_key,
            cfg.embedding_dimension,
        );

        let storage_type = cfg.storage.as_deref().unwrap_or("memory");
        let store = match storage_type {
            "indexeddb" => {
                let db = IndexedDbStore::open(cfg.db_name.as_deref()).await?;
                StorageBackend::IndexedDb(db)
            }
            _ => StorageBackend::Memory(InMemoryStore::new()),
        };

        Ok(Self { store, embedder })
    }

    /// Add a new memory bullet.
    ///
    /// `content` — the text content to store.
    /// `options` — optional JS object with a `metadata` field.
    ///
    /// Returns the created bullet as a JS object.
    pub async fn add(&mut self, content: String, options: JsValue) -> Result<JsValue, JsError> {
        let id = uuid::Uuid::new_v4().to_string();
        let hash = simple_hash(&content);
        let metadata = parse_metadata(&options).unwrap_or_default();
        let now = now_iso();

        let embedding = self.embedder.embed(&content).await?;

        let bullet = WasmBullet {
            id: id.clone(),
            content,
            hash,
            memory_category: "general".to_string(),
            metadata,
            created_at: now.clone(),
            updated_at: now,
            last_verified_at: None,
            embedding: None, // Don't expose raw embedding to JS by default.
        };

        match &mut self.store {
            StorageBackend::Memory(mem) => mem.insert(bullet.clone(), embedding),
            StorageBackend::IndexedDb(idb) => idb.insert(bullet.clone(), embedding).await?,
        }
        to_js(&bullet)
    }

    /// Search for memory bullets similar to the query.
    ///
    /// `query` — the search query text.
    /// `options` — optional JS object with `limit` (number) and
    ///   `threshold` (number, 0..1) fields.
    ///
    /// Returns an array of search results sorted by descending similarity.
    pub async fn search(&self, query: String, options: JsValue) -> Result<JsValue, JsError> {
        let limit = parse_limit(&options).unwrap_or(10);
        let threshold = parse_threshold(&options).unwrap_or(0.0);

        let query_embedding = self.embedder.embed(&query).await?;

        let hits: Vec<SearchHit> = match &self.store {
            StorageBackend::Memory(mem) => mem.search(&query_embedding, limit, threshold),
            StorageBackend::IndexedDb(idb) => {
                idb.search(&query_embedding, limit, threshold).await?
            }
        };

        // Resolve bullet details for each hit.
        let mut results: Vec<WasmSearchResult> = Vec::with_capacity(hits.len());
        for hit in hits {
            let bullet_opt = match &self.store {
                StorageBackend::Memory(mem) => mem.get(&hit.id).cloned(),
                StorageBackend::IndexedDb(idb) => idb.get(&hit.id).await?,
            };
            if let Some(b) = bullet_opt {
                results.push(WasmSearchResult {
                    id: b.id.clone(),
                    content: b.content.clone(),
                    score: hit.score,
                    metadata: b.metadata.clone(),
                });
            }
        }

        to_js(&results)
    }

    /// Update an existing memory bullet's content.
    ///
    /// `id` — the bullet id.
    /// `content` — the new text content.
    pub async fn update(&mut self, id: String, content: String) -> Result<(), JsError> {
        let hash = simple_hash(&content);
        let embedding = self.embedder.embed(&content).await?;
        let updated = match &mut self.store {
            StorageBackend::Memory(mem) => mem.update(&id, content, hash, None, embedding),
            StorageBackend::IndexedDb(idb) => {
                idb.update(&id, content, hash, None, embedding).await?
            }
        };
        if !updated {
            return Err(JsError::new(&format!("bullet not found: {id}")));
        }
        Ok(())
    }

    /// Delete a memory bullet by id.
    pub async fn delete(&mut self, id: String) -> Result<(), JsError> {
        let deleted = match &mut self.store {
            StorageBackend::Memory(mem) => mem.delete(&id),
            StorageBackend::IndexedDb(idb) => idb.delete(&id).await?,
        };
        if !deleted {
            return Err(JsError::new(&format!("bullet not found: {id}")));
        }
        Ok(())
    }

    /// Get a single memory bullet by id.
    ///
    /// Returns the bullet as a JS object, or undefined if not found.
    pub async fn get(&self, id: String) -> Result<JsValue, JsError> {
        let bullet_opt = match &self.store {
            StorageBackend::Memory(mem) => mem.get(&id).cloned(),
            StorageBackend::IndexedDb(idb) => idb.get(&id).await?,
        };
        match bullet_opt {
            Some(bullet) => to_js(&bullet),
            None => Ok(JsValue::UNDEFINED),
        }
    }

    /// Get all memory bullets.
    ///
    /// Returns a JS array of bullet objects.
    #[wasm_bindgen(js_name = "getAll")]
    pub async fn get_all(&self) -> Result<JsValue, JsError> {
        match &self.store {
            StorageBackend::Memory(mem) => {
                let all: Vec<&WasmBullet> = mem.get_all();
                to_js(&all)
            }
            StorageBackend::IndexedDb(idb) => {
                let all = idb.get_all().await?;
                to_js(&all)
            }
        }
    }

    /// Return the number of stored memory bullets.
    pub async fn count(&self) -> u32 {
        match &self.store {
            StorageBackend::Memory(mem) => mem.count() as u32,
            StorageBackend::IndexedDb(idb) => idb.count().await.unwrap_or(0),
        }
    }

    /// Remove all stored memory bullets.
    pub async fn reset(&mut self) {
        match &mut self.store {
            StorageBackend::Memory(mem) => mem.clear(),
            StorageBackend::IndexedDb(idb) => {
                let _ = idb.clear().await;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Return the current time as an ISO-8601 string using js_sys::Date.
fn now_iso() -> String {
    let date = js_sys::Date::new_0();
    date.to_iso_string().as_string().unwrap_or_default()
}
