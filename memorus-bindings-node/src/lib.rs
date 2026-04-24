//! memorus-bindings-node: napi-rs Node.js bindings for the Memorus memory engine.
//!
//! Exposes a `Memory` class with async CRUD methods that map to JS Promises.

#![deny(clippy::all)]

use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

mod conversions;
mod error;

use conversions::{
    add_result_to_js, bullet_to_js, history_entry_to_js, parse_add_options, parse_search_options,
    search_result_to_js,
};
use error::to_napi_error;
use memorus_core::config::MemorusConfig;
use memorus_core::memory::AsyncMemory;

/// Node.js-facing Memory class wrapping the Rust async memory engine.
///
/// All CRUD methods are async and return Promises on the JS side.
/// The inner `AsyncMemory` is wrapped in `Arc` for safe sharing across
/// napi-rs async boundaries.
#[napi(js_name = "Memory")]
pub struct JsMemory {
    inner: Arc<AsyncMemory>,
}

#[napi]
impl JsMemory {
    /// Create a new Memory instance.
    ///
    /// - No arguments: uses default in-memory configuration.
    /// - `{ configPath: "/path/to/config.toml" }`: loads config from file.
    #[napi(constructor)]
    pub fn new(config: Option<serde_json::Value>) -> Result<Self> {
        let rt = tokio::runtime::Runtime::new().map_err(to_napi_error)?;
        let inner = rt
            .block_on(async {
                let memorus_config = match config {
                    Some(ref cfg) => {
                        if let Some(path) = cfg.get("configPath").and_then(|v| v.as_str()) {
                            MemorusConfig::from_file(path)?
                        } else {
                            MemorusConfig::default()
                        }
                    }
                    None => MemorusConfig::default(),
                };
                AsyncMemory::new(memorus_config).await
            })
            .map_err(to_napi_error)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Add content to the memory store.
    ///
    /// Returns a Promise resolving to `{ results: [{ id, memory, event }] }`.
    /// Options: `{ userId?, agentId?, runId?, metadata?, infer? }`.
    #[napi]
    pub async fn add(
        &self,
        content: String,
        options: Option<serde_json::Value>,
    ) -> Result<serde_json::Value> {
        let opts = parse_add_options(options);
        let inner = Arc::clone(&self.inner);
        let result = inner
            .add(
                &content,
                opts.user_id.as_deref(),
                opts.agent_id.as_deref(),
                opts.run_id.as_deref(),
                opts.metadata,
                opts.infer,
            )
            .await
            .map_err(to_napi_error)?;
        Ok(add_result_to_js(&result))
    }

    /// Semantic search across stored memories.
    ///
    /// Returns a Promise resolving to an array of `{ id, memory, score, metadata }`.
    /// Options: `{ limit?, threshold?, filters? }`.
    #[napi]
    pub async fn search(
        &self,
        query: String,
        options: Option<serde_json::Value>,
    ) -> Result<Vec<serde_json::Value>> {
        let opts = parse_search_options(options);
        let inner = Arc::clone(&self.inner);
        let results = inner
            .search(&query, opts.limit, opts.filters, opts.threshold, None)
            .await
            .map_err(to_napi_error)?;
        Ok(results.iter().map(search_result_to_js).collect())
    }

    /// Update the content of an existing memory by ID.
    #[napi]
    pub async fn update(&self, id: String, content: String) -> Result<()> {
        let inner = Arc::clone(&self.inner);
        inner.update(&id, &content).await.map_err(to_napi_error)?;
        Ok(())
    }

    /// Delete a single memory by ID.
    #[napi]
    pub async fn delete(&self, id: String) -> Result<()> {
        let inner = Arc::clone(&self.inner);
        inner.delete(&id).await.map_err(to_napi_error)
    }

    /// Retrieve a single memory by ID.
    ///
    /// Returns the bullet object or null if not found.
    #[napi]
    pub async fn get(&self, id: String) -> Result<Option<serde_json::Value>> {
        let inner = Arc::clone(&self.inner);
        match inner.get(&id).await {
            Ok(bullet) => Ok(Some(bullet_to_js(&bullet))),
            Err(memorus_core::error::MemoryError::NotFound { .. }) => Ok(None),
            Err(e) => Err(to_napi_error(e)),
        }
    }

    /// Retrieve all memories.
    ///
    /// Returns an array of bullet objects.
    #[napi(js_name = "getAll")]
    pub async fn get_all(&self) -> Result<Vec<serde_json::Value>> {
        let inner = Arc::clone(&self.inner);
        let bullets = inner
            .get_all(None, None, None, None)
            .await
            .map_err(to_napi_error)?;
        Ok(bullets.iter().map(bullet_to_js).collect())
    }

    /// Retrieve the change history for a memory by ID.
    #[napi]
    pub async fn history(&self, id: String) -> Result<Vec<serde_json::Value>> {
        let inner = Arc::clone(&self.inner);
        let entries = inner.history(&id).await.map_err(to_napi_error)?;
        Ok(entries.iter().map(history_entry_to_js).collect())
    }

    /// Return the number of stored memories.
    #[napi]
    pub async fn count(&self) -> Result<u32> {
        let inner = Arc::clone(&self.inner);
        let all = inner
            .get_all(None, None, None, None)
            .await
            .map_err(to_napi_error)?;
        Ok(all.len() as u32)
    }

    /// Reset the entire memory store, removing all records.
    #[napi]
    pub async fn reset(&self) -> Result<()> {
        let inner = Arc::clone(&self.inner);
        inner.reset().await.map_err(to_napi_error)
    }
}
