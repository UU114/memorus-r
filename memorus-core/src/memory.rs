//! AsyncMemory / Memory: async-first facade and synchronous wrapper.
//!
//! This module defines the primary user-facing API for memorus-core.
//! All CRUD operations delegate to [`MemoryCrudEngine`].

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

use std::sync::Arc;

use crate::config::MemorusConfig;
use crate::engine::{AddOptions, MemoryCrudEngine};
use crate::error::{MemoryError, Result};
use crate::filter::FilterExpression;
use crate::models::bullet::VerifiedStatus;
use crate::traits::embedder::{Embedder, MockEmbedder};
use crate::traits::llm_provider::LlmProvider;
use crate::traits::pipeline::{IngestPipeline, SearchPipeline};
use crate::traits::reranker::Reranker;
use crate::traits::vector_store::mock::MockVectorStore;
use crate::traits::vector_store::VectorStore;
use crate::traits::verifier::Verifier;

// ---------------------------------------------------------------------------
// Return types
// ---------------------------------------------------------------------------

/// Result of an `add` operation, containing one entry per extracted memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddResult {
    pub results: Vec<AddResultItem>,
}

/// A single item within an [`AddResult`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddResultItem {
    pub id: String,
    pub memory: String,
    pub event: MemoryEvent,
}

/// The kind of mutation that occurred on a memory record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MemoryEvent {
    #[serde(rename = "ADD")]
    Add,
    #[serde(rename = "UPDATE")]
    Update,
    #[serde(rename = "DELETE")]
    Delete,
    #[serde(rename = "NOOP")]
    Noop,
}

/// A single search hit with relevance score.
///
/// STORY-R102 — extended with trust-layer fields populated when a
/// [`Verifier`](crate::traits::verifier::Verifier) is wired into the engine.
/// The two new fields default to `None` and serialise-skip when absent, so
/// the pre-R102 JSON shape is preserved for verifier-off deployments and
/// legacy consumers deserialise cleanly.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub id: String,
    pub memory: String,
    pub score: f64,
    pub metadata: HashMap<String, Value>,
    /// Verifier-assigned status; `None` when verifier is disabled or no
    /// verifier is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_status: Option<VerifiedStatus>,
    /// Config-driven trust multiplier in `[0.0, 1.0]`; `None` when verifier
    /// is disabled or the bullet is `NotApplicable`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trust_score: Option<f32>,
    /// STORY-R103 — number of bullets that the active verification policy
    /// dropped from this search call. Stamped onto every result of a single
    /// `search()` invocation so callers can surface a "filtered N stale"
    /// hint without an out-of-band telemetry channel. `0` for the `flag`
    /// (default) and `demote` policies, and skip-serialised when zero so the
    /// pre-R103 wire shape is preserved.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub dropped_stale_count: u64,
}

#[inline]
fn is_zero_u64(n: &u64) -> bool {
    *n == 0
}

/// Result of an `update` operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateResult {
    pub id: String,
    pub memory: String,
    pub event: MemoryEvent,
}

/// One entry in a memory's change history.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub id: String,
    pub memory_id: String,
    pub old_memory: Option<String>,
    pub new_memory: Option<String>,
    pub event: MemoryEvent,
    pub created_at: DateTime<Utc>,
}

// ---------------------------------------------------------------------------
// Default dimension constant
// ---------------------------------------------------------------------------

/// Default embedding dimension used by MockEmbedder when no embedder is configured.
const DEFAULT_MOCK_DIMENSION: usize = 384;

// ---------------------------------------------------------------------------
// AsyncMemory
// ---------------------------------------------------------------------------

/// Async-first memory engine.
///
/// All heavy operations are `async`; use [`Memory`] for a blocking wrapper.
/// Internally delegates all CRUD to a [`MemoryCrudEngine`].
pub struct AsyncMemory {
    config: MemorusConfig,
    engine: MemoryCrudEngine,
}

impl AsyncMemory {
    /// Create a new `AsyncMemory` with the given configuration.
    ///
    /// Uses MockVectorStore (in-memory) and MockEmbedder (384-dim) as defaults
    /// when no external providers are configured. For production use with
    /// external backends, prefer [`AsyncMemory::with_components`].
    pub async fn new(config: MemorusConfig) -> Result<Self> {
        // No verifier by default — STORY-R102: callers opt in via
        // `with_components`, the builder, or `new_with_verifier`. When absent,
        // the search path stays byte-identical to the pre-R102 flow.
        Self::new_with_verifier(config, None).await
    }

    /// Create a new `AsyncMemory` with an optional trust-layer verifier,
    /// reusing the same default vector store / embedder / history wiring as
    /// [`AsyncMemory::new`].
    ///
    /// STORY-R102/R103 — `memorus-core` cannot depend on the crate that owns
    /// the production `FileSystemVerifier` (that lives in `memorus-providers`,
    /// which depends on this crate). Bindings therefore construct the verifier
    /// themselves and hand it in here so `search()` emits `verified_status` /
    /// `trust_score` while the rest of the default construction (history from
    /// `config.memory.history`, MockVectorStore/MockEmbedder fallbacks) stays
    /// identical to `new()`. Passing `None` is equivalent to `new()`.
    pub async fn new_with_verifier(
        config: MemorusConfig,
        verifier: Option<std::sync::Arc<dyn Verifier>>,
    ) -> Result<Self> {
        // Build vector store: default to in-memory MockVectorStore
        let vector_store: Box<dyn VectorStore> = Box::new(MockVectorStore::new());

        // Build embedder: default to MockEmbedder with 384 dimensions
        let embedder: Option<Box<dyn Embedder>> = Some(Box::new(MockEmbedder::new(
            config
                .memory
                .vector_store
                .embedding_dims
                .unwrap_or(DEFAULT_MOCK_DIMENSION),
        )));

        // No LLM provider / reranker by default — mirrors `new()`.
        let llm: Option<Box<dyn LlmProvider>> = None;
        let reranker: Option<Box<dyn Reranker>> = None;

        // Build history manager if enabled (same as `new()`).
        #[cfg(feature = "history-sqlite")]
        let history = if config.memory.history.enabled {
            Some(crate::history::HistoryManager::new(&config.memory.history)?)
        } else {
            None
        };

        let engine = MemoryCrudEngine::with_verification(
            vector_store,
            embedder,
            llm,
            reranker,
            verifier,
            config.ace.verification.clone(),
            #[cfg(feature = "history-sqlite")]
            history,
            config.memory.clone(),
        );

        engine.ensure_collection_public().await?;

        Ok(Self { config, engine })
    }

    /// Create an `AsyncMemory` with fully custom components.
    ///
    /// This is the primary constructor for production use where you have
    /// pre-created VectorStore, Embedder, LlmProvider, Reranker, and
    /// (STORY-R102) Verifier instances.
    #[allow(clippy::too_many_arguments)]
    pub async fn with_components(
        config: MemorusConfig,
        vector_store: Box<dyn VectorStore>,
        embedder: Option<Box<dyn Embedder>>,
        llm: Option<Box<dyn LlmProvider>>,
        reranker: Option<Box<dyn Reranker>>,
        verifier: Option<std::sync::Arc<dyn Verifier>>,
        #[cfg(feature = "history-sqlite")] history: Option<crate::history::HistoryManager>,
    ) -> Result<Self> {
        let engine = MemoryCrudEngine::with_verification(
            vector_store,
            embedder,
            llm,
            reranker,
            verifier,
            config.ace.verification.clone(),
            #[cfg(feature = "history-sqlite")]
            history,
            config.memory.clone(),
        );

        engine.ensure_collection_public().await?;

        Ok(Self { config, engine })
    }

    /// Async version of default construction.
    ///
    /// Uses `MemorusConfig::default()` with MockVectorStore and MockEmbedder.
    pub async fn default_async() -> Result<Self> {
        Self::new(MemorusConfig::default()).await
    }

    /// Return a builder for fluent construction.
    pub fn builder() -> AsyncMemoryBuilder {
        AsyncMemoryBuilder::default()
    }

    /// Borrow the active configuration.
    pub fn config(&self) -> &MemorusConfig {
        &self.config
    }

    // -----------------------------------------------------------------------
    // CRUD operations — delegated to MemoryCrudEngine
    // -----------------------------------------------------------------------

    /// Ingest content and extract / deduplicate memories.
    pub async fn add(
        &self,
        content: &str,
        user_id: Option<&str>,
        agent_id: Option<&str>,
        run_id: Option<&str>,
        metadata: Option<HashMap<String, Value>>,
        infer: bool,
    ) -> Result<AddResult> {
        self.engine
            .add(content, user_id, agent_id, run_id, metadata, infer)
            .await
    }

    /// Ingest content with explicit scope + options (P0-1 / P0-3). When an
    /// ingest pipeline is attached and no anchors are supplied, the ACE
    /// Sanitize -> Reflect -> Curate path runs; otherwise the direct path.
    pub async fn add_with_options(
        &self,
        content: &str,
        opts: AddOptions,
    ) -> Result<AddResult> {
        self.engine.add_with_options(content, opts).await
    }

    /// Attach (or replace) the ACE ingest / search pipelines.
    pub fn attach_pipelines(
        &mut self,
        ingest: Option<Arc<dyn IngestPipeline>>,
        search: Option<Arc<dyn SearchPipeline>>,
    ) {
        self.engine.set_pipelines(ingest, search);
    }

    /// Drain and await in-flight recall reinforcement write-backs. Determinism
    /// seam for tests and graceful shutdown.
    pub async fn flush_recall_writebacks(&self) {
        self.engine.flush_recall_writebacks().await;
    }

    /// Ingest content with caller-provided anchors (STORY-R100). Used by the
    /// ingest pipeline to attach distiller-extracted anchors at write time;
    /// the verify CLI tests also drive this path to seed the store.
    #[allow(clippy::too_many_arguments)]
    pub async fn add_with_anchors(
        &self,
        content: &str,
        user_id: Option<&str>,
        agent_id: Option<&str>,
        run_id: Option<&str>,
        metadata: Option<HashMap<String, Value>>,
        infer: bool,
        anchors: Vec<crate::models::Anchor>,
    ) -> Result<AddResult> {
        self.engine
            .add_with_anchors(
                content, user_id, agent_id, run_id, metadata, infer, anchors,
            )
            .await
    }

    /// Semantic search across stored memories.
    ///
    /// When a reranker is configured, it post-processes retrieval results
    /// unless `rerank` is explicitly `Some(false)`. `rerank = None` is
    /// equivalent to `Some(true)` — the reranker runs if present, and is a
    /// no-op if absent.
    pub async fn search(
        &self,
        query: &str,
        limit: Option<usize>,
        filters: Option<FilterExpression>,
        threshold: Option<f64>,
        rerank: Option<bool>,
    ) -> Result<Vec<SearchResult>> {
        self.engine
            .search(query, limit, filters.as_ref(), threshold, rerank)
            .await
    }

    /// Retrieve a single memory by id.
    pub async fn get(&self, id: &str) -> Result<crate::models::BulletMetadata> {
        self.engine.get(id).await
    }

    /// List all memories matching optional scope filters.
    pub async fn get_all(
        &self,
        user_id: Option<&str>,
        agent_id: Option<&str>,
        run_id: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<crate::models::BulletMetadata>> {
        self.engine.get_all(user_id, agent_id, run_id, limit).await
    }

    /// Update the textual content of a memory.
    pub async fn update(&self, id: &str, content: &str) -> Result<UpdateResult> {
        self.engine.update(id, content).await
    }

    /// Persist a verification outcome (and optionally rehydrated anchors)
    /// onto an existing bullet without rewriting its content. STORY-R105.
    ///
    /// Returns `false` when the bullet is not found in the store; callers
    /// treat that as "skip" rather than as an error so the verify CLI can
    /// continue to the next bullet.
    pub async fn apply_verification_patch(
        &self,
        id: &str,
        outcome: &crate::traits::verifier::VerificationOutcome,
        anchors: Option<&[crate::models::Anchor]>,
    ) -> Result<bool> {
        self.engine
            .apply_verification_patch(id, outcome, anchors)
            .await
    }

    /// Persist a decay sweep result back to the store: rewrite `decay_weight`
    /// for the given active bullets and delete the archived bullets. Returns
    /// `(updated, archived)` counts of rows actually touched. Used by the MCP
    /// `run_decay_sweep` tool to make the sweep durable on a real backend.
    pub async fn persist_decay_sweep(
        &self,
        weight_updates: &[(uuid::Uuid, f64)],
        archive_ids: &[uuid::Uuid],
    ) -> Result<(usize, usize)> {
        self.engine
            .persist_decay_sweep(weight_updates, archive_ids)
            .await
    }

    /// Durably apply a batch of metadata patches to existing bullets. Each
    /// entry rewrites only the patched payload keys (sources / supersede /
    /// conflict markers / updated_at) on the resolved record, preserving all
    /// other fields. Returns the count of rows actually patched. Used by the
    /// daemon's consolidate adapter so knowledge-evolution provenance survives.
    pub async fn persist_metadata_patch(
        &self,
        updates: &[(uuid::Uuid, crate::engine::MetadataPatchEntry)],
    ) -> Result<usize> {
        self.engine.persist_metadata_patch(updates).await
    }

    /// Delete a single memory by id.
    pub async fn delete(&self, id: &str) -> Result<()> {
        self.engine.delete(id).await
    }

    /// Delete all memories matching optional scope filters.
    pub async fn delete_all(
        &self,
        user_id: Option<&str>,
        agent_id: Option<&str>,
        run_id: Option<&str>,
    ) -> Result<()> {
        self.engine.delete_all(user_id, agent_id, run_id).await
    }

    /// Completely erase one user's data (Right-to-Erasure / GDPR Art. 17):
    /// drops their vector rows and purges their history, leaving only a
    /// content-free, UUID-only audit trail. Returns the number of memories erased.
    pub async fn erase_user(&self, user_id: &str) -> Result<usize> {
        self.engine.erase_user(user_id).await
    }

    /// Return the change history for a memory.
    pub async fn history(&self, id: &str) -> Result<Vec<HistoryEntry>> {
        self.engine.history(id).await
    }

    /// Reset the entire memory store.
    pub async fn reset(&self) -> Result<()> {
        self.engine.reset().await
    }

    /// Graceful shutdown — flushes in-flight recall reinforcement write-backs
    /// so boosts issued by recent searches are persisted before exit.
    pub async fn shutdown(&self) -> Result<()> {
        self.engine.flush_recall_writebacks().await;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// AsyncMemoryBuilder
// ---------------------------------------------------------------------------

/// Builder for [`AsyncMemory`] with fluent configuration.
#[derive(Default)]
pub struct AsyncMemoryBuilder {
    config: Option<MemorusConfig>,
    vector_store: Option<Box<dyn VectorStore>>,
    embedder: Option<Box<dyn Embedder>>,
    llm: Option<Box<dyn LlmProvider>>,
    reranker: Option<Box<dyn Reranker>>,
    // STORY-R102 — optional trust-layer verifier. Held as `Arc` because the
    // engine may fan out to async tasks; `Box<dyn Verifier>` would not suffice
    // once we wire verifier into background pipelines downstream.
    verifier: Option<std::sync::Arc<dyn Verifier>>,
    ingest_pipeline: Option<Arc<dyn IngestPipeline>>,
    search_pipeline: Option<Arc<dyn SearchPipeline>>,
    #[cfg(feature = "history-sqlite")]
    history: Option<crate::history::HistoryManager>,
}

impl AsyncMemoryBuilder {
    /// Set the configuration to use.
    pub fn config(mut self, config: MemorusConfig) -> Self {
        self.config = Some(config);
        self
    }

    /// Set a custom vector store.
    pub fn vector_store(mut self, store: Box<dyn VectorStore>) -> Self {
        self.vector_store = Some(store);
        self
    }

    /// Set a custom embedder.
    pub fn embedder(mut self, embedder: Box<dyn Embedder>) -> Self {
        self.embedder = Some(embedder);
        self
    }

    /// Set a custom LLM provider.
    pub fn llm(mut self, llm: Box<dyn LlmProvider>) -> Self {
        self.llm = Some(llm);
        self
    }

    /// Set a custom reranker to post-process search results.
    pub fn reranker(mut self, reranker: Box<dyn Reranker>) -> Self {
        self.reranker = Some(reranker);
        self
    }

    /// STORY-R102 — attach a trust-layer verifier. When set, the engine calls
    /// `verify_many` on over-fetched candidates during `search()` so each
    /// returned [`SearchResult`] carries `verified_status` + `trust_score`.
    pub fn verifier(mut self, verifier: std::sync::Arc<dyn Verifier>) -> Self {
        self.verifier = Some(verifier);
        self
    }

    /// Attach an ACE ingest pipeline (Sanitize -> Reflect -> Curate).
    pub fn ingest_pipeline(mut self, pipeline: Arc<dyn IngestPipeline>) -> Self {
        self.ingest_pipeline = Some(pipeline);
        self
    }

    /// Attach an ACE search pipeline (hybrid rank + recall reinforcement).
    pub fn search_pipeline(mut self, pipeline: Arc<dyn SearchPipeline>) -> Self {
        self.search_pipeline = Some(pipeline);
        self
    }

    /// Set a custom history manager.
    #[cfg(feature = "history-sqlite")]
    pub fn history(mut self, history: crate::history::HistoryManager) -> Self {
        self.history = Some(history);
        self
    }

    /// Build the [`AsyncMemory`] instance.
    pub async fn build(self) -> Result<AsyncMemory> {
        let config = self.config.unwrap_or_default();
        let ingest_pipeline = self.ingest_pipeline;
        let search_pipeline = self.search_pipeline;

        let mut memory = if self.vector_store.is_some()
            || self.embedder.is_some()
            || self.llm.is_some()
            || self.reranker.is_some()
            || self.verifier.is_some()
            || ingest_pipeline.is_some()
            || search_pipeline.is_some()
        {
            // Use provided components, falling back to defaults for missing ones
            let vector_store = self
                .vector_store
                .unwrap_or_else(|| Box::new(MockVectorStore::new()));

            let embedder = self.embedder.or_else(|| {
                Some(Box::new(MockEmbedder::new(
                    config
                        .memory
                        .vector_store
                        .embedding_dims
                        .unwrap_or(DEFAULT_MOCK_DIMENSION),
                )) as Box<dyn Embedder>)
            });

            AsyncMemory::with_components(
                config,
                vector_store,
                embedder,
                self.llm,
                self.reranker,
                self.verifier,
                #[cfg(feature = "history-sqlite")]
                self.history,
            )
            .await?
        } else {
            AsyncMemory::new(config).await?
        };

        if ingest_pipeline.is_some() || search_pipeline.is_some() {
            memory.attach_pipelines(ingest_pipeline, search_pipeline);
        }
        Ok(memory)
    }
}

// ---------------------------------------------------------------------------
// Memory (synchronous wrapper)
// ---------------------------------------------------------------------------

/// Blocking wrapper around [`AsyncMemory`].
///
/// Owns a dedicated Tokio runtime so callers do not need an async context.
pub struct Memory {
    runtime: tokio::runtime::Runtime,
    inner: AsyncMemory,
}

impl Memory {
    /// Create a new synchronous `Memory` with the given configuration.
    pub fn new(config: MemorusConfig) -> Result<Self> {
        Self::new_with_verifier(config, None)
    }

    /// Create a synchronous `Memory` with an optional trust-layer verifier.
    ///
    /// STORY-R102/R103 — blocking counterpart of
    /// [`AsyncMemory::new_with_verifier`]; lets bindings inject the production
    /// `FileSystemVerifier` (built in `memorus-providers`) so `search()`
    /// surfaces `verified_status` / `trust_score`. Passing `None` is
    /// equivalent to `new()`.
    pub fn new_with_verifier(
        config: MemorusConfig,
        verifier: Option<std::sync::Arc<dyn Verifier>>,
    ) -> Result<Self> {
        let runtime =
            tokio::runtime::Runtime::new().map_err(|e| MemoryError::IoError { source: e })?;
        let inner = runtime.block_on(AsyncMemory::new_with_verifier(config, verifier))?;
        Ok(Self { runtime, inner })
    }

    /// Borrow the active configuration.
    pub fn config(&self) -> &MemorusConfig {
        self.inner.config()
    }

    /// Ingest content (blocking).
    pub fn add(
        &self,
        content: &str,
        user_id: Option<&str>,
        agent_id: Option<&str>,
        run_id: Option<&str>,
        metadata: Option<HashMap<String, Value>>,
        infer: bool,
    ) -> Result<AddResult> {
        self.runtime
            .block_on(self.inner.add(content, user_id, agent_id, run_id, metadata, infer))
    }

    /// Ingest content with explicit scope + options (blocking).
    pub fn add_with_options(&self, content: &str, opts: AddOptions) -> Result<AddResult> {
        self.runtime
            .block_on(self.inner.add_with_options(content, opts))
    }

    /// Attach (or replace) the ACE ingest / search pipelines (blocking).
    pub fn attach_pipelines(
        &mut self,
        ingest: Option<Arc<dyn IngestPipeline>>,
        search: Option<Arc<dyn SearchPipeline>>,
    ) {
        self.inner.attach_pipelines(ingest, search);
    }

    /// Drain and await in-flight recall reinforcement write-backs (blocking).
    pub fn flush_recall_writebacks(&self) {
        self.runtime.block_on(self.inner.flush_recall_writebacks());
    }

    /// Semantic search (blocking). See [`AsyncMemory::search`] for rerank semantics.
    pub fn search(
        &self,
        query: &str,
        limit: Option<usize>,
        filters: Option<FilterExpression>,
        threshold: Option<f64>,
        rerank: Option<bool>,
    ) -> Result<Vec<SearchResult>> {
        self.runtime
            .block_on(self.inner.search(query, limit, filters, threshold, rerank))
    }

    /// Get a single memory by id (blocking).
    pub fn get(&self, id: &str) -> Result<crate::models::BulletMetadata> {
        self.runtime.block_on(self.inner.get(id))
    }

    /// List all matching memories (blocking).
    pub fn get_all(
        &self,
        user_id: Option<&str>,
        agent_id: Option<&str>,
        run_id: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<crate::models::BulletMetadata>> {
        self.runtime
            .block_on(self.inner.get_all(user_id, agent_id, run_id, limit))
    }

    /// Update a memory's content (blocking).
    pub fn update(&self, id: &str, content: &str) -> Result<UpdateResult> {
        self.runtime.block_on(self.inner.update(id, content))
    }

    /// Delete a single memory (blocking).
    pub fn delete(&self, id: &str) -> Result<()> {
        self.runtime.block_on(self.inner.delete(id))
    }

    /// Delete all matching memories (blocking).
    pub fn delete_all(
        &self,
        user_id: Option<&str>,
        agent_id: Option<&str>,
        run_id: Option<&str>,
    ) -> Result<()> {
        self.runtime
            .block_on(self.inner.delete_all(user_id, agent_id, run_id))
    }

    /// Return change history for a memory (blocking).
    pub fn history(&self, id: &str) -> Result<Vec<HistoryEntry>> {
        self.runtime.block_on(self.inner.history(id))
    }

    /// Reset the entire memory store (blocking).
    pub fn reset(&self) -> Result<()> {
        self.runtime.block_on(self.inner.reset())
    }

    /// Graceful shutdown, consuming the wrapper and its runtime.
    pub fn shutdown(self) -> Result<()> {
        self.runtime.block_on(self.inner.shutdown())
    }
}

impl Default for Memory {
    fn default() -> Self {
        let runtime =
            tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
        let inner = runtime
            .block_on(AsyncMemory::new(MemorusConfig::default()))
            .expect("Failed to create default Memory");
        Self { runtime, inner }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // Compile-time assertion that AsyncMemory is Send + Sync
    fn _assert_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<AsyncMemory>();
        assert_sync::<AsyncMemory>();
    }

    #[test]
    fn test_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<AsyncMemory>();
    }

    #[test]
    fn test_builder_default() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let memory = rt.block_on(AsyncMemory::builder().build()).unwrap();
        assert_eq!(memory.config().memory.vector_store.provider, "sqlite");
    }

    #[test]
    fn test_memory_sync_new() {
        let memory = Memory::new(MemorusConfig::default()).unwrap();
        assert_eq!(memory.config().memory.vector_store.provider, "sqlite");
    }

    #[test]
    fn test_memory_default() {
        let memory = Memory::default();
        assert_eq!(memory.config().memory.vector_store.provider, "sqlite");
    }

    #[test]
    fn test_shutdown() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let memory = rt
            .block_on(AsyncMemory::new(MemorusConfig::default()))
            .unwrap();
        rt.block_on(memory.shutdown()).unwrap();
    }

    #[test]
    fn test_memory_event_serde() {
        let event = MemoryEvent::Add;
        let json = serde_json::to_string(&event).unwrap();
        assert_eq!(json, "\"ADD\"");

        let event: MemoryEvent = serde_json::from_str("\"UPDATE\"").unwrap();
        assert!(matches!(event, MemoryEvent::Update));
    }

    #[test]
    fn test_search_result_serde() {
        let result = SearchResult {
            id: "test-id".to_string(),
            memory: "test memory".to_string(),
            score: 0.95,
            metadata: HashMap::new(),
            verified_status: None,
            trust_score: None,
            dropped_stale_count: 0,
        };
        let json = serde_json::to_string(&result).unwrap();
        let deserialized: SearchResult = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.id, "test-id");
        assert!((deserialized.score - 0.95).abs() < f64::EPSILON);
        // STORY-R102: new fields must omit cleanly from JSON when None so
        // verifier-off deployments keep the pre-R102 wire shape.
        assert!(!json.contains("verified_status"), "unexpected: {json}");
        assert!(!json.contains("trust_score"), "unexpected: {json}");
        // STORY-R103: zero counter must also stay off the wire.
        assert!(!json.contains("dropped_stale_count"), "unexpected: {json}");
    }

    #[test]
    fn test_search_result_serde_with_trust_fields() {
        let result = SearchResult {
            id: "id-2".to_string(),
            memory: "stale memory".to_string(),
            score: 0.42,
            metadata: HashMap::new(),
            verified_status: Some(VerifiedStatus::Stale),
            trust_score: Some(0.3),
            dropped_stale_count: 0,
        };
        let json = serde_json::to_string(&result).unwrap();
        assert!(json.contains("\"verified_status\":\"stale\""), "{json}");
        assert!(json.contains("\"trust_score\":0.3"), "{json}");
        let restored: SearchResult = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.verified_status, Some(VerifiedStatus::Stale));
        assert_eq!(restored.trust_score, Some(0.3));
    }

    #[tokio::test]
    async fn test_default_no_panic() {
        let _ = AsyncMemory::default_async().await.unwrap();
    }

    #[tokio::test]
    async fn test_e2e_add_search_get_update_delete() {
        let memory = AsyncMemory::default_async().await.unwrap();

        // Add
        let added = memory
            .add("Rust uses ownership", Some("user-1"), None, None, None, false)
            .await
            .unwrap();
        assert_eq!(added.results.len(), 1);
        let mem_id = &added.results[0].id;

        // Search
        let found = memory.search("ownership", Some(5), None, None, None).await.unwrap();
        assert!(!found.is_empty());

        // Get (using vector store ID)
        let bullet = memory.get(mem_id).await.unwrap();
        assert!(bullet.content.contains("ownership"));

        // Update (using vector store ID)
        memory
            .update(mem_id, "Rust uses ownership + borrowing")
            .await
            .unwrap();

        // Verify update
        let updated = memory.get(mem_id).await.unwrap();
        assert!(updated.content.contains("borrowing"));

        // Delete (using vector store ID)
        memory.delete(mem_id).await.unwrap();

        // Verify delete
        let result = memory.get(mem_id).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_e2e_add_get_all_delete_all() {
        let memory = AsyncMemory::default_async().await.unwrap();

        // Add multiple memories
        memory
            .add("Fact one", Some("user-1"), None, None, None, false)
            .await
            .unwrap();
        memory
            .add("Fact two", Some("user-1"), None, None, None, false)
            .await
            .unwrap();
        memory
            .add("Fact three", Some("user-2"), None, None, None, false)
            .await
            .unwrap();

        // Get all (unfiltered)
        let all = memory.get_all(None, None, None, None).await.unwrap();
        assert_eq!(all.len(), 3);

        // Delete all for user-1
        memory.delete_all(Some("user-1"), None, None).await.unwrap();

        // Only user-2's memory remains
        let remaining = memory.get_all(None, None, None, None).await.unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].user_id.as_deref(), Some("user-2"));
    }

    #[tokio::test]
    #[cfg(feature = "history-sqlite")]
    async fn test_e2e_history_tracking() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = MemorusConfig::default();
        config.memory.history.enabled = true;
        config.memory.history.db_path = dir
            .path()
            .join("history.db")
            .to_string_lossy()
            .to_string();

        let memory = AsyncMemory::new(config).await.unwrap();

        // Add a memory
        let added = memory
            .add("Original fact", Some("user-1"), None, None, None, false)
            .await
            .unwrap();
        let id = &added.results[0].id;

        // Update it
        memory.update(id, "Updated fact").await.unwrap();

        // Check history
        let history = memory.history(id).await.unwrap();
        assert_eq!(history.len(), 2);
        assert!(matches!(history[0].event, MemoryEvent::Add));
        assert!(matches!(history[1].event, MemoryEvent::Update));
    }

    #[tokio::test]
    async fn test_e2e_reset() {
        let memory = AsyncMemory::default_async().await.unwrap();

        // Add some memories
        memory
            .add("Memory A", None, None, None, None, false)
            .await
            .unwrap();
        memory
            .add("Memory B", None, None, None, None, false)
            .await
            .unwrap();

        // Verify they exist
        let all = memory.get_all(None, None, None, None).await.unwrap();
        assert_eq!(all.len(), 2);

        // Reset
        memory.reset().await.unwrap();

        // Verify empty (after reset, collections are cleared, so get_all returns empty)
        let all = memory.get_all(None, None, None, None).await.unwrap();
        assert!(all.is_empty());
    }

    #[test]
    fn test_memory_sync_full_crud() {
        let memory = Memory::default();

        // Add
        let added = memory.add("sync test content", Some("user-sync"), None, None, None, false).unwrap();
        assert_eq!(added.results.len(), 1);
        let id = added.results[0].id.clone();

        // Get
        let bullet = memory.get(&id).unwrap();
        assert_eq!(bullet.content, "sync test content");

        // Update
        let updated = memory.update(&id, "updated sync content").unwrap();
        assert_eq!(updated.memory, "updated sync content");

        // Search
        let found = memory.search("sync", Some(5), None, None, None).unwrap();
        assert!(!found.is_empty());

        // Get all
        let all = memory.get_all(None, None, None, None).unwrap();
        assert!(!all.is_empty());

        // Delete
        memory.delete(&id).unwrap();
        let result = memory.get(&id);
        assert!(result.is_err());

        // Reset
        memory.reset().unwrap();
    }

    #[test]
    fn test_memory_sync_delete_all() {
        let memory = Memory::default();
        memory.add("a", Some("u1"), None, None, None, false).unwrap();
        memory.add("b", Some("u1"), None, None, None, false).unwrap();
        memory.add("c", Some("u2"), None, None, None, false).unwrap();

        memory.delete_all(Some("u1"), None, None).unwrap();
        let remaining = memory.get_all(None, None, None, None).unwrap();
        assert_eq!(remaining.len(), 1);
    }

    #[test]
    fn test_memory_sync_history() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = MemorusConfig::default();
        config.memory.history.enabled = true;
        config.memory.history.db_path = dir.path().join("hist.db").to_string_lossy().to_string();

        let memory = Memory::new(config).unwrap();
        let added = memory.add("hist test", None, None, None, None, false).unwrap();
        let id = &added.results[0].id;

        memory.update(id, "hist updated").unwrap();
        let history = memory.history(id).unwrap();
        assert_eq!(history.len(), 2);
    }

    #[test]
    fn test_memory_sync_shutdown() {
        let memory = Memory::default();
        memory.add("before shutdown", None, None, None, None, false).unwrap();
        memory.shutdown().unwrap();
    }

    #[tokio::test]
    async fn test_builder_with_custom_vector_store() {
        use crate::traits::vector_store::mock::MockVectorStore;
        let memory = AsyncMemory::builder()
            .vector_store(Box::new(MockVectorStore::new()))
            .build()
            .await
            .unwrap();
        let added = memory.add("builder test", None, None, None, None, false).await.unwrap();
        assert_eq!(added.results.len(), 1);
    }

    #[tokio::test]
    async fn test_builder_with_config() {
        let config = MemorusConfig::default();
        let memory = AsyncMemory::builder()
            .config(config)
            .build()
            .await
            .unwrap();
        assert_eq!(memory.config().memory.vector_store.provider, "sqlite");
    }

    // -----------------------------------------------------------------------
    // Reranker integration tests
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn test_search_without_reranker_preserves_vector_order() {
        // Control: no reranker configured → results come back in vector-store order.
        let memory = AsyncMemory::default_async().await.unwrap();
        memory.add("alpha first", None, None, None, None, false).await.unwrap();
        memory.add("beta second", None, None, None, None, false).await.unwrap();
        memory.add("gamma third", None, None, None, None, false).await.unwrap();

        let results = memory.search("alpha", Some(10), None, None, None).await.unwrap();
        assert_eq!(results.len(), 3);
        // First result's score is the vector similarity, not a synthetic rerank score.
        // The top hit should be the alpha doc against an alpha query (cosine-ish in MockEmbedder).
        assert!(results.iter().any(|r| r.memory.contains("alpha")));
    }

    #[tokio::test]
    async fn test_search_with_mock_reranker_reverses_order() {
        // MockReranker reverses input order → whatever vector-store returned first
        // ends up last, and vice-versa. This confirms the reranker actually ran.
        let memory = AsyncMemory::builder()
            .reranker(Box::new(crate::traits::reranker::MockReranker::new()))
            .build()
            .await
            .unwrap();
        memory.add("alpha first", None, None, None, None, false).await.unwrap();
        memory.add("beta second", None, None, None, None, false).await.unwrap();
        memory.add("gamma third", None, None, None, None, false).await.unwrap();

        // Capture baseline order without reranking for comparison.
        let baseline = memory.search("query", Some(10), None, None, Some(false)).await.unwrap();
        // With reranking (default when reranker set).
        let reranked = memory.search("query", Some(10), None, None, None).await.unwrap();

        assert_eq!(baseline.len(), reranked.len());
        assert!(!baseline.is_empty(), "need at least one hit to compare");

        // Reranked IDs should be the exact reverse of the baseline IDs.
        let baseline_ids: Vec<_> = baseline.iter().map(|r| &r.id).collect();
        let reranked_ids: Vec<_> = reranked.iter().map(|r| &r.id).collect();
        let mut expected = baseline_ids.clone();
        expected.reverse();
        assert_eq!(reranked_ids, expected, "rerank should reverse vector-store order");
    }

    #[tokio::test]
    async fn test_search_rerank_false_bypasses_reranker() {
        // rerank=Some(false) explicitly disables the configured reranker.
        let memory = AsyncMemory::builder()
            .reranker(Box::new(crate::traits::reranker::MockReranker::new()))
            .build()
            .await
            .unwrap();
        memory.add("one", None, None, None, None, false).await.unwrap();
        memory.add("two", None, None, None, None, false).await.unwrap();
        memory.add("three", None, None, None, None, false).await.unwrap();

        let with_rerank = memory.search("q", Some(10), None, None, Some(true)).await.unwrap();
        let without_rerank = memory.search("q", Some(10), None, None, Some(false)).await.unwrap();

        assert_eq!(with_rerank.len(), without_rerank.len());
        let ids_on: Vec<_> = with_rerank.iter().map(|r| &r.id).collect();
        let ids_off: Vec<_> = without_rerank.iter().map(|r| &r.id).collect();
        let mut reversed_off = ids_off.clone();
        reversed_off.reverse();
        assert_eq!(
            ids_on, reversed_off,
            "rerank=Some(true) should reverse; rerank=Some(false) should not"
        );
    }

    // -----------------------------------------------------------------------
    // STORY-R102 — Verifier builder integration
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn test_builder_accepts_verifier_and_tags_results() {
        use crate::traits::verifier::MockVerifier;

        let verifier: std::sync::Arc<dyn Verifier> =
            std::sync::Arc::new(MockVerifier::new().with_default(VerifiedStatus::Verified));

        let memory = AsyncMemory::builder()
            .verifier(verifier)
            .build()
            .await
            .unwrap();

        memory
            .add("plain content", None, None, None, None, false)
            .await
            .unwrap();

        // Anchor-free bullets yield NotApplicable from the mock verifier.
        let results = memory.search("content", Some(5), None, None, None).await.unwrap();
        assert!(!results.is_empty());
        for r in &results {
            assert_eq!(r.verified_status, Some(VerifiedStatus::NotApplicable));
            assert!(r.trust_score.is_none());
        }
    }

    #[tokio::test]
    async fn test_builder_without_verifier_preserves_pre_r102_shape() {
        // Regression — default builder path means no trust fields are set.
        let memory = AsyncMemory::default_async().await.unwrap();
        memory
            .add("unverified content", None, None, None, None, false)
            .await
            .unwrap();
        let results = memory.search("content", Some(5), None, None, None).await.unwrap();
        assert!(!results.is_empty());
        for r in &results {
            assert!(r.verified_status.is_none());
            assert!(r.trust_score.is_none());
        }
    }

    #[tokio::test]
    async fn test_search_rerank_honours_limit() {
        // Reranker `top_k` maps to the caller's limit — must not exceed it.
        let memory = AsyncMemory::builder()
            .reranker(Box::new(crate::traits::reranker::MockReranker::new()))
            .build()
            .await
            .unwrap();
        for i in 0..5 {
            memory
                .add(&format!("memory {i}"), None, None, None, None, false)
                .await
                .unwrap();
        }
        let limited = memory.search("q", Some(2), None, None, None).await.unwrap();
        assert!(limited.len() <= 2, "result count must respect limit");
    }
}
