//! Config-driven construction of the CLI's memory engine.
//!
//! Mirrors `memorus-server/src/memory_factory.rs` so the CLI operates on the
//! same persistent store + ACE pipelines as the server entrypoints. Kept in
//! the CLI (rather than depending on `memorus-server`) to avoid pulling the
//! whole REST/MCP/daemon stack into the binary; the construction logic must
//! stay in lock-step with the server factory.
//!
//! Default-safe: when the config selects an in-memory/mock store (`mock`, or
//! `sqlite` with no `path`), construction degrades to the transient engine.

use memorus_core::config::MemorusConfig;
use memorus_core::error::Result;
use memorus_core::memory::AsyncMemory;
use memorus_core::traits::{Embedder, VectorStore};

/// Return `true` when the config selects a durable (on-disk / networked)
/// vector store, as opposed to a transient in-memory one.
pub fn is_persistent_store(config: &MemorusConfig) -> bool {
    let vs = &config.memory.vector_store;
    match vs.provider.as_str() {
        "mock" => false,
        "sqlite" => vs.path.is_some(),
        _ => true,
    }
}

/// Build and attach the ACE ingest + search pipelines when `config.ace.enabled`.
/// Fail-closed on invalid `privacy.redaction_patterns` (propagates a config
/// error rather than silently disabling PII redaction).
pub fn attach_ace_pipelines(memory: &mut AsyncMemory, config: &MemorusConfig) -> Result<()> {
    use std::sync::Arc;

    use memorus_ace::pipeline::{AceIngestPipeline, AceSearchPipeline};
    use memorus_core::traits::pipeline::{IngestPipeline, SearchPipeline};

    if !config.ace.enabled {
        return Ok(());
    }
    let ingest: Arc<dyn IngestPipeline> =
        Arc::new(AceIngestPipeline::try_from_config(config, None)?);
    let search: Arc<dyn SearchPipeline> = Arc::new(AceSearchPipeline::from_config(config));
    memory.attach_pipelines(Some(ingest), Some(search));
    Ok(())
}

/// Build an [`AsyncMemory`] honouring `config.memory.vector_store`.
///
/// Persistent stores are built via the provider factories; a transient/mock
/// config degrades to `AsyncMemory::new`. ACE pipelines are attached in both
/// cases when enabled, so CLI behaviour matches the server and bindings.
pub async fn build_memory_from_config(config: MemorusConfig) -> Result<AsyncMemory> {
    if !is_persistent_store(&config) {
        let mut memory = AsyncMemory::new(config.clone()).await?;
        attach_ace_pipelines(&mut memory, &config)?;
        return Ok(memory);
    }

    use memorus_core::error::MemoryError;
    use memorus_core::traits::embedder::{EmbedderConfig, MockEmbedder};
    use memorus_providers::embedding::factory::EmbedderFactory;
    use memorus_providers::vector::factory::VectorStoreFactory;

    let vs_cfg = config.memory.vector_store.clone();

    let vector_store: Box<dyn VectorStore> =
        VectorStoreFactory::new().create(&vs_cfg.provider, &vs_cfg)?;

    let dims = vs_cfg.embedding_dims.unwrap_or(384);
    let embedder: Box<dyn Embedder> = match config.memory.embedding.as_ref() {
        Some(emb_cfg) if emb_cfg.provider != "mock" => {
            let ec = EmbedderConfig {
                provider: emb_cfg.provider.clone(),
                model: emb_cfg.model.clone().unwrap_or_default(),
                api_key: emb_cfg.api_key.clone(),
                base_url: emb_cfg.base_url.clone(),
                embedding_dims: emb_cfg.dimensions.or(Some(dims)),
                extra: Default::default(),
            };
            EmbedderFactory::new()
                .create(&emb_cfg.provider, &ec)
                .map_err(|e| MemoryError::ConfigError {
                    message: format!("failed to build embedder '{}': {e}", emb_cfg.provider),
                })?
        }
        _ => Box::new(MockEmbedder::new(dims)),
    };

    let mut memory = AsyncMemory::builder()
        .config(config.clone())
        .vector_store(vector_store)
        .embedder(embedder)
        .build()
        .await?;
    attach_ace_pipelines(&mut memory, &config)?;
    Ok(memory)
}
