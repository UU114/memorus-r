//! Shared, config-driven construction of the server's memory engine.
//!
//! The server entrypoints (MCP, REST, daemon) must operate on a persistent
//! store when the deployment config selects one, instead of the transient
//! `MockVectorStore` baked into `AsyncMemory::new`. This module centralises
//! that wiring so all entrypoints stay consistent.
//!
//! Default-safe: when the config selects an in-memory/mock store (provider
//! `mock`, or `sqlite` with no `path`), construction degrades to the same
//! transient engine as before. A persistent backend is only built when the
//! config deliberately asks for one (e.g. `sqlite` with a file `path`).

use memorus_core::config::MemorusConfig;
use memorus_core::error::Result;
use memorus_core::memory::AsyncMemory;
use memorus_core::traits::{Embedder, VectorStore};

/// Return `true` when the config selects a durable (on-disk / networked)
/// vector store, as opposed to a transient in-memory one.
///
/// The only ambiguous provider is `sqlite`, which is persistent only when a
/// file `path` is configured (no `path` -> `:memory:`). `mock` is always
/// transient. Every other provider is networked / on-disk and treated as
/// persistent.
pub fn is_persistent_store(config: &MemorusConfig) -> bool {
    let vs = &config.memory.vector_store;
    match vs.provider.as_str() {
        "mock" => false,
        "sqlite" => vs.path.is_some(),
        _ => true,
    }
}

/// Build an [`AsyncMemory`] honouring `config.memory.vector_store`.
///
/// * When [`is_persistent_store`] is false, delegates to `AsyncMemory::new`
///   (the existing MockVectorStore + MockEmbedder path) — unchanged behaviour.
/// * Otherwise constructs the configured persistent vector store via the
///   provider factory and an embedder (config-selected, falling back to a
///   deterministic offline `MockEmbedder`), then injects them through
///   `AsyncMemory::builder()`.
pub async fn build_memory_from_config(config: MemorusConfig) -> Result<AsyncMemory> {
    if !is_persistent_store(&config) {
        // Safe default: fully in-memory, no side effects.
        return AsyncMemory::new(config).await;
    }

    use memorus_core::error::MemoryError;
    use memorus_core::traits::embedder::{EmbedderConfig, MockEmbedder};
    use memorus_providers::embedding::factory::EmbedderFactory;
    use memorus_providers::vector::factory::VectorStoreFactory;

    let vs_cfg = config.memory.vector_store.clone();

    // Persistent vector store via the provider factory (sqlite by default).
    let vector_store: Box<dyn VectorStore> =
        VectorStoreFactory::new().create(&vs_cfg.provider, &vs_cfg)?;

    // Embedder: honour an explicitly configured provider; otherwise fall back
    // to a deterministic MockEmbedder so the server stays offline-capable.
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
                    message: format!(
                        "failed to build embedder '{}': {e}",
                        emb_cfg.provider
                    ),
                })?
        }
        _ => Box::new(MockEmbedder::new(dims)),
    };

    AsyncMemory::builder()
        .config(config)
        .vector_store(vector_store)
        .embedder(embedder)
        .build()
        .await
}
