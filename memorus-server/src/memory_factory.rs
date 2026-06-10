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

/// Build and attach the ACE ingest + search pipelines onto an [`AsyncMemory`]
/// when `config.ace.enabled`; attach nothing otherwise.
///
/// This mirrors the bindings reference (`attach_ace_pipelines_async`) so the
/// server surface (MCP / REST / daemon) runs the same sanitize/distill/curate
/// ingest and hybrid-rank/reinforce search behaviour as the CLI and bindings.
/// `AceIngestPipeline::try_from_config(.., None)` builds a no-LLM reflector
/// (rules / degraded-hybrid mode); `AceSearchPipeline::from_config` carries the
/// configured token budget + recall-boost gate. When ACE is disabled nothing
/// is attached and the direct (mock-store) path stays byte-identical. An
/// invalid `privacy.redaction_patterns` regex propagates as a config error
/// (fail-closed startup) rather than panicking.
pub fn attach_ace_pipelines(memory: &mut AsyncMemory, config: &MemorusConfig) -> Result<()> {
    use std::sync::Arc;

    use memorus_ace::pipeline::{AceIngestPipeline, AceSearchPipeline};
    use memorus_core::traits::pipeline::{IngestPipeline, SearchPipeline};

    if !config.ace.enabled {
        return Ok(());
    }
    // Fail-closed on invalid user config: an unparseable
    // `privacy.redaction_patterns` regex propagates as a clean startup
    // configuration error instead of panicking the server process. Routed
    // through `try_from_config` so a broken pattern can never silently disable
    // PII redaction.
    let ingest: Arc<dyn IngestPipeline> = Arc::new(AceIngestPipeline::try_from_config(config, None)?);
    let search: Arc<dyn SearchPipeline> = Arc::new(AceSearchPipeline::from_config(config));
    memory.attach_pipelines(Some(ingest), Some(search));
    Ok(())
}

/// Build an [`AsyncMemory`] honouring `config.memory.vector_store`.
///
/// * When [`is_persistent_store`] is false, delegates to `AsyncMemory::new`
///   (the existing MockVectorStore + MockEmbedder path) — unchanged behaviour.
/// * Otherwise constructs the configured persistent vector store via the
///   provider factory and an embedder (config-selected, falling back to a
///   deterministic offline `MockEmbedder`), then injects them through
///   `AsyncMemory::builder()`.
///
/// In both cases the ACE ingest/search pipelines are attached when
/// `config.ace.enabled`, so every server entrypoint (MCP / REST / daemon)
/// behaves consistently with the bindings/CLI. Attachment is safe on the
/// mock-fallback engine (it is a no-op when ACE is disabled).
pub async fn build_memory_from_config(config: MemorusConfig) -> Result<AsyncMemory> {
    if !is_persistent_store(&config) {
        // Safe default: fully in-memory, no side effects. Still attach the ACE
        // pipelines so the mock-fallback surface matches the persistent one.
        let mut memory = AsyncMemory::new(config.clone()).await?;
        attach_ace_pipelines(&mut memory, &config)?;
        return Ok(memory);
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

    let mut memory = AsyncMemory::builder()
        .config(config.clone())
        .vector_store(vector_store)
        .embedder(embedder)
        .build()
        .await?;
    attach_ace_pipelines(&mut memory, &config)?;
    Ok(memory)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A config string that exercises the mock-fallback path (no persistent
    /// store), letting us toggle `ace.enabled` to assert pipeline attachment.
    fn mock_config(ace_enabled: bool) -> MemorusConfig {
        let mut cfg = MemorusConfig::default();
        // Force the transient mock store so `build_memory_from_config` takes the
        // default-safe branch (no on-disk side effects in tests).
        cfg.memory.vector_store.provider = "mock".to_string();
        cfg.memory.vector_store.path = None;
        cfg.ace.enabled = ace_enabled;
        cfg
    }

    /// With ACE enabled the ingest pipeline is attached, so the privacy
    /// sanitizer redacts secrets before the bullet is stored. The redaction
    /// marker is an observable proof that the pipeline ran on `add`.
    #[tokio::test]
    async fn factory_attaches_ingest_pipeline_when_ace_enabled() {
        let memory = build_memory_from_config(mock_config(true))
            .await
            .expect("build with ace enabled");

        memory
            .add(
                "key is sk-abc123def456ghi789jkl012mno345pqr678",
                None,
                None,
                None,
                None,
                false,
            )
            .await
            .expect("add");

        let bullets = memory.get_all(None, None, None, None).await.expect("get_all");
        assert_eq!(bullets.len(), 1, "one bullet should be stored");
        let stored = &bullets[0].content;
        assert!(
            stored.contains("[REDACTED:API_KEY]"),
            "ACE ingest pipeline must sanitize the secret, got: {stored}"
        );
        assert!(
            !stored.contains("sk-abc123"),
            "raw secret leaked, sanitizer did not run: {stored}"
        );
    }

    /// An invalid custom redaction regex must produce a clean configuration
    /// error from the factory (fail-closed) rather than panicking the process.
    #[tokio::test]
    async fn factory_returns_config_error_on_invalid_redaction_regex() {
        let mut cfg = mock_config(true);
        // Unbalanced group → regex compilation fails inside the sanitizer build.
        cfg.privacy.redaction_patterns = vec!["(unclosed".to_string()];

        let result = build_memory_from_config(cfg).await;
        assert!(
            result.is_err(),
            "invalid redaction regex must fail closed, not build a memory"
        );
        let err = result.err().unwrap();
        assert!(
            matches!(err, memorus_core::error::MemoryError::ConfigError { .. }),
            "expected a ConfigError, got: {err:?}"
        );
    }

    /// With ACE disabled no pipeline is attached, so the raw content is stored
    /// verbatim (no sanitization). This proves attachment is gated on the flag.
    #[tokio::test]
    async fn factory_skips_pipeline_when_ace_disabled() {
        let memory = build_memory_from_config(mock_config(false))
            .await
            .expect("build with ace disabled");

        memory
            .add(
                "key is sk-abc123def456ghi789jkl012mno345pqr678",
                None,
                None,
                None,
                None,
                false,
            )
            .await
            .expect("add");

        let bullets = memory.get_all(None, None, None, None).await.expect("get_all");
        assert_eq!(bullets.len(), 1, "one bullet should be stored");
        let stored = &bullets[0].content;
        assert!(
            stored.contains("sk-abc123"),
            "ACE disabled: raw content must be stored verbatim, got: {stored}"
        );
        assert!(
            !stored.contains("[REDACTED:API_KEY]"),
            "no pipeline should be attached when ACE is disabled: {stored}"
        );
    }
}
