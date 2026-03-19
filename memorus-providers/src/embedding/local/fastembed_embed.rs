//! FastEmbed-based local embedding provider.
//!
//! Uses the `fastembed` crate to load and run sentence-transformer models
//! entirely on CPU without network access after initial model download.

use async_trait::async_trait;
use std::sync::{Arc, Mutex};

use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{Embedder, EmbedderConfig, MemoryAction};
use tracing::debug;

// ---------------------------------------------------------------------------
// Supported models and their dimensions
// ---------------------------------------------------------------------------

/// Return embedding dimensions for a known model name.
fn model_dimensions(model: &str) -> usize {
    match model {
        "all-MiniLM-L6-v2" => 384,
        "BAAI/bge-small-en-v1.5" => 384,
        "BAAI/bge-base-en-v1.5" => 768,
        _ => 384, // default fallback
    }
}

/// Map user-facing model name to `fastembed::EmbeddingModel` enum.
fn resolve_model(name: &str) -> std::result::Result<fastembed::EmbeddingModel, String> {
    match name {
        "all-MiniLM-L6-v2" | "" => Ok(fastembed::EmbeddingModel::AllMiniLML6V2),
        "BAAI/bge-small-en-v1.5" => Ok(fastembed::EmbeddingModel::BGESmallENV15),
        "BAAI/bge-base-en-v1.5" => Ok(fastembed::EmbeddingModel::BGEBaseENV15),
        other => Err(format!(
            "Unsupported fastembed model: '{other}'. \
             Supported: all-MiniLM-L6-v2, BAAI/bge-small-en-v1.5, BAAI/bge-base-en-v1.5"
        )),
    }
}

// ---------------------------------------------------------------------------
// FastEmbedEmbedder
// ---------------------------------------------------------------------------

/// Local embedding provider backed by the `fastembed` crate.
///
/// Because `fastembed::TextEmbedding::embed` requires `&mut self`, the inner
/// model is wrapped in an `Arc<Mutex<_>>`. All blocking fastembed calls are
/// offloaded via `tokio::task::spawn_blocking` to avoid stalling the async
/// runtime.
pub struct FastEmbedEmbedder {
    model: Arc<Mutex<fastembed::TextEmbedding>>,
    model_name: String,
    dimensions: usize,
}

impl FastEmbedEmbedder {
    /// Create a new FastEmbedEmbedder from an `EmbedderConfig`.
    ///
    /// The `config.model` field selects the sentence-transformer model.
    /// If empty or unset, defaults to `all-MiniLM-L6-v2` (384-d).
    pub fn new(config: &EmbedderConfig) -> Result<Self> {
        let model_name = if config.model.is_empty() {
            "all-MiniLM-L6-v2".to_string()
        } else {
            config.model.clone()
        };

        let fe_model = resolve_model(&model_name).map_err(|msg| MemoryError::ConfigError {
            message: msg,
        })?;

        let dimensions = config.embedding_dims.unwrap_or_else(|| model_dimensions(&model_name));

        debug!(
            model = %model_name,
            dims = dimensions,
            "Initializing FastEmbedEmbedder"
        );

        let init_options = fastembed::TextInitOptions::new(fe_model)
            .with_show_download_progress(false);

        let text_embedding =
            fastembed::TextEmbedding::try_new(init_options).map_err(|e| {
                MemoryError::EmbeddingError {
                    message: format!("Failed to initialize fastembed model '{model_name}': {e}"),
                    source: Some(Box::new(std::io::Error::other(e.to_string()))),
                }
            })?;

        Ok(Self {
            model: Arc::new(Mutex::new(text_embedding)),
            model_name,
            dimensions,
        })
    }
}

#[async_trait]
impl Embedder for FastEmbedEmbedder {
    async fn embed(&self, text: &str, _action: Option<MemoryAction>) -> Result<Vec<f32>> {
        let texts = vec![text.to_string()];
        let model = Arc::clone(&self.model);

        let result = tokio::task::spawn_blocking(move || {
            let mut guard = model.lock().map_err(|e| MemoryError::EmbeddingError {
                message: format!("Mutex poisoned: {e}"),
                source: None,
            })?;
            guard
                .embed(texts, Some(1))
                .map_err(|e| MemoryError::EmbeddingError {
                    message: format!("fastembed embed failed: {e}"),
                    source: Some(Box::new(std::io::Error::other(e.to_string()))),
                })
        })
        .await
        .map_err(|e| MemoryError::EmbeddingError {
            message: format!("spawn_blocking panicked: {e}"),
            source: None,
        })??;

        result.into_iter().next().ok_or_else(|| MemoryError::EmbeddingError {
            message: "fastembed returned no embeddings".to_string(),
            source: None,
        })
    }

    async fn embed_batch(
        &self,
        texts: &[&str],
        _action: Option<MemoryAction>,
    ) -> Result<Vec<Vec<f32>>> {
        let owned_texts: Vec<String> = texts.iter().map(|t| t.to_string()).collect();
        let batch_size = owned_texts.len();
        let model = Arc::clone(&self.model);

        let result = tokio::task::spawn_blocking(move || {
            let mut guard = model.lock().map_err(|e| MemoryError::EmbeddingError {
                message: format!("Mutex poisoned: {e}"),
                source: None,
            })?;
            guard
                .embed(owned_texts, Some(batch_size))
                .map_err(|e| MemoryError::EmbeddingError {
                    message: format!("fastembed embed_batch failed: {e}"),
                    source: Some(Box::new(std::io::Error::other(e.to_string()))),
                })
        })
        .await
        .map_err(|e| MemoryError::EmbeddingError {
            message: format!("spawn_blocking panicked: {e}"),
            source: None,
        })??;

        Ok(result)
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn model(&self) -> &str {
        &self.model_name
    }
}

/// Register the fastembed provider into the given factory.
pub fn register_fastembed_provider(factory: &crate::embedding::EmbedderFactory) {
    factory.register("fastembed", |config: &EmbedderConfig| {
        Ok(Box::new(FastEmbedEmbedder::new(config)?))
    });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_model_known() {
        assert!(resolve_model("all-MiniLM-L6-v2").is_ok());
        assert!(resolve_model("BAAI/bge-small-en-v1.5").is_ok());
        assert!(resolve_model("BAAI/bge-base-en-v1.5").is_ok());
    }

    #[test]
    fn test_resolve_model_default() {
        assert!(resolve_model("").is_ok());
    }

    #[test]
    fn test_resolve_model_unknown() {
        assert!(resolve_model("nonexistent-model").is_err());
    }

    #[test]
    fn test_model_dimensions() {
        assert_eq!(model_dimensions("all-MiniLM-L6-v2"), 384);
        assert_eq!(model_dimensions("BAAI/bge-small-en-v1.5"), 384);
        assert_eq!(model_dimensions("BAAI/bge-base-en-v1.5"), 768);
        assert_eq!(model_dimensions("unknown"), 384);
    }

    // Integration tests that require model download are marked #[ignore].
    #[tokio::test]
    #[ignore]
    async fn test_fastembed_embed() {
        let config = EmbedderConfig {
            provider: "fastembed".to_string(),
            model: "all-MiniLM-L6-v2".to_string(),
            ..Default::default()
        };
        let embedder = FastEmbedEmbedder::new(&config).unwrap();
        assert_eq!(embedder.dimensions(), 384);
        assert_eq!(embedder.model(), "all-MiniLM-L6-v2");

        let vec = embedder.embed("hello world", None).await.unwrap();
        assert_eq!(vec.len(), 384);
    }

    #[tokio::test]
    #[ignore]
    async fn test_fastembed_embed_batch() {
        let config = EmbedderConfig {
            provider: "fastembed".to_string(),
            model: "all-MiniLM-L6-v2".to_string(),
            ..Default::default()
        };
        let embedder = FastEmbedEmbedder::new(&config).unwrap();
        let texts = vec!["hello", "world"];
        let vecs = embedder.embed_batch(&texts, None).await.unwrap();
        assert_eq!(vecs.len(), 2);
        for v in &vecs {
            assert_eq!(v.len(), 384);
        }
    }

    #[tokio::test]
    #[ignore]
    async fn test_fastembed_deterministic() {
        let config = EmbedderConfig {
            provider: "fastembed".to_string(),
            model: "all-MiniLM-L6-v2".to_string(),
            ..Default::default()
        };
        let embedder = FastEmbedEmbedder::new(&config).unwrap();
        let v1 = embedder.embed("test", None).await.unwrap();
        let v2 = embedder.embed("test", None).await.unwrap();
        assert_eq!(v1, v2, "Same input must produce identical embeddings");
    }
}
