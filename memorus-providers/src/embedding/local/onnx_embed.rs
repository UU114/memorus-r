//! Generic ONNX Runtime embedding provider.
//!
//! Loads an arbitrary ONNX model from a file path and runs inference using the
//! `ort` crate. The model is expected to accept an `input_ids` tensor of
//! shape `[1, seq_len]` (i64) and an `attention_mask` tensor of the same shape,
//! producing an output tensor whose last dimension is the embedding dimension.
//!
//! For production use, pair with a proper tokenizer (e.g., `tokenizers` crate).
//! This implementation uses a simplistic byte-level tokenization suitable for
//! testing and prototyping.

use async_trait::async_trait;
use std::sync::{Arc, Mutex};

use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{Embedder, EmbedderConfig, MemoryAction};
use tracing::debug;

// ---------------------------------------------------------------------------
// OnnxEmbedder
// ---------------------------------------------------------------------------

/// Generic ONNX embedding provider.
///
/// Wraps an `ort::session::Session` loaded from a user-specified `.onnx` file.
/// All blocking ONNX Runtime calls are offloaded via
/// `tokio::task::spawn_blocking`.
pub struct OnnxEmbedder {
    session: Arc<Mutex<ort::session::Session>>,
    model_path: String,
    dimensions: usize,
}

impl std::fmt::Debug for OnnxEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxEmbedder")
            .field("model_path", &self.model_path)
            .field("dimensions", &self.dimensions)
            .finish_non_exhaustive()
    }
}

impl OnnxEmbedder {
    /// Create a new OnnxEmbedder from an `EmbedderConfig`.
    ///
    /// Required config fields:
    /// - `extra["model_path"]` — path to the `.onnx` file.
    /// - `embedding_dims` — output embedding dimensionality (required because
    ///   not all ONNX models expose shape metadata at graph level).
    pub fn new(config: &EmbedderConfig) -> Result<Self> {
        let model_path = config
            .extra
            .get("model_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| MemoryError::ConfigError {
                message: "OnnxEmbedder requires extra[\"model_path\"] pointing to an .onnx file"
                    .to_string(),
            })?
            .to_string();

        let dimensions = config.embedding_dims.ok_or_else(|| MemoryError::ConfigError {
            message: "OnnxEmbedder requires embedding_dims to be set".to_string(),
        })?;

        debug!(
            path = %model_path,
            dims = dimensions,
            "Initializing OnnxEmbedder"
        );

        let session = ort::session::Session::builder()
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("Failed to create ONNX session builder: {e}"),
                source: Some(Box::new(std::io::Error::other(e.to_string()))),
            })?
            .commit_from_file(&model_path)
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("Failed to load ONNX model from '{model_path}': {e}"),
                source: Some(Box::new(std::io::Error::other(e.to_string()))),
            })?;

        Ok(Self {
            session: Arc::new(Mutex::new(session)),
            model_path,
            dimensions,
        })
    }
}

#[async_trait]
impl Embedder for OnnxEmbedder {
    async fn embed(&self, text: &str, _action: Option<MemoryAction>) -> Result<Vec<f32>> {
        let session = Arc::clone(&self.session);
        let text_owned = text.to_string();
        let dims = self.dimensions;

        tokio::task::spawn_blocking(move || run_onnx_inference(&session, &text_owned, dims))
            .await
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("spawn_blocking panicked: {e}"),
                source: None,
            })?
    }

    async fn embed_batch(
        &self,
        texts: &[&str],
        _action: Option<MemoryAction>,
    ) -> Result<Vec<Vec<f32>>> {
        let session = Arc::clone(&self.session);
        let owned_texts: Vec<String> = texts.iter().map(|t| t.to_string()).collect();
        let dims = self.dimensions;

        tokio::task::spawn_blocking(move || {
            let mut results = Vec::with_capacity(owned_texts.len());
            for text in &owned_texts {
                results.push(run_onnx_inference(&session, text, dims)?);
            }
            Ok(results)
        })
        .await
        .map_err(|e| MemoryError::EmbeddingError {
            message: format!("spawn_blocking panicked: {e}"),
            source: None,
        })?
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn model(&self) -> &str {
        &self.model_path
    }
}

// ---------------------------------------------------------------------------
// Inference helper
// ---------------------------------------------------------------------------

/// Run a single embedding inference through the ONNX session.
///
/// Uses a simplistic byte-level tokenization (each UTF-8 byte becomes a token
/// ID). Real deployments should use a proper tokenizer matching the model's
/// vocabulary.
fn run_onnx_inference(
    session: &Mutex<ort::session::Session>,
    text: &str,
    expected_dims: usize,
) -> Result<Vec<f32>> {
    // Simple byte-level "tokenization" — adequate for testing.
    let token_ids: Vec<i64> = text.bytes().map(|b| b as i64).collect();
    let seq_len = token_ids.len().max(1);
    let attention_mask: Vec<i64> = vec![1i64; seq_len];

    let input_ids = ort::value::Tensor::from_array((vec![1usize, seq_len], token_ids)).map_err(
        |e| MemoryError::EmbeddingError {
            message: format!("Failed to create input_ids tensor: {e}"),
            source: Some(Box::new(std::io::Error::other(e.to_string()))),
        },
    )?;

    let attn_mask =
        ort::value::Tensor::from_array((vec![1usize, seq_len], attention_mask)).map_err(|e| {
            MemoryError::EmbeddingError {
                message: format!("Failed to create attention_mask tensor: {e}"),
                source: Some(Box::new(std::io::Error::other(e.to_string()))),
            }
        })?;

    let mut guard = session.lock().map_err(|e| MemoryError::EmbeddingError {
        message: format!("Mutex poisoned: {e}"),
        source: None,
    })?;

    let outputs = guard
        .run(ort::inputs! {
            "input_ids" => input_ids,
            "attention_mask" => attn_mask,
        })
        .map_err(|e| MemoryError::EmbeddingError {
            message: format!("ONNX inference failed: {e}"),
            source: Some(Box::new(std::io::Error::other(e.to_string()))),
        })?;

    // Extract the first output tensor.
    let output_value = &outputs[0];

    let (_shape, flat) = output_value
        .try_extract_tensor::<f32>()
        .map_err(|e| MemoryError::EmbeddingError {
            message: format!("Failed to extract f32 tensor from ONNX output: {e}"),
            source: Some(Box::new(std::io::Error::other(e.to_string()))),
        })?;

    // The output shape is typically [1, seq_len, dims] or [1, dims].
    // Take the first `expected_dims` floats from the flattened output as the
    // embedding vector (first token / CLS representation).
    if flat.len() >= expected_dims {
        Ok(flat[..expected_dims].to_vec())
    } else {
        // Pad with zeros if the output is smaller than expected.
        let mut vec = flat.to_vec();
        vec.resize(expected_dims, 0.0);
        Ok(vec)
    }
}

/// Register the ONNX provider into the given factory.
pub fn register_onnx_provider(factory: &crate::embedding::EmbedderFactory) {
    factory.register("onnx", |config: &EmbedderConfig| {
        Ok(Box::new(OnnxEmbedder::new(config)?))
    });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn test_new_missing_model_path() {
        let config = EmbedderConfig {
            provider: "onnx".to_string(),
            model: "custom".to_string(),
            embedding_dims: Some(384),
            extra: HashMap::new(),
            ..Default::default()
        };
        let result = OnnxEmbedder::new(&config);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("model_path"),
            "Error should mention model_path: {err}"
        );
    }

    #[test]
    fn test_new_missing_dims() {
        let mut extra = HashMap::new();
        extra.insert(
            "model_path".to_string(),
            serde_json::Value::String("/tmp/model.onnx".to_string()),
        );
        let config = EmbedderConfig {
            provider: "onnx".to_string(),
            model: "custom".to_string(),
            embedding_dims: None,
            extra,
            ..Default::default()
        };
        let result = OnnxEmbedder::new(&config);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("embedding_dims"),
            "Error should mention embedding_dims: {err}"
        );
    }

    #[test]
    fn test_new_nonexistent_model_file() {
        let mut extra = HashMap::new();
        extra.insert(
            "model_path".to_string(),
            serde_json::Value::String("/nonexistent/path/model.onnx".to_string()),
        );
        let config = EmbedderConfig {
            provider: "onnx".to_string(),
            model: "custom".to_string(),
            embedding_dims: Some(384),
            extra,
            ..Default::default()
        };
        let result = OnnxEmbedder::new(&config);
        // Should fail because the file doesn't exist.
        assert!(result.is_err());
    }
}
