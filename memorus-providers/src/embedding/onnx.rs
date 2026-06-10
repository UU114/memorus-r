//! Production-grade ONNX embedding provider with proper tokenization.
//!
//! Uses the `ort` crate for ONNX Runtime inference and the `tokenizers` crate
//! for proper WordPiece/BPE tokenization matching the model's vocabulary.
//! Models are automatically downloaded from HuggingFace Hub and cached locally.
//!
//! # Feature flag
//!
//! This module is gated behind `onnx-embedding` and provides a complete
//! embedding pipeline: tokenizer -> ONNX inference -> mean pooling.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use ndarray::{Array2, Array3};
use serde::{Deserialize, Serialize};
use tracing::{debug, info};

use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{Embedder, EmbedderConfig, MemoryAction};

use super::model_manager::ModelManager;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the ONNX embedding provider.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxEmbeddingConfig {
    /// Model name (e.g., "all-MiniLM-L6-v2").
    #[serde(default = "default_model_name")]
    pub model_name: String,

    /// Output embedding dimension.
    #[serde(default)]
    pub dimension: Option<usize>,

    /// Maximum sequence length for tokenization.
    #[serde(default)]
    pub max_seq_length: Option<usize>,

    /// Batch size for batch inference.
    #[serde(default)]
    pub batch_size: Option<usize>,

    /// Custom cache directory for downloaded models.
    #[serde(default)]
    pub cache_dir: Option<PathBuf>,
}

fn default_model_name() -> String {
    "all-MiniLM-L6-v2".to_string()
}

impl Default for OnnxEmbeddingConfig {
    fn default() -> Self {
        Self {
            model_name: default_model_name(),
            dimension: None,
            max_seq_length: None,
            batch_size: None,
            cache_dir: None,
        }
    }
}

impl OnnxEmbeddingConfig {
    fn effective_dimension(&self) -> usize {
        self.dimension.unwrap_or_else(|| model_default_dimension(&self.model_name))
    }

    fn effective_max_seq_length(&self) -> usize {
        self.max_seq_length.unwrap_or(256)
    }

    fn effective_batch_size(&self) -> usize {
        self.batch_size.unwrap_or(32)
    }
}

/// Return the default embedding dimension for a known model.
fn model_default_dimension(model_name: &str) -> usize {
    match model_name {
        "all-MiniLM-L6-v2" => 384,
        "BAAI/bge-small-en-v1.5" => 384,
        "BAAI/bge-base-en-v1.5" => 768,
        _ => 384,
    }
}

// ---------------------------------------------------------------------------
// OnnxNativeEmbedder
// ---------------------------------------------------------------------------

/// Production ONNX embedding provider with proper tokenization and mean pooling.
///
/// Uses `ort::session::Session` for inference wrapped in a `Mutex` since
/// `Session::run()` requires `&mut self` in ort v2. All blocking ONNX Runtime
/// calls are offloaded via `tokio::task::spawn_blocking`.
pub struct OnnxNativeEmbedder {
    session: Arc<Mutex<ort::session::Session>>,
    tokenizer: Arc<tokenizers::Tokenizer>,
    dimension: usize,
    max_seq_length: usize,
    batch_size: usize,
    model_name: String,
}

impl std::fmt::Debug for OnnxNativeEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxNativeEmbedder")
            .field("model_name", &self.model_name)
            .field("dimension", &self.dimension)
            .field("max_seq_length", &self.max_seq_length)
            .field("batch_size", &self.batch_size)
            .finish_non_exhaustive()
    }
}

impl OnnxNativeEmbedder {
    /// Create a new ONNX native embedder.
    ///
    /// This will download the model from HuggingFace Hub if not already cached.
    pub async fn new(config: &OnnxEmbeddingConfig) -> Result<Self> {
        let model_dir = ModelManager::ensure_model(
            &config.model_name,
            config.cache_dir.as_deref(),
        )
        .await?;

        let dimension = config.effective_dimension();
        let max_seq_length = config.effective_max_seq_length();
        let batch_size = config.effective_batch_size();

        info!(
            model = %config.model_name,
            dims = dimension,
            max_seq = max_seq_length,
            path = %model_dir.display(),
            "Loading ONNX native embedder"
        );

        // Load tokenizer.
        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path).map_err(|e| {
            MemoryError::EmbeddingError {
                message: format!(
                    "Failed to load tokenizer from '{}': {}",
                    tokenizer_path.display(),
                    e
                ),
                source: Some(Box::new(std::io::Error::other(e.to_string()))),
            }
        })?;

        // Load ONNX session. Use spawn_blocking since Session::builder().commit_from_file()
        // can be slow for large models.
        let model_path = model_dir.join("model.onnx");
        let session = tokio::task::spawn_blocking({
            let model_path = model_path.clone();
            move || {
                ort::session::Session::builder()
                    .map_err(|e| MemoryError::EmbeddingError {
                        message: format!("Failed to create ONNX session builder: {e}"),
                        source: Some(Box::new(std::io::Error::other(e.to_string()))),
                    })?
                    .commit_from_file(&model_path)
                    .map_err(|e| MemoryError::EmbeddingError {
                        message: format!(
                            "Failed to load ONNX model from '{}': {}",
                            model_path.display(),
                            e
                        ),
                        source: Some(Box::new(std::io::Error::other(e.to_string()))),
                    })
            }
        })
        .await
        .map_err(|e| MemoryError::EmbeddingError {
            message: format!("spawn_blocking panicked while loading ONNX model: {e}"),
            source: None,
        })??;

        debug!(
            model = %config.model_name,
            "ONNX session loaded successfully"
        );

        Ok(Self {
            session: Arc::new(Mutex::new(session)),
            tokenizer: Arc::new(tokenizer),
            dimension,
            max_seq_length,
            batch_size,
            model_name: config.model_name.clone(),
        })
    }

    /// Create from an `EmbedderConfig` (used by factory registration).
    pub async fn from_embedder_config(config: &EmbedderConfig) -> Result<Self> {
        let onnx_config = OnnxEmbeddingConfig {
            model_name: if config.model.is_empty() {
                default_model_name()
            } else {
                config.model.clone()
            },
            dimension: config.embedding_dims,
            max_seq_length: config
                .extra
                .get("max_seq_length")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize),
            batch_size: config
                .extra
                .get("batch_size")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize),
            cache_dir: config
                .extra
                .get("cache_dir")
                .and_then(|v| v.as_str())
                .map(PathBuf::from),
        };
        Self::new(&onnx_config).await
    }
}

#[async_trait]
impl Embedder for OnnxNativeEmbedder {
    async fn embed(&self, text: &str, _action: Option<MemoryAction>) -> Result<Vec<f32>> {
        let session = Arc::clone(&self.session);
        let tokenizer = Arc::clone(&self.tokenizer);
        let text_owned = text.to_string();
        let max_seq = self.max_seq_length;
        let dim = self.dimension;

        tokio::task::spawn_blocking(move || {
            run_single_inference(&session, &tokenizer, &text_owned, max_seq, dim)
        })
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
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let session = Arc::clone(&self.session);
        let tokenizer = Arc::clone(&self.tokenizer);
        let owned_texts: Vec<String> = texts.iter().map(|t| t.to_string()).collect();
        let max_seq = self.max_seq_length;
        let dim = self.dimension;
        let batch_size = self.batch_size;

        tokio::task::spawn_blocking(move || {
            let mut all_results = Vec::with_capacity(owned_texts.len());

            // Process in chunks of batch_size.
            for chunk in owned_texts.chunks(batch_size) {
                let batch_result =
                    run_batch_inference(&session, &tokenizer, chunk, max_seq, dim)?;
                all_results.extend(batch_result);
            }

            Ok(all_results)
        })
        .await
        .map_err(|e| MemoryError::EmbeddingError {
            message: format!("spawn_blocking panicked: {e}"),
            source: None,
        })?
    }

    fn dimensions(&self) -> usize {
        self.dimension
    }

    fn model(&self) -> &str {
        &self.model_name
    }
}

// ---------------------------------------------------------------------------
// Inference helpers
// ---------------------------------------------------------------------------

/// Run ONNX inference for a single text and return its embedding.
fn run_single_inference(
    session: &Mutex<ort::session::Session>,
    tokenizer: &tokenizers::Tokenizer,
    text: &str,
    max_seq_length: usize,
    expected_dim: usize,
) -> Result<Vec<f32>> {
    let results = run_batch_inference(session, tokenizer, &[text.to_string()], max_seq_length, expected_dim)?;
    results
        .into_iter()
        .next()
        .ok_or_else(|| MemoryError::EmbeddingError {
            message: "ONNX inference returned no results".to_string(),
            source: None,
        })
}

/// Run batched ONNX inference with proper padding, attention masking, and mean pooling.
fn run_batch_inference(
    session: &Mutex<ort::session::Session>,
    tokenizer: &tokenizers::Tokenizer,
    texts: &[String],
    max_seq_length: usize,
    expected_dim: usize,
) -> Result<Vec<Vec<f32>>> {
    let batch_size = texts.len();
    if batch_size == 0 {
        return Ok(Vec::new());
    }

    // Tokenize all texts.
    let encodings: Vec<tokenizers::Encoding> = texts
        .iter()
        .map(|text| {
            tokenizer
                .encode(text.as_str(), true)
                .map_err(|e| MemoryError::EmbeddingError {
                    message: format!("Tokenization failed: {e}"),
                    source: Some(Box::new(std::io::Error::other(e.to_string()))),
                })
        })
        .collect::<Result<Vec<_>>>()?;

    // Determine the padded sequence length (min of max token length and max_seq_length).
    let max_len = encodings
        .iter()
        .map(|e| e.get_ids().len())
        .max()
        .unwrap_or(1)
        .min(max_seq_length);

    // Build padded input tensors.
    let mut input_ids_flat: Vec<i64> = Vec::with_capacity(batch_size * max_len);
    let mut attention_mask_flat: Vec<i64> = Vec::with_capacity(batch_size * max_len);
    let mut token_type_ids_flat: Vec<i64> = Vec::with_capacity(batch_size * max_len);

    for encoding in &encodings {
        let ids = encoding.get_ids();
        let type_ids = encoding.get_type_ids();
        let len = ids.len().min(max_len);

        // Copy actual tokens (truncated to max_len).
        for i in 0..len {
            input_ids_flat.push(ids[i] as i64);
            attention_mask_flat.push(1i64);
            token_type_ids_flat.push(type_ids[i] as i64);
        }

        // Pad to max_len.
        for _ in len..max_len {
            input_ids_flat.push(0i64);
            attention_mask_flat.push(0i64);
            token_type_ids_flat.push(0i64);
        }
    }

    // Create ort tensors.
    let shape = vec![batch_size, max_len];

    let input_ids_tensor =
        ort::value::Tensor::from_array((shape.clone(), input_ids_flat)).map_err(|e| {
            MemoryError::EmbeddingError {
                message: format!("Failed to create input_ids tensor: {e}"),
                source: Some(Box::new(std::io::Error::other(e.to_string()))),
            }
        })?;

    let attention_mask_tensor =
        ort::value::Tensor::from_array((shape.clone(), attention_mask_flat.clone())).map_err(
            |e| MemoryError::EmbeddingError {
                message: format!("Failed to create attention_mask tensor: {e}"),
                source: Some(Box::new(std::io::Error::other(e.to_string()))),
            },
        )?;

    let token_type_ids_tensor =
        ort::value::Tensor::from_array((shape, token_type_ids_flat)).map_err(|e| {
            MemoryError::EmbeddingError {
                message: format!("Failed to create token_type_ids tensor: {e}"),
                source: Some(Box::new(std::io::Error::other(e.to_string()))),
            }
        })?;

    // Run inference and extract tensor data within the mutex scope, since
    // SessionOutputs borrows the session.
    let (out_shape, flat_data) = {
        let mut guard = session.lock().map_err(|e| MemoryError::EmbeddingError {
            message: format!("Session mutex poisoned: {e}"),
            source: None,
        })?;

        // Try with token_type_ids first; check if it succeeded.
        let with_type_ids = guard.run(ort::inputs! {
            "input_ids" => input_ids_tensor.clone(),
            "attention_mask" => attention_mask_tensor.clone(),
            "token_type_ids" => token_type_ids_tensor,
        });
        let succeeded = with_type_ids.is_ok();

        // Extract data if first attempt succeeded.
        if succeeded {
            let outputs = with_type_ids.unwrap();
            let output_value = &outputs[0];
            let (shape, flat) = output_value
                .try_extract_tensor::<f32>()
                .map_err(|e| MemoryError::EmbeddingError {
                    message: format!("Failed to extract f32 tensor from ONNX output: {e}"),
                    source: Some(Box::new(std::io::Error::other(e.to_string()))),
                })?;
            (shape.to_vec(), flat.to_vec())
        } else {
            // Drop the error from the first attempt.
            drop(with_type_ids);

            // Retry without token_type_ids.
            let outputs = guard.run(ort::inputs! {
                "input_ids" => input_ids_tensor,
                "attention_mask" => attention_mask_tensor,
            })
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("ONNX inference failed: {e}"),
                source: Some(Box::new(std::io::Error::other(e.to_string()))),
            })?;
            let output_value = &outputs[0];
            let (shape, flat) = output_value
                .try_extract_tensor::<f32>()
                .map_err(|e| MemoryError::EmbeddingError {
                    message: format!("Failed to extract f32 tensor from ONNX output: {e}"),
                    source: Some(Box::new(std::io::Error::other(e.to_string()))),
                })?;
            (shape.to_vec(), flat.to_vec())
        }
    };

    // Perform mean pooling based on output shape.
    let results = if out_shape.len() == 3 {
        // [batch, seq_len, hidden_dim] -> mean pool with attention mask.
        let hidden_dim = out_shape[2] as usize;
        let seq_len_out = out_shape[1] as usize;
        let output_3d = Array3::from_shape_vec(
            (batch_size, seq_len_out, hidden_dim),
            flat_data,
        )
        .map_err(|e| MemoryError::EmbeddingError {
            message: format!("Failed to reshape output tensor: {e}"),
            source: Some(Box::new(std::io::Error::other(e.to_string()))),
        })?;

        // Build attention mask as 2D array [batch, seq_len_out].
        let mask_2d = build_attention_mask_2d(&attention_mask_flat, batch_size, max_len, seq_len_out);

        mean_pool(&output_3d, &mask_2d, expected_dim)
    } else if out_shape.len() == 2 {
        // [batch, hidden_dim] -> already pooled, just slice and L2 normalize.
        let hidden_dim = out_shape[1] as usize;
        let mut results = Vec::with_capacity(batch_size);
        for i in 0..batch_size {
            let start = i * hidden_dim;
            let end = start + hidden_dim.min(expected_dim);
            let mut vec = flat_data[start..end].to_vec();
            vec.resize(expected_dim, 0.0);
            l2_normalize(&mut vec);
            results.push(vec);
        }
        results
    } else {
        return Err(MemoryError::EmbeddingError {
            message: format!(
                "Unexpected ONNX output shape: {:?}. Expected 2D or 3D tensor.",
                out_shape
            ),
            source: None,
        });
    };

    Ok(results)
}

/// Build a 2D attention mask array, potentially adjusting sequence length.
fn build_attention_mask_2d(
    flat_mask: &[i64],
    batch_size: usize,
    input_seq_len: usize,
    output_seq_len: usize,
) -> Array2<f32> {
    let mut mask = Array2::zeros((batch_size, output_seq_len));
    for b in 0..batch_size {
        for s in 0..output_seq_len.min(input_seq_len) {
            mask[[b, s]] = flat_mask[b * input_seq_len + s] as f32;
        }
    }
    mask
}

/// Mean pooling followed by L2 normalization, matching the Python reference.
///
/// For each sample in the batch:
///   pooled    = sum(token_embedding * mask) / sum(mask)
///   embedding = pooled / max(||pooled||, eps)
///
/// L2 normalization is required so vectors produced by the Rust and Python
/// pipelines share the same magnitude and remain interchangeable for cosine
/// ranking across languages.
pub fn mean_pool(
    token_embeddings: &Array3<f32>,
    attention_mask: &Array2<f32>,
    expected_dim: usize,
) -> Vec<Vec<f32>> {
    let batch_size = token_embeddings.shape()[0];
    let seq_len = token_embeddings.shape()[1];
    let hidden_dim = token_embeddings.shape()[2];

    let mut results = Vec::with_capacity(batch_size);

    for b in 0..batch_size {
        let mut sum = vec![0.0f32; hidden_dim];
        let mut mask_sum = 0.0f32;

        for s in 0..seq_len {
            let mask_val = attention_mask[[b, s]];
            if mask_val > 0.0 {
                mask_sum += mask_val;
                for d in 0..hidden_dim {
                    sum[d] += token_embeddings[[b, s, d]] * mask_val;
                }
            }
        }

        // Avoid division by zero.
        if mask_sum > 0.0 {
            for val in sum.iter_mut().take(hidden_dim) {
                *val /= mask_sum;
            }
        }

        // Truncate or pad to expected_dim before normalizing so the unit-norm
        // guarantee holds over the final output vector.
        sum.resize(expected_dim, 0.0);
        sum.truncate(expected_dim);

        // L2 normalize each pooled vector independently.
        l2_normalize(&mut sum);

        results.push(sum);
    }

    results
}

/// L2-normalize a vector in place.
///
/// Divides each component by the vector's Euclidean norm so the result has
/// unit length. To avoid dividing by zero, the norm is clamped to a small
/// epsilon (matching the Python reference, which clips the norm to `1e-9`);
/// a zero (or near-zero) input therefore stays a zero vector rather than
/// producing NaN/Inf.
pub fn l2_normalize(vec: &mut [f32]) {
    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    // Clamp to epsilon to keep the output finite for zero-norm inputs.
    let denom = norm.max(1e-9);
    for v in vec.iter_mut() {
        *v /= denom;
    }
}

// ---------------------------------------------------------------------------
// Factory registration
// ---------------------------------------------------------------------------

/// Register the ONNX native embedding provider into the given factory.
///
/// Note: Since model loading is async, the factory constructor cannot
/// directly create the embedder. Instead, we register a provider that
/// will fail with a helpful message directing users to use the async
/// constructor. For integration use the `OnnxNativeEmbedder::new()` or
/// `OnnxNativeEmbedder::from_embedder_config()` directly.
pub fn register_onnx_native_provider(factory: &crate::embedding::EmbedderFactory) {
    factory.register("onnx-native", |_config: &EmbedderConfig| {
        Err(MemoryError::ConfigError {
            message: "OnnxNativeEmbedder requires async initialization. \
                      Use OnnxNativeEmbedder::new() or ::from_embedder_config() \
                      instead of the synchronous factory."
                .to_string(),
        })
    });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_defaults() {
        let config = OnnxEmbeddingConfig::default();
        assert_eq!(config.model_name, "all-MiniLM-L6-v2");
        assert_eq!(config.dimension, None);
        assert_eq!(config.max_seq_length, None);
        assert_eq!(config.batch_size, None);
        assert!(config.cache_dir.is_none());
    }

    #[test]
    fn test_config_effective_values() {
        let config = OnnxEmbeddingConfig::default();
        assert_eq!(config.effective_dimension(), 384);
        assert_eq!(config.effective_max_seq_length(), 256);
        assert_eq!(config.effective_batch_size(), 32);
    }

    #[test]
    fn test_config_custom_values() {
        let config = OnnxEmbeddingConfig {
            model_name: "BAAI/bge-base-en-v1.5".to_string(),
            dimension: Some(768),
            max_seq_length: Some(512),
            batch_size: Some(16),
            cache_dir: Some(PathBuf::from("/tmp/models")),
        };
        assert_eq!(config.effective_dimension(), 768);
        assert_eq!(config.effective_max_seq_length(), 512);
        assert_eq!(config.effective_batch_size(), 16);
    }

    #[test]
    fn test_model_default_dimension() {
        assert_eq!(model_default_dimension("all-MiniLM-L6-v2"), 384);
        assert_eq!(model_default_dimension("BAAI/bge-small-en-v1.5"), 384);
        assert_eq!(model_default_dimension("BAAI/bge-base-en-v1.5"), 768);
        assert_eq!(model_default_dimension("unknown"), 384);
    }

    /// Return the L2 norm of a slice.
    fn norm_of(v: &[f32]) -> f32 {
        v.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    #[test]
    fn test_mean_pool_identity() {
        // Single sample, single token, dimension 3.
        // With mask = 1, mean pool yields the token itself, then L2 normalized.
        let embeddings = Array3::from_shape_vec(
            (1, 1, 3),
            vec![1.0, 2.0, 3.0],
        )
        .unwrap();
        let mask = Array2::from_shape_vec((1, 1), vec![1.0]).unwrap();

        let results = mean_pool(&embeddings, &mask, 3);
        assert_eq!(results.len(), 1);
        // Direction preserved: result == [1,2,3] / ||[1,2,3]||.
        let n = (1.0f32 + 4.0 + 9.0).sqrt();
        let expected = [1.0 / n, 2.0 / n, 3.0 / n];
        for (a, b) in results[0].iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "Expected {b}, got {a}");
        }
        // And the output is unit length.
        assert!((norm_of(&results[0]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_mean_pool_averaging() {
        // Single sample, 2 tokens, dimension 2.
        // Tokens: [1.0, 2.0] and [3.0, 4.0], both with mask = 1.
        // Mean: [(1+3)/2, (2+4)/2] = [2.0, 3.0], then L2 normalized.
        let embeddings = Array3::from_shape_vec(
            (1, 2, 2),
            vec![1.0, 2.0, 3.0, 4.0],
        )
        .unwrap();
        let mask = Array2::from_shape_vec((1, 2), vec![1.0, 1.0]).unwrap();

        let results = mean_pool(&embeddings, &mask, 2);
        assert_eq!(results.len(), 1);
        let n = (4.0f32 + 9.0).sqrt();
        let expected = [2.0 / n, 3.0 / n];
        for (a, b) in results[0].iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "Expected {b}, got {a}");
        }
        assert!((norm_of(&results[0]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_mean_pool_with_mask() {
        // Single sample, 3 tokens, dimension 2.
        // Tokens: [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]
        // Mask: [1, 1, 0] -> only first two tokens contribute.
        // Mean: [(1+3)/2, (2+4)/2] = [2.0, 3.0], then L2 normalized.
        let embeddings = Array3::from_shape_vec(
            (1, 3, 2),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        .unwrap();
        let mask = Array2::from_shape_vec((1, 3), vec![1.0, 1.0, 0.0]).unwrap();

        let results = mean_pool(&embeddings, &mask, 2);
        assert_eq!(results.len(), 1);
        let n = (4.0f32 + 9.0).sqrt();
        let expected = [2.0 / n, 3.0 / n];
        for (a, b) in results[0].iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "Expected {b}, got {a}");
        }
        assert!((norm_of(&results[0]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_mean_pool_batch() {
        // 2 samples, 2 tokens each, dimension 2.
        // Sample 0: [1, 2], [3, 4], mask [1, 1] -> mean [2, 3]
        // Sample 1: [10, 20], [30, 40], mask [1, 0] -> mean [10, 20]
        // Each row is L2 normalized independently.
        let embeddings = Array3::from_shape_vec(
            (2, 2, 2),
            vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
        )
        .unwrap();
        let mask = Array2::from_shape_vec(
            (2, 2),
            vec![1.0, 1.0, 1.0, 0.0],
        )
        .unwrap();

        let results = mean_pool(&embeddings, &mask, 2);
        assert_eq!(results.len(), 2);

        // Sample 0: [2, 3] normalized.
        let n0 = (4.0f32 + 9.0).sqrt();
        assert!((results[0][0] - 2.0 / n0).abs() < 1e-6);
        assert!((results[0][1] - 3.0 / n0).abs() < 1e-6);

        // Sample 1: [10, 20] normalized (only first token, mask=0 on second).
        let n1 = (100.0f32 + 400.0).sqrt();
        assert!((results[1][0] - 10.0 / n1).abs() < 1e-6);
        assert!((results[1][1] - 20.0 / n1).abs() < 1e-6);

        // Each row independently has unit norm.
        assert!((norm_of(&results[0]) - 1.0).abs() < 1e-6);
        assert!((norm_of(&results[1]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_mean_pool_zero_mask() {
        // All mask values are zero -> should return finite zeros (no NaN/Inf,
        // no division-by-zero panic), matching the Python clip-to-epsilon path.
        let embeddings = Array3::from_shape_vec(
            (1, 2, 3),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        .unwrap();
        let mask = Array2::from_shape_vec((1, 2), vec![0.0, 0.0]).unwrap();

        let results = mean_pool(&embeddings, &mask, 3);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0], vec![0.0, 0.0, 0.0]);
        assert!(results[0].iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_mean_pool_truncate_dimension() {
        // Hidden dim is 4, but expected dim is 2 -> truncate, then normalize.
        let embeddings = Array3::from_shape_vec(
            (1, 1, 4),
            vec![1.0, 2.0, 3.0, 4.0],
        )
        .unwrap();
        let mask = Array2::from_shape_vec((1, 1), vec![1.0]).unwrap();

        let results = mean_pool(&embeddings, &mask, 2);
        assert_eq!(results[0].len(), 2);
        // Truncated to [1, 2], then normalized.
        let n = (1.0f32 + 4.0).sqrt();
        assert!((results[0][0] - 1.0 / n).abs() < 1e-6);
        assert!((results[0][1] - 2.0 / n).abs() < 1e-6);
        assert!((norm_of(&results[0]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_mean_pool_pad_dimension() {
        // Hidden dim is 2, but expected dim is 4 -> pad with zeros, then normalize.
        let embeddings = Array3::from_shape_vec(
            (1, 1, 2),
            vec![1.0, 2.0],
        )
        .unwrap();
        let mask = Array2::from_shape_vec((1, 1), vec![1.0]).unwrap();

        let results = mean_pool(&embeddings, &mask, 4);
        assert_eq!(results[0].len(), 4);
        let n = (1.0f32 + 4.0).sqrt();
        let expected = [1.0 / n, 2.0 / n, 0.0, 0.0];
        for (a, b) in results[0].iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "Expected {b}, got {a}");
        }
        assert!((norm_of(&results[0]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_mean_pool_output_is_unit_norm() {
        // Non-degenerate input: pooled vector must have norm ~= 1.0.
        let embeddings = Array3::from_shape_vec(
            (1, 2, 4),
            vec![0.5, -1.2, 3.3, 0.1, 2.0, 0.7, -0.4, 1.1],
        )
        .unwrap();
        let mask = Array2::from_shape_vec((1, 2), vec![1.0, 1.0]).unwrap();

        let results = mean_pool(&embeddings, &mask, 4);
        assert_eq!(results.len(), 1);
        assert!(
            (norm_of(&results[0]) - 1.0).abs() < 1e-6,
            "Output norm should be ~1.0, got {}",
            norm_of(&results[0])
        );
    }

    #[test]
    fn test_l2_normalize_unit_norm() {
        let mut v = vec![3.0f32, 4.0];
        l2_normalize(&mut v);
        // 3-4-5 triangle: result is [0.6, 0.8] with unit norm.
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);
        assert!((norm_of(&v) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_l2_normalize_zero_vector_stays_finite() {
        // Zero input must not produce NaN/Inf; it stays a zero vector.
        let mut v = vec![0.0f32, 0.0, 0.0];
        l2_normalize(&mut v);
        assert_eq!(v, vec![0.0, 0.0, 0.0]);
        assert!(v.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_l2_normalize_already_unit() {
        let mut v = vec![1.0f32, 0.0, 0.0];
        l2_normalize(&mut v);
        assert!((v[0] - 1.0).abs() < 1e-6);
        assert!((norm_of(&v) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_build_attention_mask_2d() {
        let flat = vec![1i64, 1, 0, 1, 0, 0];
        let mask = build_attention_mask_2d(&flat, 2, 3, 3);
        assert_eq!(mask[[0, 0]], 1.0);
        assert_eq!(mask[[0, 1]], 1.0);
        assert_eq!(mask[[0, 2]], 0.0);
        assert_eq!(mask[[1, 0]], 1.0);
        assert_eq!(mask[[1, 1]], 0.0);
        assert_eq!(mask[[1, 2]], 0.0);
    }

    #[test]
    fn test_build_attention_mask_2d_shorter_output() {
        // Output seq_len is shorter than input.
        let flat = vec![1i64, 1, 1, 0];
        let mask = build_attention_mask_2d(&flat, 2, 2, 1);
        assert_eq!(mask.shape(), &[2, 1]);
        assert_eq!(mask[[0, 0]], 1.0);
        assert_eq!(mask[[1, 0]], 1.0);
    }

    #[test]
    fn test_config_serialization() {
        let config = OnnxEmbeddingConfig {
            model_name: "all-MiniLM-L6-v2".to_string(),
            dimension: Some(384),
            max_seq_length: Some(256),
            batch_size: Some(32),
            cache_dir: None,
        };
        let json = serde_json::to_string(&config).unwrap();
        let deserialized: OnnxEmbeddingConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.model_name, "all-MiniLM-L6-v2");
        assert_eq!(deserialized.dimension, Some(384));
    }

    #[test]
    fn test_config_deserialization_defaults() {
        let json = "{}";
        let config: OnnxEmbeddingConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.model_name, "all-MiniLM-L6-v2");
        assert_eq!(config.dimension, None);
    }

    #[test]
    fn test_factory_registration() {
        let factory = crate::embedding::EmbedderFactory::new();
        register_onnx_native_provider(&factory);
        let providers = factory.available_providers();
        assert!(providers.contains(&"onnx-native".to_string()));
    }

    #[test]
    fn test_factory_sync_creation_returns_error() {
        let factory = crate::embedding::EmbedderFactory::new();
        register_onnx_native_provider(&factory);
        let config = EmbedderConfig::default();
        let result = factory.create("onnx-native", &config);
        assert!(result.is_err());
        let err = result.as_ref().err().unwrap().to_string();
        assert!(
            err.contains("async"),
            "Error should mention async: {err}"
        );
    }

    // Integration test - requires model download.
    #[tokio::test]
    #[ignore]
    async fn test_onnx_native_embed() {
        let config = OnnxEmbeddingConfig::default();
        let embedder = OnnxNativeEmbedder::new(&config).await.unwrap();
        assert_eq!(embedder.dimensions(), 384);
        assert_eq!(embedder.model(), "all-MiniLM-L6-v2");

        let vec = embedder.embed("hello world", None).await.unwrap();
        assert_eq!(vec.len(), 384);

        // Embedding should be deterministic.
        let vec2 = embedder.embed("hello world", None).await.unwrap();
        assert_eq!(vec, vec2);
    }

    #[tokio::test]
    #[ignore]
    async fn test_onnx_native_embed_batch() {
        let config = OnnxEmbeddingConfig::default();
        let embedder = OnnxNativeEmbedder::new(&config).await.unwrap();
        let texts = vec!["hello", "world", "test"];
        let vecs = embedder.embed_batch(&texts, None).await.unwrap();
        assert_eq!(vecs.len(), 3);
        for v in &vecs {
            assert_eq!(v.len(), 384);
        }
    }

    #[tokio::test]
    #[ignore]
    async fn test_onnx_native_from_embedder_config() {
        let config = EmbedderConfig {
            provider: "onnx-native".to_string(),
            model: "all-MiniLM-L6-v2".to_string(),
            embedding_dims: Some(384),
            ..Default::default()
        };
        let embedder = OnnxNativeEmbedder::from_embedder_config(&config)
            .await
            .unwrap();
        assert_eq!(embedder.dimensions(), 384);
    }
}
