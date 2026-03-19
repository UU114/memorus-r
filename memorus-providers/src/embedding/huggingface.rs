//! HuggingFace Inference API Embedding provider.
//!
//! Uses the `feature-extraction` pipeline endpoint with Bearer token auth.
//! Supports sentence-transformers and BERT-like models with automatic
//! response format detection and optional mean pooling.

use async_trait::async_trait;
use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{Embedder, EmbedderConfig, MemoryAction};
use serde_json::json;
use std::time::Duration;
use tracing::debug;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const DEFAULT_BASE_URL: &str = "https://api-inference.huggingface.co";
const DEFAULT_MODEL: &str = "sentence-transformers/all-MiniLM-L6-v2";
const DEFAULT_DIMS: usize = 384;
const DEFAULT_TIMEOUT_SECS: u64 = 60; // HF cold start can be slow

// ---------------------------------------------------------------------------
// HuggingFaceEmbedder
// ---------------------------------------------------------------------------

/// Embedder backed by the HuggingFace Inference API feature-extraction
/// pipeline.
pub struct HuggingFaceEmbedder {
    client: reqwest::Client,
    model: String,
    api_key: String,
    base_url: String,
    dims: usize,
    wait_for_model: bool,
}

impl HuggingFaceEmbedder {
    /// Create a new HuggingFace embedder.
    ///
    /// Required config fields:
    /// - `api_key`: HuggingFace API token (`hf_...`)
    /// - `model`: model ID (default `sentence-transformers/all-MiniLM-L6-v2`)
    pub fn new(config: &EmbedderConfig) -> Result<Self> {
        let api_key =
            config.api_key.clone().ok_or_else(|| MemoryError::ConfigError {
                message: "HuggingFace embedding requires an API key"
                    .to_string(),
            })?;

        let model = if config.model.is_empty() {
            DEFAULT_MODEL.to_string()
        } else {
            config.model.clone()
        };

        let base_url = config
            .base_url
            .clone()
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());

        let dims = config.embedding_dims.unwrap_or(DEFAULT_DIMS);

        let wait_for_model = config
            .extra
            .get("wait_for_model")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let timeout_secs = config
            .extra
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .unwrap_or(DEFAULT_TIMEOUT_SECS);

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("Failed to create HTTP client: {e}"),
                source: Some(Box::new(e)),
            })?;

        Ok(Self {
            client,
            model,
            api_key,
            base_url,
            dims,
            wait_for_model,
        })
    }

    /// Build the feature-extraction endpoint URL.
    fn feature_extraction_url(&self) -> String {
        format!(
            "{}/pipeline/feature-extraction/{}",
            self.base_url, self.model
        )
    }

    /// Call the HuggingFace feature-extraction API.
    async fn call_api(
        &self,
        inputs: serde_json::Value,
    ) -> Result<serde_json::Value> {
        let url = self.feature_extraction_url();

        let body = json!({
            "inputs": inputs,
            "options": {
                "wait_for_model": self.wait_for_model,
            },
        });

        debug!(
            model = %self.model,
            "Sending HuggingFace feature-extraction request"
        );

        let response = self
            .client
            .post(&url)
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("HuggingFace HTTP request failed: {e}"),
                source: Some(Box::new(e)),
            })?;

        let status = response.status();
        if !status.is_success() {
            let body_text = response.text().await.unwrap_or_default();
            return Err(MemoryError::EmbeddingError {
                message: format!(
                    "HuggingFace API returned HTTP {}: {}",
                    status.as_u16(),
                    body_text
                ),
                source: None,
            });
        }

        let resp: serde_json::Value = response
            .json()
            .await
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!(
                    "Failed to parse HuggingFace response: {e}"
                ),
                source: Some(Box::new(e)),
            })?;

        Ok(resp)
    }
}

/// Parse a single embedding from a HuggingFace response value.
///
/// Handles multiple response formats:
/// - `[f64, ...]` — direct embedding vector (sentence-transformers)
/// - `[[f64, ...]]` — single embedding in array wrapper
/// - `[[[f64, ...]]]` — token-level embeddings (BERT-like), mean pooled
fn parse_single_embedding(value: &serde_json::Value) -> Result<Vec<f32>> {
    if let Some(arr) = value.as_array() {
        if arr.is_empty() {
            return Err(MemoryError::EmbeddingError {
                message: "HuggingFace returned empty embedding".to_string(),
                source: None,
            });
        }

        // Case 1: Direct float vector [f64, f64, ...]
        if arr[0].is_f64() || arr[0].is_i64() {
            return Ok(arr
                .iter()
                .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                .collect());
        }

        // Case 2: Nested array [[f64, ...]] or [[[f64, ...]]]
        if let Some(inner) = arr[0].as_array() {
            if inner.is_empty() {
                return Err(MemoryError::EmbeddingError {
                    message: "HuggingFace returned empty inner embedding"
                        .to_string(),
                    source: None,
                });
            }

            // [[f64, ...]] — take the first (sentence embedding)
            if inner[0].is_f64() || inner[0].is_i64() {
                return Ok(inner
                    .iter()
                    .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                    .collect());
            }

            // [[[f64, ...]]] — token-level embeddings, mean pool
            if let Some(token_arr) = inner[0].as_array() {
                if !token_arr.is_empty()
                    && (token_arr[0].is_f64() || token_arr[0].is_i64())
                {
                    return mean_pool_tokens(inner);
                }
            }
        }
    }

    Err(MemoryError::EmbeddingError {
        message: "Unexpected HuggingFace response format".to_string(),
        source: None,
    })
}

/// Mean pool token-level embeddings: [[f64, ...], [f64, ...], ...] -> [f32]
fn mean_pool_tokens(
    tokens: &[serde_json::Value],
) -> Result<Vec<f32>> {
    let num_tokens = tokens.len();
    if num_tokens == 0 {
        return Err(MemoryError::EmbeddingError {
            message: "No tokens to pool".to_string(),
            source: None,
        });
    }

    let first_token = tokens[0]
        .as_array()
        .ok_or_else(|| MemoryError::EmbeddingError {
            message: "Invalid token embedding format".to_string(),
            source: None,
        })?;
    let dim = first_token.len();
    let mut result = vec![0.0f32; dim];

    for token in tokens {
        let values = token
            .as_array()
            .ok_or_else(|| MemoryError::EmbeddingError {
                message: "Invalid token embedding format".to_string(),
                source: None,
            })?;
        for (i, v) in values.iter().enumerate() {
            if i < dim {
                result[i] += v.as_f64().unwrap_or(0.0) as f32;
            }
        }
    }

    let scale = 1.0 / num_tokens as f32;
    for v in &mut result {
        *v *= scale;
    }

    Ok(result)
}

#[async_trait]
impl Embedder for HuggingFaceEmbedder {
    async fn embed(
        &self,
        text: &str,
        _action: Option<MemoryAction>,
    ) -> Result<Vec<f32>> {
        // HuggingFace does not distinguish document/query actions
        let resp = self.call_api(json!(text)).await?;
        parse_single_embedding(&resp)
    }

    async fn embed_batch(
        &self,
        texts: &[&str],
        _action: Option<MemoryAction>,
    ) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if texts.len() == 1 {
            let vec = self.embed(texts[0], _action).await?;
            return Ok(vec![vec]);
        }

        let inputs: Vec<&str> = texts.to_vec();
        let resp = self.call_api(json!(inputs)).await?;

        // Response for batch: [[embedding1], [embedding2], ...]
        let arr = resp.as_array().ok_or_else(|| {
            MemoryError::EmbeddingError {
                message: "HuggingFace batch response is not an array"
                    .to_string(),
                source: None,
            }
        })?;

        let mut results = Vec::with_capacity(arr.len());
        for item in arr {
            results.push(parse_single_embedding(item)?);
        }

        Ok(results)
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn model(&self) -> &str {
        &self.model
    }
}

/// Register the HuggingFace embedding provider into the factory.
pub fn register_huggingface_embedding_provider(
    factory: &crate::embedding::EmbedderFactory,
) {
    factory.register("huggingface-embedding", |config: &EmbedderConfig| {
        Ok(Box::new(HuggingFaceEmbedder::new(config)?))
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
    fn test_new_valid_config() {
        let config = EmbedderConfig {
            provider: "huggingface-embedding".to_string(),
            model: "sentence-transformers/all-MiniLM-L6-v2".to_string(),
            api_key: Some("hf_test_key".to_string()),
            embedding_dims: Some(384),
            ..Default::default()
        };
        let embedder = HuggingFaceEmbedder::new(&config).unwrap();
        assert_eq!(
            embedder.model(),
            "sentence-transformers/all-MiniLM-L6-v2"
        );
        assert_eq!(embedder.dimensions(), 384);
    }

    #[test]
    fn test_new_missing_api_key() {
        let config = EmbedderConfig {
            provider: "huggingface-embedding".to_string(),
            model: "m".to_string(),
            api_key: None,
            ..Default::default()
        };
        assert!(HuggingFaceEmbedder::new(&config).is_err());
    }

    #[test]
    fn test_new_default_model() {
        let config = EmbedderConfig {
            provider: "huggingface-embedding".to_string(),
            model: String::new(),
            api_key: Some("key".to_string()),
            ..Default::default()
        };
        let embedder = HuggingFaceEmbedder::new(&config).unwrap();
        assert_eq!(embedder.model(), DEFAULT_MODEL);
    }

    #[test]
    fn test_feature_extraction_url() {
        let config = EmbedderConfig {
            provider: "huggingface-embedding".to_string(),
            model: "sentence-transformers/all-MiniLM-L6-v2".to_string(),
            api_key: Some("key".to_string()),
            ..Default::default()
        };
        let embedder = HuggingFaceEmbedder::new(&config).unwrap();
        let url = embedder.feature_extraction_url();
        assert_eq!(
            url,
            "https://api-inference.huggingface.co/pipeline/\
             feature-extraction/sentence-transformers/all-MiniLM-L6-v2"
        );
    }

    #[test]
    fn test_custom_base_url() {
        let config = EmbedderConfig {
            provider: "huggingface-embedding".to_string(),
            model: "m".to_string(),
            api_key: Some("key".to_string()),
            base_url: Some("http://localhost:8080".to_string()),
            ..Default::default()
        };
        let embedder = HuggingFaceEmbedder::new(&config).unwrap();
        assert_eq!(embedder.base_url, "http://localhost:8080");
    }

    #[test]
    fn test_wait_for_model_default() {
        let config = EmbedderConfig {
            provider: "huggingface-embedding".to_string(),
            model: "m".to_string(),
            api_key: Some("key".to_string()),
            ..Default::default()
        };
        let embedder = HuggingFaceEmbedder::new(&config).unwrap();
        assert!(embedder.wait_for_model);
    }

    #[test]
    fn test_wait_for_model_false() {
        let mut extra = HashMap::new();
        extra.insert("wait_for_model".into(), json!(false));
        let config = EmbedderConfig {
            provider: "huggingface-embedding".to_string(),
            model: "m".to_string(),
            api_key: Some("key".to_string()),
            extra,
            ..Default::default()
        };
        let embedder = HuggingFaceEmbedder::new(&config).unwrap();
        assert!(!embedder.wait_for_model);
    }

    // -- Response parsing tests --

    #[test]
    fn test_parse_direct_float_vector() {
        let value = json!([0.1, 0.2, 0.3, 0.4]);
        let result = parse_single_embedding(&value).unwrap();
        assert_eq!(result.len(), 4);
        assert!((result[0] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn test_parse_nested_single_embedding() {
        // [[f64, ...]] format
        let value = json!([[0.1, 0.2, 0.3]]);
        let result = parse_single_embedding(&value).unwrap();
        assert_eq!(result.len(), 3);
    }

    #[test]
    fn test_parse_token_level_mean_pool() {
        // [[[f64, ...]]] — token-level, should mean pool
        let value = json!([[[1.0, 2.0], [3.0, 4.0]]]);
        let result = parse_single_embedding(&value).unwrap();
        assert_eq!(result.len(), 2);
        // Mean of [1,3] = 2.0, mean of [2,4] = 3.0
        assert!((result[0] - 2.0).abs() < 1e-6);
        assert!((result[1] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_parse_empty_array() {
        let value = json!([]);
        assert!(parse_single_embedding(&value).is_err());
    }

    #[test]
    fn test_parse_unexpected_format() {
        let value = json!({"error": "something"});
        assert!(parse_single_embedding(&value).is_err());
    }

    #[test]
    fn test_mean_pool_tokens_single() {
        let tokens = vec![json!([1.0, 2.0, 3.0])];
        let result = mean_pool_tokens(&tokens).unwrap();
        assert_eq!(result, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_mean_pool_tokens_multiple() {
        let tokens = vec![
            json!([2.0, 4.0]),
            json!([4.0, 8.0]),
            json!([6.0, 0.0]),
        ];
        let result = mean_pool_tokens(&tokens).unwrap();
        assert_eq!(result.len(), 2);
        assert!((result[0] - 4.0).abs() < 1e-6); // (2+4+6)/3
        assert!((result[1] - 4.0).abs() < 1e-6); // (4+8+0)/3
    }

    #[test]
    fn test_factory_registration() {
        let factory = crate::embedding::EmbedderFactory::new();
        register_huggingface_embedding_provider(&factory);
        let providers = factory.available_providers();
        assert!(providers.contains(&"huggingface-embedding".to_string()));
    }

    #[tokio::test]
    async fn test_embed_batch_empty() {
        let config = EmbedderConfig {
            provider: "huggingface-embedding".to_string(),
            model: "m".to_string(),
            api_key: Some("key".to_string()),
            base_url: Some("http://127.0.0.1:1".to_string()),
            embedding_dims: Some(4),
            extra: HashMap::new(),
        };
        let embedder = HuggingFaceEmbedder::new(&config).unwrap();
        let result = embedder.embed_batch(&[], None).await.unwrap();
        assert!(result.is_empty());
    }

    // Integration test — requires a valid HuggingFace API token
    #[tokio::test]
    #[ignore]
    async fn test_huggingface_embed_integration() {
        let api_key = std::env::var("HUGGINGFACE_API_KEY")
            .expect("HUGGINGFACE_API_KEY required");
        let config = EmbedderConfig {
            provider: "huggingface-embedding".to_string(),
            model: "sentence-transformers/all-MiniLM-L6-v2".to_string(),
            api_key: Some(api_key),
            embedding_dims: Some(384),
            ..Default::default()
        };
        let embedder = HuggingFaceEmbedder::new(&config).unwrap();

        let vec = embedder.embed("Hello world", None).await.unwrap();
        assert_eq!(vec.len(), 384);
    }

    #[tokio::test]
    #[ignore]
    async fn test_huggingface_batch_embed_integration() {
        let api_key = std::env::var("HUGGINGFACE_API_KEY")
            .expect("HUGGINGFACE_API_KEY required");
        let config = EmbedderConfig {
            provider: "huggingface-embedding".to_string(),
            model: "sentence-transformers/all-MiniLM-L6-v2".to_string(),
            api_key: Some(api_key),
            embedding_dims: Some(384),
            ..Default::default()
        };
        let embedder = HuggingFaceEmbedder::new(&config).unwrap();

        let texts = vec!["Hello", "World"];
        let results = embedder.embed_batch(&texts, None).await.unwrap();
        assert_eq!(results.len(), 2);
        for v in &results {
            assert_eq!(v.len(), 384);
        }
    }
}
