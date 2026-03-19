//! Google Gemini Embedding provider.
//!
//! Uses the `embedContent` and `batchEmbedContents` REST API with an API key
//! passed as a query parameter.

use async_trait::async_trait;
use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{Embedder, EmbedderConfig, MemoryAction};
use serde_json::json;
use std::time::Duration;
use tracing::debug;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com";
const DEFAULT_MODEL: &str = "text-embedding-004";
const DEFAULT_DIMS: usize = 768;
const DEFAULT_TIMEOUT_SECS: u64 = 30;

// ---------------------------------------------------------------------------
// GeminiEmbedder
// ---------------------------------------------------------------------------

/// Embedder backed by the Google Gemini `embedContent` API.
pub struct GeminiEmbedder {
    client: reqwest::Client,
    model: String,
    api_key: String,
    base_url: String,
    dims: usize,
}

impl GeminiEmbedder {
    /// Create a new Gemini embedder from the given config.
    ///
    /// Required config fields:
    /// - `api_key`: Google API key
    /// - `model`: model name (default `text-embedding-004`)
    /// - `embedding_dims`: output dimensionality (default 768)
    pub fn new(config: &EmbedderConfig) -> Result<Self> {
        let api_key =
            config.api_key.clone().ok_or_else(|| MemoryError::ConfigError {
                message: "Gemini embedding requires an API key".to_string(),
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
        })
    }

    /// Map a `MemoryAction` to a Gemini `taskType` string.
    fn task_type(action: Option<MemoryAction>) -> &'static str {
        match action {
            Some(MemoryAction::Search) => "RETRIEVAL_QUERY",
            // Add and Update both produce document embeddings
            _ => "RETRIEVAL_DOCUMENT",
        }
    }
}

#[async_trait]
impl Embedder for GeminiEmbedder {
    async fn embed(
        &self,
        text: &str,
        action: Option<MemoryAction>,
    ) -> Result<Vec<f32>> {
        let url = format!(
            "{}/v1beta/models/{}:embedContent?key={}",
            self.base_url, self.model, self.api_key
        );

        let body = json!({
            "model": format!("models/{}", self.model),
            "content": { "parts": [{ "text": text }] },
            "taskType": Self::task_type(action),
            "outputDimensionality": self.dims,
        });

        debug!(
            model = %self.model,
            task_type = Self::task_type(action),
            "Sending Gemini embedContent request"
        );

        let response = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("Gemini HTTP request failed: {e}"),
                source: Some(Box::new(e)),
            })?;

        let status = response.status();
        if !status.is_success() {
            let body_text = response.text().await.unwrap_or_default();
            return Err(MemoryError::EmbeddingError {
                message: format!(
                    "Gemini API returned HTTP {}: {}",
                    status.as_u16(),
                    body_text
                ),
                source: None,
            });
        }

        let resp: serde_json::Value =
            response.json().await.map_err(|e| MemoryError::EmbeddingError {
                message: format!("Failed to parse Gemini response: {e}"),
                source: Some(Box::new(e)),
            })?;

        // Response shape: { "embedding": { "values": [f64, ...] } }
        let values = resp
            .get("embedding")
            .and_then(|e| e.get("values"))
            .and_then(|v| v.as_array())
            .ok_or_else(|| MemoryError::EmbeddingError {
                message: "Gemini response missing embedding.values".to_string(),
                source: None,
            })?;

        let embedding: Vec<f32> = values
            .iter()
            .map(|v| v.as_f64().unwrap_or(0.0) as f32)
            .collect();

        Ok(embedding)
    }

    async fn embed_batch(
        &self,
        texts: &[&str],
        action: Option<MemoryAction>,
    ) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if texts.len() == 1 {
            let vec = self.embed(texts[0], action).await?;
            return Ok(vec![vec]);
        }

        let url = format!(
            "{}/v1beta/models/{}:batchEmbedContents?key={}",
            self.base_url, self.model, self.api_key
        );

        let task_type = Self::task_type(action);
        let requests: Vec<serde_json::Value> = texts
            .iter()
            .map(|text| {
                json!({
                    "model": format!("models/{}", self.model),
                    "content": { "parts": [{ "text": *text }] },
                    "taskType": task_type,
                    "outputDimensionality": self.dims,
                })
            })
            .collect();

        let body = json!({ "requests": requests });

        debug!(
            model = %self.model,
            batch_size = texts.len(),
            "Sending Gemini batchEmbedContents request"
        );

        let response = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("Gemini batch HTTP request failed: {e}"),
                source: Some(Box::new(e)),
            })?;

        let status = response.status();
        if !status.is_success() {
            let body_text = response.text().await.unwrap_or_default();
            return Err(MemoryError::EmbeddingError {
                message: format!(
                    "Gemini batch API returned HTTP {}: {}",
                    status.as_u16(),
                    body_text
                ),
                source: None,
            });
        }

        let resp: serde_json::Value =
            response.json().await.map_err(|e| MemoryError::EmbeddingError {
                message: format!("Failed to parse Gemini batch response: {e}"),
                source: Some(Box::new(e)),
            })?;

        // Response shape: { "embeddings": [ { "values": [...] }, ... ] }
        let embeddings_arr = resp
            .get("embeddings")
            .and_then(|e| e.as_array())
            .ok_or_else(|| MemoryError::EmbeddingError {
                message: "Gemini batch response missing embeddings array"
                    .to_string(),
                source: None,
            })?;

        let mut results = Vec::with_capacity(embeddings_arr.len());
        for emb in embeddings_arr {
            let values = emb
                .get("values")
                .and_then(|v| v.as_array())
                .ok_or_else(|| MemoryError::EmbeddingError {
                    message: "Gemini batch response missing values in embedding"
                        .to_string(),
                    source: None,
                })?;
            let vec: Vec<f32> = values
                .iter()
                .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                .collect();
            results.push(vec);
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

/// Register the Gemini embedding provider into the factory.
pub fn register_gemini_embedding_provider(
    factory: &crate::embedding::EmbedderFactory,
) {
    factory.register("gemini-embedding", |config: &EmbedderConfig| {
        Ok(Box::new(GeminiEmbedder::new(config)?))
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
            provider: "gemini-embedding".to_string(),
            model: "text-embedding-004".to_string(),
            api_key: Some("test-key".to_string()),
            embedding_dims: Some(768),
            ..Default::default()
        };
        let embedder = GeminiEmbedder::new(&config).unwrap();
        assert_eq!(embedder.model(), "text-embedding-004");
        assert_eq!(embedder.dimensions(), 768);
    }

    #[test]
    fn test_new_missing_api_key() {
        let config = EmbedderConfig {
            provider: "gemini-embedding".to_string(),
            model: "text-embedding-004".to_string(),
            api_key: None,
            ..Default::default()
        };
        let result = GeminiEmbedder::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_new_default_model() {
        let config = EmbedderConfig {
            provider: "gemini-embedding".to_string(),
            model: String::new(),
            api_key: Some("key".to_string()),
            ..Default::default()
        };
        let embedder = GeminiEmbedder::new(&config).unwrap();
        assert_eq!(embedder.model(), DEFAULT_MODEL);
    }

    #[test]
    fn test_new_default_dims() {
        let config = EmbedderConfig {
            provider: "gemini-embedding".to_string(),
            model: "text-embedding-004".to_string(),
            api_key: Some("key".to_string()),
            embedding_dims: None,
            ..Default::default()
        };
        let embedder = GeminiEmbedder::new(&config).unwrap();
        assert_eq!(embedder.dimensions(), DEFAULT_DIMS);
    }

    #[test]
    fn test_new_custom_base_url() {
        let config = EmbedderConfig {
            provider: "gemini-embedding".to_string(),
            model: "m".to_string(),
            api_key: Some("key".to_string()),
            base_url: Some("http://localhost:8080".to_string()),
            ..Default::default()
        };
        let embedder = GeminiEmbedder::new(&config).unwrap();
        assert_eq!(embedder.base_url, "http://localhost:8080");
    }

    #[test]
    fn test_task_type_mapping() {
        assert_eq!(GeminiEmbedder::task_type(None), "RETRIEVAL_DOCUMENT");
        assert_eq!(
            GeminiEmbedder::task_type(Some(MemoryAction::Add)),
            "RETRIEVAL_DOCUMENT"
        );
        assert_eq!(
            GeminiEmbedder::task_type(Some(MemoryAction::Update)),
            "RETRIEVAL_DOCUMENT"
        );
        assert_eq!(
            GeminiEmbedder::task_type(Some(MemoryAction::Search)),
            "RETRIEVAL_QUERY"
        );
    }

    #[test]
    fn test_factory_registration() {
        let factory = crate::embedding::EmbedderFactory::new();
        register_gemini_embedding_provider(&factory);
        let providers = factory.available_providers();
        assert!(providers.contains(&"gemini-embedding".to_string()));
    }

    #[tokio::test]
    async fn test_embed_batch_empty() {
        let config = EmbedderConfig {
            provider: "gemini-embedding".to_string(),
            model: "m".to_string(),
            api_key: Some("key".to_string()),
            base_url: Some("http://127.0.0.1:1".to_string()),
            embedding_dims: Some(4),
            extra: HashMap::new(),
        };
        let embedder = GeminiEmbedder::new(&config).unwrap();
        let result = embedder.embed_batch(&[], None).await.unwrap();
        assert!(result.is_empty());
    }

    // Integration test — requires a valid API key
    #[tokio::test]
    #[ignore]
    async fn test_gemini_embed_integration() {
        let api_key =
            std::env::var("GEMINI_API_KEY").expect("GEMINI_API_KEY required");
        let config = EmbedderConfig {
            provider: "gemini-embedding".to_string(),
            model: "text-embedding-004".to_string(),
            api_key: Some(api_key),
            embedding_dims: Some(768),
            ..Default::default()
        };
        let embedder = GeminiEmbedder::new(&config).unwrap();

        let vec = embedder
            .embed("Hello world", Some(MemoryAction::Add))
            .await
            .unwrap();
        assert_eq!(vec.len(), 768);

        let query_vec = embedder
            .embed("Hello world", Some(MemoryAction::Search))
            .await
            .unwrap();
        assert_eq!(query_vec.len(), 768);
    }

    #[tokio::test]
    #[ignore]
    async fn test_gemini_batch_embed_integration() {
        let api_key =
            std::env::var("GEMINI_API_KEY").expect("GEMINI_API_KEY required");
        let config = EmbedderConfig {
            provider: "gemini-embedding".to_string(),
            model: "text-embedding-004".to_string(),
            api_key: Some(api_key),
            embedding_dims: Some(768),
            ..Default::default()
        };
        let embedder = GeminiEmbedder::new(&config).unwrap();

        let texts = vec!["Hello", "World", "Test"];
        let results = embedder
            .embed_batch(&texts, Some(MemoryAction::Add))
            .await
            .unwrap();
        assert_eq!(results.len(), 3);
        for v in &results {
            assert_eq!(v.len(), 768);
        }
    }
}
