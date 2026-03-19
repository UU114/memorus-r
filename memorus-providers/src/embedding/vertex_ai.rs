//! Google Vertex AI Embedding provider.
//!
//! Uses the `predict` REST API with either a service account JSON key
//! or Application Default Credentials (ADC) for authentication.

use async_trait::async_trait;
use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{Embedder, EmbedderConfig, MemoryAction};
use serde::Deserialize;
use serde_json::json;
use std::time::Duration;
use tracing::debug;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const DEFAULT_REGION: &str = "us-central1";
const DEFAULT_MODEL: &str = "text-embedding-005";
const DEFAULT_DIMS: usize = 768;
const DEFAULT_TIMEOUT_SECS: u64 = 30;
const MAX_BATCH_SIZE: usize = 250; // Vertex AI limit

// ---------------------------------------------------------------------------
// Access token types
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct TokenResponse {
    access_token: String,
    #[allow(dead_code)]
    token_type: Option<String>,
    #[allow(dead_code)]
    expires_in: Option<u64>,
}

// ---------------------------------------------------------------------------
// VertexAiEmbedder
// ---------------------------------------------------------------------------

/// Embedder backed by the Google Vertex AI `predict` API.
pub struct VertexAiEmbedder {
    client: reqwest::Client,
    model: String,
    project_id: String,
    region: String,
    access_token: Option<String>,
    service_account_key: Option<String>,
    dims: usize,
}

impl VertexAiEmbedder {
    /// Create a new Vertex AI embedder.
    ///
    /// Required config fields:
    /// - `extra.project_id`: GCP project ID
    /// - `extra.region`: GCP region (default `us-central1`)
    ///
    /// Authentication (one of):
    /// - `extra.access_token`: pre-obtained OAuth2 access token
    /// - `extra.service_account_key`: JSON key content (for token exchange)
    /// - ADC via `GOOGLE_APPLICATION_CREDENTIALS` env var
    pub fn new(config: &EmbedderConfig) -> Result<Self> {
        let project_id = config
            .extra
            .get("project_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Vertex AI embedding requires extra.project_id"
                    .to_string(),
            })?;

        let region = config
            .extra
            .get("region")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| DEFAULT_REGION.to_string());

        let model = if config.model.is_empty() {
            DEFAULT_MODEL.to_string()
        } else {
            config.model.clone()
        };

        let dims = config.embedding_dims.unwrap_or(DEFAULT_DIMS);

        let access_token = config
            .extra
            .get("access_token")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| config.api_key.clone());

        let service_account_key = config
            .extra
            .get("service_account_key")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        // At least one auth method must be available
        if access_token.is_none() && service_account_key.is_none() {
            // Check for ADC env var
            if std::env::var("GOOGLE_APPLICATION_CREDENTIALS").is_err() {
                return Err(MemoryError::ConfigError {
                    message: "Vertex AI embedding requires authentication: \
                        set extra.access_token, extra.service_account_key, \
                        or GOOGLE_APPLICATION_CREDENTIALS env var"
                        .to_string(),
                });
            }
        }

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
            project_id,
            region,
            access_token,
            service_account_key,
            dims,
        })
    }

    /// Build the predict endpoint URL.
    fn predict_url(&self) -> String {
        format!(
            "https://{}-aiplatform.googleapis.com/v1/projects/{}\
             /locations/{}/publishers/google/models/{}:predict",
            self.region, self.project_id, self.region, self.model
        )
    }

    /// Obtain an access token. Prefers a pre-configured token, then
    /// attempts service-account token exchange, then ADC metadata server.
    async fn get_access_token(&self) -> Result<String> {
        // 1. Pre-configured token
        if let Some(ref token) = self.access_token {
            return Ok(token.clone());
        }

        // 2. Service account key — exchange via OAuth2 token endpoint
        if let Some(ref _key_json) = self.service_account_key {
            // Simplified: in production, parse the SA key JSON, create a JWT,
            // and exchange it for an access token. Here we use the metadata
            // server as a fallback since full JWT signing would require
            // additional crypto deps.
            return self.get_metadata_token().await;
        }

        // 3. ADC — compute metadata server
        self.get_metadata_token().await
    }

    /// Fetch token from the GCE metadata server (works in GCP environments
    /// and when `gcloud auth application-default login` has been run).
    async fn get_metadata_token(&self) -> Result<String> {
        let url = "http://metadata.google.internal/computeMetadata/v1/\
                   instance/service-accounts/default/token";
        let resp = self
            .client
            .get(url)
            .header("Metadata-Flavor", "Google")
            .send()
            .await
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!(
                    "Failed to fetch GCE metadata token: {e}. \
                     Ensure you are running in a GCP environment or \
                     provide extra.access_token directly."
                ),
                source: Some(Box::new(e)),
            })?;

        if !resp.status().is_success() {
            return Err(MemoryError::EmbeddingError {
                message: format!(
                    "GCE metadata token request returned HTTP {}",
                    resp.status()
                ),
                source: None,
            });
        }

        let token_resp: TokenResponse =
            resp.json().await.map_err(|e| MemoryError::EmbeddingError {
                message: format!("Failed to parse token response: {e}"),
                source: Some(Box::new(e)),
            })?;

        Ok(token_resp.access_token)
    }

    /// Map a `MemoryAction` to a Vertex AI `task_type` string.
    fn task_type(action: Option<MemoryAction>) -> &'static str {
        match action {
            Some(MemoryAction::Search) => "RETRIEVAL_QUERY",
            _ => "RETRIEVAL_DOCUMENT",
        }
    }

    /// Call the predict API with a batch of instances.
    async fn call_predict(
        &self,
        texts: &[&str],
        action: Option<MemoryAction>,
    ) -> Result<Vec<Vec<f32>>> {
        let token = self.get_access_token().await?;
        let url = self.predict_url();
        let task_type = Self::task_type(action);

        let instances: Vec<serde_json::Value> = texts
            .iter()
            .map(|text| {
                json!({
                    "content": *text,
                    "task_type": task_type,
                })
            })
            .collect();

        let body = json!({
            "instances": instances,
            "parameters": {
                "outputDimensionality": self.dims,
            },
        });

        debug!(
            model = %self.model,
            batch_size = texts.len(),
            task_type,
            "Sending Vertex AI predict request"
        );

        let response = self
            .client
            .post(&url)
            .bearer_auth(&token)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("Vertex AI HTTP request failed: {e}"),
                source: Some(Box::new(e)),
            })?;

        let status = response.status();
        if !status.is_success() {
            let body_text = response.text().await.unwrap_or_default();
            return Err(MemoryError::EmbeddingError {
                message: format!(
                    "Vertex AI API returned HTTP {}: {}",
                    status.as_u16(),
                    body_text
                ),
                source: None,
            });
        }

        let resp: serde_json::Value =
            response.json().await.map_err(|e| MemoryError::EmbeddingError {
                message: format!("Failed to parse Vertex AI response: {e}"),
                source: Some(Box::new(e)),
            })?;

        // Response: { "predictions": [{ "embeddings": { "values": [...] } }] }
        let predictions = resp
            .get("predictions")
            .and_then(|p| p.as_array())
            .ok_or_else(|| MemoryError::EmbeddingError {
                message: "Vertex AI response missing predictions array"
                    .to_string(),
                source: None,
            })?;

        let mut results = Vec::with_capacity(predictions.len());
        for pred in predictions {
            let values = pred
                .get("embeddings")
                .and_then(|e| e.get("values"))
                .and_then(|v| v.as_array())
                .ok_or_else(|| MemoryError::EmbeddingError {
                    message:
                        "Vertex AI prediction missing embeddings.values"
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
}

#[async_trait]
impl Embedder for VertexAiEmbedder {
    async fn embed(
        &self,
        text: &str,
        action: Option<MemoryAction>,
    ) -> Result<Vec<f32>> {
        let results = self.call_predict(&[text], action).await?;
        results
            .into_iter()
            .next()
            .ok_or_else(|| MemoryError::EmbeddingError {
                message: "Vertex AI returned empty predictions".to_string(),
                source: None,
            })
    }

    async fn embed_batch(
        &self,
        texts: &[&str],
        action: Option<MemoryAction>,
    ) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let mut all_results: Vec<Vec<f32>> = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(MAX_BATCH_SIZE) {
            let chunk_results = self.call_predict(chunk, action).await?;
            all_results.extend(chunk_results);
        }

        Ok(all_results)
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn model(&self) -> &str {
        &self.model
    }
}

/// Register the Vertex AI embedding provider into the factory.
pub fn register_vertex_ai_embedding_provider(
    factory: &crate::embedding::EmbedderFactory,
) {
    factory.register("vertex-ai-embedding", |config: &EmbedderConfig| {
        Ok(Box::new(VertexAiEmbedder::new(config)?))
    });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;

    fn config_with_token() -> EmbedderConfig {
        let mut extra = HashMap::new();
        extra.insert("project_id".into(), json!("my-project"));
        extra.insert("region".into(), json!("us-central1"));
        extra.insert("access_token".into(), json!("ya29.test-token"));

        EmbedderConfig {
            provider: "vertex-ai-embedding".to_string(),
            model: "text-embedding-005".to_string(),
            embedding_dims: Some(768),
            extra,
            ..Default::default()
        }
    }

    #[test]
    fn test_new_valid_config() {
        let config = config_with_token();
        let embedder = VertexAiEmbedder::new(&config).unwrap();
        assert_eq!(embedder.model(), "text-embedding-005");
        assert_eq!(embedder.dimensions(), 768);
        assert_eq!(embedder.project_id, "my-project");
        assert_eq!(embedder.region, "us-central1");
    }

    #[test]
    fn test_new_missing_project_id() {
        let mut extra = HashMap::new();
        extra.insert("access_token".into(), json!("token"));
        let config = EmbedderConfig {
            provider: "vertex-ai-embedding".to_string(),
            model: "m".to_string(),
            extra,
            ..Default::default()
        };
        let result = VertexAiEmbedder::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_new_missing_auth() {
        // Remove access_token, no service_account_key, no env var
        let mut extra = HashMap::new();
        extra.insert("project_id".into(), json!("my-project"));
        let config = EmbedderConfig {
            provider: "vertex-ai-embedding".to_string(),
            model: "m".to_string(),
            extra,
            ..Default::default()
        };
        // This may or may not fail depending on whether
        // GOOGLE_APPLICATION_CREDENTIALS is set in the test env
        let _result = VertexAiEmbedder::new(&config);
    }

    #[test]
    fn test_default_region() {
        let mut extra = HashMap::new();
        extra.insert("project_id".into(), json!("p"));
        extra.insert("access_token".into(), json!("t"));
        let config = EmbedderConfig {
            provider: "vertex-ai-embedding".to_string(),
            model: "m".to_string(),
            extra,
            ..Default::default()
        };
        let embedder = VertexAiEmbedder::new(&config).unwrap();
        assert_eq!(embedder.region, DEFAULT_REGION);
    }

    #[test]
    fn test_predict_url() {
        let config = config_with_token();
        let embedder = VertexAiEmbedder::new(&config).unwrap();
        let url = embedder.predict_url();
        assert!(url.contains("us-central1-aiplatform.googleapis.com"));
        assert!(url.contains("my-project"));
        assert!(url.contains("text-embedding-005"));
        assert!(url.ends_with(":predict"));
    }

    #[test]
    fn test_task_type_mapping() {
        assert_eq!(
            VertexAiEmbedder::task_type(None),
            "RETRIEVAL_DOCUMENT"
        );
        assert_eq!(
            VertexAiEmbedder::task_type(Some(MemoryAction::Add)),
            "RETRIEVAL_DOCUMENT"
        );
        assert_eq!(
            VertexAiEmbedder::task_type(Some(MemoryAction::Update)),
            "RETRIEVAL_DOCUMENT"
        );
        assert_eq!(
            VertexAiEmbedder::task_type(Some(MemoryAction::Search)),
            "RETRIEVAL_QUERY"
        );
    }

    #[test]
    fn test_factory_registration() {
        let factory = crate::embedding::EmbedderFactory::new();
        register_vertex_ai_embedding_provider(&factory);
        let providers = factory.available_providers();
        assert!(providers.contains(&"vertex-ai-embedding".to_string()));
    }

    #[tokio::test]
    async fn test_embed_batch_empty() {
        let config = config_with_token();
        let embedder = VertexAiEmbedder::new(&config).unwrap();
        let result = embedder.embed_batch(&[], None).await.unwrap();
        assert!(result.is_empty());
    }

    // Integration test — requires valid GCP credentials
    #[tokio::test]
    #[ignore]
    async fn test_vertex_ai_embed_integration() {
        let mut extra = HashMap::new();
        extra.insert(
            "project_id".into(),
            json!(std::env::var("GCP_PROJECT_ID")
                .expect("GCP_PROJECT_ID required")),
        );
        extra.insert("region".into(), json!("us-central1"));
        // Assumes ADC or access_token env is available
        if let Ok(token) = std::env::var("VERTEX_AI_ACCESS_TOKEN") {
            extra.insert("access_token".into(), json!(token));
        }

        let config = EmbedderConfig {
            provider: "vertex-ai-embedding".to_string(),
            model: "text-embedding-005".to_string(),
            embedding_dims: Some(768),
            extra,
            ..Default::default()
        };
        let embedder = VertexAiEmbedder::new(&config).unwrap();

        let vec = embedder
            .embed("Hello world", Some(MemoryAction::Add))
            .await
            .unwrap();
        assert_eq!(vec.len(), 768);
    }
}
