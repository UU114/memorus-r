//! OpenAI-compatible embedding provider.
//!
//! Supports OpenAI, Azure OpenAI, Together.ai, LMStudio, and Ollama endpoints
//! via a unified HTTP-based embedding interface.

use async_trait::async_trait;
use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{Embedder, EmbedderConfig, MemoryAction};
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tracing::{debug, warn};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const DEFAULT_MAX_BATCH_SIZE: usize = 2048;
const DEFAULT_TIMEOUT_SECS: u64 = 30;

/// Default base URLs for supported providers.
pub const OPENAI_BASE_URL: &str = "https://api.openai.com/v1";
pub const TOGETHER_BASE_URL: &str = "https://api.together.xyz/v1";
pub const LMSTUDIO_BASE_URL: &str = "http://localhost:1234/v1";
pub const OLLAMA_BASE_URL: &str = "http://localhost:11434/v1";

// ---------------------------------------------------------------------------
// Request / Response types
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
struct EmbeddingRequest<'a> {
    model: &'a str,
    input: Vec<&'a str>,
    encoding_format: &'a str,
}

#[derive(Debug, Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingData>,
    #[allow(dead_code)]
    model: String,
    #[allow(dead_code)]
    usage: Option<EmbeddingUsage>,
}

#[derive(Debug, Deserialize)]
struct EmbeddingData {
    embedding: Vec<f32>,
    index: usize,
}

#[derive(Debug, Deserialize)]
struct EmbeddingUsage {
    #[allow(dead_code)]
    prompt_tokens: Option<u64>,
    #[allow(dead_code)]
    total_tokens: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ApiErrorResponse {
    error: Option<ApiErrorDetail>,
}

#[derive(Debug, Deserialize)]
struct ApiErrorDetail {
    message: Option<String>,
    #[serde(rename = "type")]
    #[allow(dead_code)]
    error_type: Option<String>,
}

// ---------------------------------------------------------------------------
// OpenAiCompatibleEmbedder
// ---------------------------------------------------------------------------

/// HTTP-based embedder supporting any OpenAI-compatible `/v1/embeddings` endpoint.
pub struct OpenAiCompatibleEmbedder {
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
    model: String,
    dimensions: AtomicUsize,
    max_batch_size: usize,
    is_azure: bool,
}

impl std::fmt::Debug for OpenAiCompatibleEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiCompatibleEmbedder")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("dimensions", &self.dimensions.load(Ordering::Relaxed))
            .field("max_batch_size", &self.max_batch_size)
            .field("is_azure", &self.is_azure)
            .finish()
    }
}

impl OpenAiCompatibleEmbedder {
    /// Create a new embedder from an EmbedderConfig.
    pub fn new(config: &EmbedderConfig) -> Result<Self> {
        let is_azure = config.provider == "azure-openai"
            || config
                .extra
                .get("is_azure")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);

        let base_url = config
            .base_url
            .clone()
            .unwrap_or_else(|| default_base_url(&config.provider));

        let model = config.model.clone();
        if model.is_empty() {
            return Err(MemoryError::ConfigError {
                message: "Embedding model name must not be empty".to_string(),
            });
        }

        let max_batch_size = config
            .extra
            .get("max_batch_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_MAX_BATCH_SIZE);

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

        let dims = config.embedding_dims.unwrap_or(0);

        Ok(Self {
            client,
            base_url,
            api_key: config.api_key.clone(),
            model,
            dimensions: AtomicUsize::new(dims),
            max_batch_size,
            is_azure,
        })
    }

    /// Build the full embedding endpoint URL.
    fn embedding_url(&self) -> String {
        if self.is_azure {
            // Azure: {base_url}/embeddings?api-version=2024-02-01
            format!("{}/embeddings?api-version=2024-02-01", self.base_url)
        } else {
            format!("{}/embeddings", self.base_url)
        }
    }

    /// Build request headers based on provider type.
    fn build_headers(&self) -> Result<HeaderMap> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));

        if let Some(ref key) = self.api_key {
            if self.is_azure {
                headers.insert(
                    "api-key",
                    HeaderValue::from_str(key).map_err(|e| MemoryError::ConfigError {
                        message: format!("Invalid API key header value: {e}"),
                    })?,
                );
            } else {
                headers.insert(
                    AUTHORIZATION,
                    HeaderValue::from_str(&format!("Bearer {key}")).map_err(|e| {
                        MemoryError::ConfigError {
                            message: format!("Invalid Authorization header value: {e}"),
                        }
                    })?,
                );
            }
        }

        Ok(headers)
    }

    /// Send a batch of texts to the embeddings API and return sorted results.
    async fn call_api(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let url = self.embedding_url();
        let headers = self.build_headers()?;

        let request_body = EmbeddingRequest {
            model: &self.model,
            input: texts.to_vec(),
            encoding_format: "float",
        };

        debug!(
            url = %url,
            model = %self.model,
            batch_size = texts.len(),
            "Sending embedding request"
        );

        let response = self
            .client
            .post(&url)
            .headers(headers)
            .json(&request_body)
            .send()
            .await
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("HTTP request failed: {e}"),
                source: Some(Box::new(e)),
            })?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            // Try to extract error message from JSON body
            let detail = serde_json::from_str::<ApiErrorResponse>(&body)
                .ok()
                .and_then(|r| r.error)
                .and_then(|e| e.message)
                .unwrap_or_else(|| body.clone());

            return Err(MemoryError::EmbeddingError {
                message: format!(
                    "API returned HTTP {}: {}",
                    status.as_u16(),
                    detail
                ),
                source: None,
            });
        }

        let body_bytes = response.bytes().await.map_err(|e| MemoryError::EmbeddingError {
            message: format!("Failed to read response body: {e}"),
            source: Some(Box::new(e)),
        })?;

        let embedding_response: EmbeddingResponse =
            serde_json::from_slice(&body_bytes).map_err(|e| MemoryError::SerializationError {
                message: format!("Failed to parse embedding response: {e}"),
                source: Box::new(e),
            })?;

        // Sort by index to guarantee ordering matches input order
        let mut data = embedding_response.data;
        data.sort_by_key(|d| d.index);

        if data.len() != texts.len() {
            warn!(
                expected = texts.len(),
                actual = data.len(),
                "Response embedding count does not match input count"
            );
        }

        // Cache dimensions from the first response if not already set
        if let Some(first) = data.first() {
            let dim = first.embedding.len();
            let current = self.dimensions.load(Ordering::Relaxed);
            if current == 0 && dim > 0 {
                self.dimensions.store(dim, Ordering::Relaxed);
                debug!(dimensions = dim, "Cached embedding dimensions from API response");
            }
        }

        Ok(data.into_iter().map(|d| d.embedding).collect())
    }
}

#[async_trait]
impl Embedder for OpenAiCompatibleEmbedder {
    async fn embed(&self, text: &str, _action: Option<MemoryAction>) -> Result<Vec<f32>> {
        let results = self.call_api(&[text]).await?;
        results
            .into_iter()
            .next()
            .ok_or_else(|| MemoryError::EmbeddingError {
                message: "API returned empty embedding data".to_string(),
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

        // Single text: delegate to embed()
        if texts.len() == 1 {
            let vec = self.embed(texts[0], action).await?;
            return Ok(vec![vec]);
        }

        // Split into chunks of max_batch_size
        let mut all_results: Vec<Vec<f32>> = Vec::with_capacity(texts.len());

        for chunk in texts.chunks(self.max_batch_size) {
            let chunk_results = self.call_api(chunk).await?;
            all_results.extend(chunk_results);
        }

        Ok(all_results)
    }

    fn dimensions(&self) -> usize {
        self.dimensions.load(Ordering::Relaxed)
    }

    fn model(&self) -> &str {
        &self.model
    }
}

// ---------------------------------------------------------------------------
// Provider defaults
// ---------------------------------------------------------------------------

/// Return the default base URL for a given provider name.
pub fn default_base_url(provider: &str) -> String {
    match provider {
        "openai" => OPENAI_BASE_URL.to_string(),
        "azure-openai" => {
            // Azure requires user-specified endpoint; return a placeholder
            "https://YOUR_RESOURCE.openai.azure.com/openai/deployments/YOUR_MODEL".to_string()
        }
        "together" => TOGETHER_BASE_URL.to_string(),
        "lmstudio" => LMSTUDIO_BASE_URL.to_string(),
        "ollama" => OLLAMA_BASE_URL.to_string(),
        _ => OPENAI_BASE_URL.to_string(),
    }
}

/// Register all OpenAI-compatible embedding providers into the factory.
pub fn register_openai_compatible_providers(factory: &crate::embedding::EmbedderFactory) {
    let providers = ["openai", "azure-openai", "together", "lmstudio", "ollama"];
    for name in providers {
        factory.register(name, |config: &EmbedderConfig| {
            Ok(Box::new(OpenAiCompatibleEmbedder::new(config)?))
        });
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;

    // ---- Unit tests (no HTTP) ----

    #[test]
    fn test_default_base_urls() {
        assert_eq!(default_base_url("openai"), "https://api.openai.com/v1");
        assert_eq!(default_base_url("together"), "https://api.together.xyz/v1");
        assert_eq!(default_base_url("lmstudio"), "http://localhost:1234/v1");
        assert_eq!(default_base_url("ollama"), "http://localhost:11434/v1");
        assert!(default_base_url("azure-openai").contains("openai.azure.com"));
    }

    #[test]
    fn test_new_with_valid_config() {
        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "text-embedding-3-small".to_string(),
            api_key: Some("sk-test".to_string()),
            base_url: None,
            embedding_dims: Some(1536),
            extra: HashMap::new(),
        };
        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        assert_eq!(embedder.model(), "text-embedding-3-small");
        assert_eq!(embedder.dimensions(), 1536);
        assert!(!embedder.is_azure);
        assert_eq!(embedder.base_url, "https://api.openai.com/v1");
    }

    #[test]
    fn test_new_with_custom_base_url() {
        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "custom-model".to_string(),
            api_key: None,
            base_url: Some("http://my-proxy:8080/v1".to_string()),
            embedding_dims: None,
            extra: HashMap::new(),
        };
        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        assert_eq!(embedder.base_url, "http://my-proxy:8080/v1");
        assert_eq!(embedder.dimensions(), 0); // not yet known
    }

    #[test]
    fn test_new_empty_model_error() {
        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "".to_string(),
            api_key: None,
            base_url: None,
            embedding_dims: None,
            extra: HashMap::new(),
        };
        let result = OpenAiCompatibleEmbedder::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_azure_detection_by_provider() {
        let config = EmbedderConfig {
            provider: "azure-openai".to_string(),
            model: "text-embedding-ada-002".to_string(),
            api_key: Some("azure-key".to_string()),
            base_url: Some("https://myresource.openai.azure.com/openai/deployments/mymodel".to_string()),
            embedding_dims: Some(1536),
            extra: HashMap::new(),
        };
        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        assert!(embedder.is_azure);
    }

    #[test]
    fn test_azure_detection_by_extra_flag() {
        let mut extra = HashMap::new();
        extra.insert("is_azure".to_string(), json!(true));

        let config = EmbedderConfig {
            provider: "custom".to_string(),
            model: "ada".to_string(),
            api_key: None,
            base_url: None,
            embedding_dims: None,
            extra,
        };
        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        assert!(embedder.is_azure);
    }

    #[test]
    fn test_custom_max_batch_size() {
        let mut extra = HashMap::new();
        extra.insert("max_batch_size".to_string(), json!(512));

        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "emb".to_string(),
            api_key: None,
            base_url: None,
            embedding_dims: None,
            extra,
        };
        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        assert_eq!(embedder.max_batch_size, 512);
    }

    #[test]
    fn test_embedding_url_standard() {
        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "m".to_string(),
            api_key: None,
            base_url: Some("https://api.openai.com/v1".to_string()),
            embedding_dims: None,
            extra: HashMap::new(),
        };
        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        assert_eq!(
            embedder.embedding_url(),
            "https://api.openai.com/v1/embeddings"
        );
    }

    #[test]
    fn test_embedding_url_azure() {
        let config = EmbedderConfig {
            provider: "azure-openai".to_string(),
            model: "ada".to_string(),
            api_key: None,
            base_url: Some("https://res.openai.azure.com/openai/deployments/ada".to_string()),
            embedding_dims: None,
            extra: HashMap::new(),
        };
        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        let url = embedder.embedding_url();
        assert!(url.contains("api-version="));
        assert!(url.ends_with("api-version=2024-02-01"));
    }

    #[test]
    fn test_headers_bearer_auth() {
        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "m".to_string(),
            api_key: Some("sk-test123".to_string()),
            base_url: None,
            embedding_dims: None,
            extra: HashMap::new(),
        };
        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        let headers = embedder.build_headers().unwrap();
        assert_eq!(
            headers.get(AUTHORIZATION).unwrap().to_str().unwrap(),
            "Bearer sk-test123"
        );
    }

    #[test]
    fn test_headers_azure_api_key() {
        let config = EmbedderConfig {
            provider: "azure-openai".to_string(),
            model: "m".to_string(),
            api_key: Some("azure-secret".to_string()),
            base_url: Some("https://res.openai.azure.com/openai/deployments/m".to_string()),
            embedding_dims: None,
            extra: HashMap::new(),
        };
        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        let headers = embedder.build_headers().unwrap();
        assert!(headers.get(AUTHORIZATION).is_none());
        assert_eq!(
            headers.get("api-key").unwrap().to_str().unwrap(),
            "azure-secret"
        );
    }

    #[test]
    fn test_headers_no_api_key() {
        let config = EmbedderConfig {
            provider: "ollama".to_string(),
            model: "nomic-embed-text".to_string(),
            api_key: None,
            base_url: None,
            embedding_dims: None,
            extra: HashMap::new(),
        };
        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        let headers = embedder.build_headers().unwrap();
        assert!(headers.get(AUTHORIZATION).is_none());
        assert!(headers.get("api-key").is_none());
    }

    #[test]
    fn test_debug_impl() {
        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "text-embedding-3-small".to_string(),
            api_key: Some("secret".to_string()),
            base_url: None,
            embedding_dims: Some(1536),
            extra: HashMap::new(),
        };
        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        let debug_str = format!("{:?}", embedder);
        // API key should NOT appear in debug output
        assert!(!debug_str.contains("secret"));
        assert!(debug_str.contains("OpenAiCompatibleEmbedder"));
        assert!(debug_str.contains("1536"));
    }

    // ---- Integration-style tests using a local mock HTTP server ----

    #[tokio::test]
    async fn test_embed_single_mock_server() {
        // Start a lightweight mock HTTP server using tokio
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server_handle = tokio::spawn(async move {
            // Accept one connection, return a valid embedding response
            if let Ok((stream, _)) = listener.accept().await {
                handle_mock_connection(stream, 1, 4).await;
            }
        });

        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "test-model".to_string(),
            api_key: Some("test-key".to_string()),
            base_url: Some(format!("http://127.0.0.1:{}", addr.port())),
            embedding_dims: None,
            extra: HashMap::new(),
        };

        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        let result = embedder.embed("hello world", None).await.unwrap();

        assert_eq!(result.len(), 4);
        assert_eq!(embedder.dimensions(), 4);

        server_handle.abort();
    }

    #[tokio::test]
    async fn test_embed_batch_mock_server() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server_handle = tokio::spawn(async move {
            // Accept one connection for a batch of 3
            if let Ok((stream, _)) = listener.accept().await {
                handle_mock_connection(stream, 3, 4).await;
            }
        });

        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "test-model".to_string(),
            api_key: Some("test-key".to_string()),
            base_url: Some(format!("http://127.0.0.1:{}", addr.port())),
            embedding_dims: None,
            extra: HashMap::new(),
        };

        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        let texts = vec!["hello", "world", "test"];
        let results = embedder.embed_batch(&texts, None).await.unwrap();

        assert_eq!(results.len(), 3);
        for v in &results {
            assert_eq!(v.len(), 4);
        }

        server_handle.abort();
    }

    #[tokio::test]
    async fn test_embed_batch_empty() {
        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "test-model".to_string(),
            api_key: None,
            base_url: Some("http://127.0.0.1:1".to_string()),
            embedding_dims: None,
            extra: HashMap::new(),
        };
        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        let result = embedder
            .embed_batch(&[], None)
            .await
            .unwrap();
        assert!(result.is_empty());
    }

    #[tokio::test]
    async fn test_embed_batch_chunking() {
        // Use a very small batch size to force chunking
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server_handle = tokio::spawn(async move {
            // Accept two connections (batch split into 2 chunks of 2)
            for _ in 0..2 {
                if let Ok((stream, _)) = listener.accept().await {
                    handle_mock_connection(stream, 2, 3).await;
                }
            }
        });

        let mut extra = HashMap::new();
        extra.insert("max_batch_size".to_string(), json!(2));

        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "test-model".to_string(),
            api_key: None,
            base_url: Some(format!("http://127.0.0.1:{}", addr.port())),
            embedding_dims: None,
            extra,
        };

        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        let texts = vec!["a", "b", "c", "d"];
        let results = embedder.embed_batch(&texts, None).await.unwrap();

        assert_eq!(results.len(), 4);

        server_handle.abort();
    }

    #[tokio::test]
    async fn test_embed_http_error() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server_handle = tokio::spawn(async move {
            if let Ok((stream, _)) = listener.accept().await {
                handle_mock_error_connection(stream, 401, "Unauthorized").await;
            }
        });

        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "test-model".to_string(),
            api_key: Some("bad-key".to_string()),
            base_url: Some(format!("http://127.0.0.1:{}", addr.port())),
            embedding_dims: None,
            extra: HashMap::new(),
        };

        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        let result = embedder.embed("hello", None).await;

        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("401"),
            "Error should contain status code: {err_msg}"
        );

        server_handle.abort();
    }

    #[tokio::test]
    async fn test_embed_network_error() {
        // Use a non-routable IP (TEST-NET) with a short timeout to force a network error
        let mut extra = HashMap::new();
        extra.insert("timeout_secs".to_string(), json!(1));

        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "test-model".to_string(),
            api_key: None,
            base_url: Some("http://192.0.2.1:1".to_string()),
            embedding_dims: None,
            extra,
        };

        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        let result = embedder.embed("hello", None).await;
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("Embedding error"),
            "Expected embedding error: {err_msg}"
        );
    }

    #[tokio::test]
    async fn test_embed_json_parse_error() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server_handle = tokio::spawn(async move {
            if let Ok((stream, _)) = listener.accept().await {
                handle_mock_invalid_json(stream).await;
            }
        });

        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "test-model".to_string(),
            api_key: None,
            base_url: Some(format!("http://127.0.0.1:{}", addr.port())),
            embedding_dims: None,
            extra: HashMap::new(),
        };

        let embedder = OpenAiCompatibleEmbedder::new(&config).unwrap();
        let result = embedder.embed("hello", None).await;

        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("Serialization error"),
            "Expected serialization error: {err_msg}"
        );

        server_handle.abort();
    }

    #[test]
    fn test_factory_registration() {
        let factory = crate::embedding::EmbedderFactory::new();
        register_openai_compatible_providers(&factory);

        let providers = factory.available_providers();
        assert!(providers.contains(&"openai".to_string()));
        assert!(providers.contains(&"azure-openai".to_string()));
        assert!(providers.contains(&"together".to_string()));
        assert!(providers.contains(&"lmstudio".to_string()));
        assert!(providers.contains(&"ollama".to_string()));
    }

    #[test]
    fn test_factory_create_openai() {
        let factory = crate::embedding::EmbedderFactory::new();
        register_openai_compatible_providers(&factory);

        let config = EmbedderConfig {
            provider: "openai".to_string(),
            model: "text-embedding-3-small".to_string(),
            api_key: Some("sk-test".to_string()),
            base_url: None,
            embedding_dims: Some(1536),
            extra: HashMap::new(),
        };

        let embedder = factory.create("openai", &config).unwrap();
        assert_eq!(embedder.model(), "text-embedding-3-small");
        assert_eq!(embedder.dimensions(), 1536);
    }

    #[test]
    fn test_index_ordering() {
        // Verify that EmbeddingData sorting by index works correctly
        let mut data = [
            EmbeddingData {
                embedding: vec![3.0],
                index: 2,
            },
            EmbeddingData {
                embedding: vec![1.0],
                index: 0,
            },
            EmbeddingData {
                embedding: vec![2.0],
                index: 1,
            },
        ];
        data.sort_by_key(|d| d.index);
        assert_eq!(data[0].embedding, vec![1.0]);
        assert_eq!(data[1].embedding, vec![2.0]);
        assert_eq!(data[2].embedding, vec![3.0]);
    }

    // --- Helper: minimal HTTP mock server ---

    async fn handle_mock_connection(
        stream: tokio::net::TcpStream,
        num_embeddings: usize,
        dims: usize,
    ) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let mut stream = stream;
        let mut buf = vec![0u8; 8192];
        let _ = stream.read(&mut buf).await;

        // Build embedding data (reversed index order to test sorting)
        let data: Vec<serde_json::Value> = (0..num_embeddings)
            .rev()
            .map(|i| {
                let emb: Vec<f32> = (0..dims).map(|d| (i * dims + d) as f32 * 0.1).collect();
                json!({
                    "embedding": emb,
                    "index": i,
                    "object": "embedding"
                })
            })
            .collect();

        let body = json!({
            "data": data,
            "model": "test-model",
            "object": "list",
            "usage": {
                "prompt_tokens": 8,
                "total_tokens": 8
            }
        });

        let body_str = serde_json::to_string(&body).unwrap();
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body_str.len(),
            body_str
        );
        let _ = stream.write_all(response.as_bytes()).await;
        let _ = stream.shutdown().await;
    }

    async fn handle_mock_error_connection(
        stream: tokio::net::TcpStream,
        status: u16,
        message: &str,
    ) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let mut stream = stream;
        let mut buf = vec![0u8; 8192];
        let _ = stream.read(&mut buf).await;

        let body = json!({
            "error": {
                "message": message,
                "type": "authentication_error"
            }
        });
        let body_str = serde_json::to_string(&body).unwrap();

        let status_text = match status {
            401 => "Unauthorized",
            429 => "Too Many Requests",
            500 => "Internal Server Error",
            _ => "Error",
        };

        let response = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            status, status_text, body_str.len(), body_str
        );
        let _ = stream.write_all(response.as_bytes()).await;
        let _ = stream.shutdown().await;
    }

    async fn handle_mock_invalid_json(stream: tokio::net::TcpStream) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let mut stream = stream;
        let mut buf = vec![0u8; 8192];
        let _ = stream.read(&mut buf).await;

        let body = "{ invalid json !!!";
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(response.as_bytes()).await;
        let _ = stream.shutdown().await;
    }
}
