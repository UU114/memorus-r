//! AWS Bedrock Embedding provider.
//!
//! Uses the `InvokeModel` API with SigV4 request signing for authentication.
//! Supports Amazon Titan Embed model family.

use async_trait::async_trait;
use aws_credential_types::Credentials;
use aws_sigv4::http_request::{
    sign, SignableBody, SignableRequest, SigningParams, SigningSettings,
};
use aws_sigv4::sign::v4;
use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{Embedder, EmbedderConfig, MemoryAction};
use std::time::Duration;
use std::time::SystemTime;
use tracing::debug;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const DEFAULT_REGION: &str = "us-east-1";
const DEFAULT_MODEL: &str = "amazon.titan-embed-text-v2:0";
const DEFAULT_DIMS: usize = 1024;
const DEFAULT_TIMEOUT_SECS: u64 = 30;
const SERVICE_NAME: &str = "bedrock";

// ---------------------------------------------------------------------------
// BedrockEmbedder
// ---------------------------------------------------------------------------

/// Embedder backed by the AWS Bedrock `InvokeModel` API with SigV4 signing.
pub struct BedrockEmbedder {
    client: reqwest::Client,
    model: String,
    region: String,
    credentials: Credentials,
    dims: usize,
}

impl BedrockEmbedder {
    /// Create a new Bedrock embedder.
    ///
    /// Required config fields (in `extra`):
    /// - `aws_access_key_id`: AWS access key
    /// - `aws_secret_access_key`: AWS secret key
    /// - `aws_region`: AWS region (default `us-east-1`)
    /// - `aws_session_token`: optional STS session token
    pub fn new(config: &EmbedderConfig) -> Result<Self> {
        let access_key = config
            .extra
            .get("aws_access_key_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| MemoryError::ConfigError {
                message:
                    "Bedrock embedding requires extra.aws_access_key_id"
                        .to_string(),
            })?;

        let secret_key = config
            .extra
            .get("aws_secret_access_key")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| MemoryError::ConfigError {
                message:
                    "Bedrock embedding requires extra.aws_secret_access_key"
                        .to_string(),
            })?;

        let session_token = config
            .extra
            .get("aws_session_token")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let region = config
            .extra
            .get("aws_region")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| DEFAULT_REGION.to_string());

        let model = if config.model.is_empty() {
            DEFAULT_MODEL.to_string()
        } else {
            config.model.clone()
        };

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

        let credentials = Credentials::new(
            access_key,
            secret_key,
            session_token,
            None, // expiry
            "memorus-bedrock-embedding",
        );

        Ok(Self {
            client,
            model,
            region,
            credentials,
            dims,
        })
    }

    /// Build the InvokeModel endpoint URL.
    fn invoke_url(&self) -> String {
        // URL-encode the model ID (colons become %3A)
        let encoded_model =
            self.model.replace(':', "%3A").replace('/', "%2F");
        format!(
            "https://bedrock-runtime.{}.amazonaws.com/model/{}/invoke",
            self.region, encoded_model
        )
    }

    /// Sign an HTTP request with SigV4.
    fn sign_request(
        &self,
        method: &str,
        url: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<Vec<(String, String)>> {
        let identity = self.credentials.clone().into();
        let signing_settings = SigningSettings::default();
        let signing_params = v4::SigningParams::builder()
            .identity(&identity)
            .region(&self.region)
            .name(SERVICE_NAME)
            .time(SystemTime::now())
            .settings(signing_settings)
            .build()
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("Failed to build SigV4 signing params: {e}"),
                source: None,
            })?;

        let signable_request = SignableRequest::new(
            method,
            url,
            headers.iter().copied(),
            SignableBody::Bytes(body),
        )
        .map_err(|e| MemoryError::EmbeddingError {
            message: format!("Failed to create signable request: {e}"),
            source: None,
        })?;

        let signing_params = SigningParams::V4(signing_params);
        let (signing_instructions, _signature) =
            sign(signable_request, &signing_params)
                .map_err(|e| MemoryError::EmbeddingError {
                    message: format!("SigV4 signing failed: {e}"),
                    source: None,
                })?
                .into_parts();

        // Collect the headers that need to be added
        let mut signed_headers = Vec::new();
        for (name, value) in signing_instructions.headers() {
            signed_headers
                .push((name.to_string(), value.to_string()));
        }

        Ok(signed_headers)
    }

    /// Call the InvokeModel API for a single text.
    async fn invoke_model(&self, text: &str) -> Result<Vec<f32>> {
        let url = self.invoke_url();

        // Build request body for Titan Embed
        let body_json = serde_json::json!({
            "inputText": text,
            "dimensions": self.dims,
        });
        let body_bytes = serde_json::to_vec(&body_json).map_err(|e| {
            MemoryError::EmbeddingError {
                message: format!(
                    "Failed to serialize Bedrock request: {e}"
                ),
                source: Some(Box::new(e)),
            }
        })?;

        let content_type = "application/json";
        let accept = "application/json";
        let headers_for_signing: Vec<(&str, &str)> =
            vec![("content-type", content_type), ("accept", accept)];

        debug!(
            model = %self.model,
            region = %self.region,
            "Sending Bedrock InvokeModel request"
        );

        let signed_headers = self.sign_request(
            "POST",
            &url,
            &headers_for_signing,
            &body_bytes,
        )?;

        let mut request = self
            .client
            .post(&url)
            .header("content-type", content_type)
            .header("accept", accept);

        for (name, value) in &signed_headers {
            request = request.header(name.as_str(), value.as_str());
        }

        let response = request
            .body(body_bytes)
            .send()
            .await
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("Bedrock HTTP request failed: {e}"),
                source: Some(Box::new(e)),
            })?;

        let status = response.status();
        if !status.is_success() {
            let body_text = response.text().await.unwrap_or_default();
            return Err(MemoryError::EmbeddingError {
                message: format!(
                    "Bedrock API returned HTTP {}: {}",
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
                message: format!("Failed to parse Bedrock response: {e}"),
                source: Some(Box::new(e)),
            })?;

        // Titan response: { "embedding": [f64, ...], "inputTextTokenCount": N }
        let embedding = resp
            .get("embedding")
            .and_then(|v| v.as_array())
            .ok_or_else(|| MemoryError::EmbeddingError {
                message: "Bedrock response missing embedding array"
                    .to_string(),
                source: None,
            })?;

        let vec: Vec<f32> = embedding
            .iter()
            .map(|v| v.as_f64().unwrap_or(0.0) as f32)
            .collect();

        Ok(vec)
    }
}

#[async_trait]
impl Embedder for BedrockEmbedder {
    async fn embed(
        &self,
        text: &str,
        _action: Option<MemoryAction>,
    ) -> Result<Vec<f32>> {
        // Bedrock does not distinguish document/query actions
        self.invoke_model(text).await
    }

    async fn embed_batch(
        &self,
        texts: &[&str],
        action: Option<MemoryAction>,
    ) -> Result<Vec<Vec<f32>>> {
        // Bedrock InvokeModel does not support batching; call sequentially
        let mut results = Vec::with_capacity(texts.len());
        for text in texts {
            results.push(self.embed(text, action).await?);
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

/// Register the Bedrock embedding provider into the factory.
pub fn register_bedrock_embedding_provider(
    factory: &crate::embedding::EmbedderFactory,
) {
    factory.register("bedrock-embedding", |config: &EmbedderConfig| {
        Ok(Box::new(BedrockEmbedder::new(config)?))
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

    fn bedrock_config() -> EmbedderConfig {
        let mut extra = HashMap::new();
        extra.insert("aws_access_key_id".into(), json!("AKIAIOSFODNN7EXAMPLE"));
        extra.insert(
            "aws_secret_access_key".into(),
            json!("wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"),
        );
        extra.insert("aws_region".into(), json!("us-east-1"));

        EmbedderConfig {
            provider: "bedrock-embedding".to_string(),
            model: "amazon.titan-embed-text-v2:0".to_string(),
            embedding_dims: Some(1024),
            extra,
            ..Default::default()
        }
    }

    #[test]
    fn test_new_valid_config() {
        let config = bedrock_config();
        let embedder = BedrockEmbedder::new(&config).unwrap();
        assert_eq!(embedder.model(), "amazon.titan-embed-text-v2:0");
        assert_eq!(embedder.dimensions(), 1024);
        assert_eq!(embedder.region, "us-east-1");
    }

    #[test]
    fn test_new_missing_access_key() {
        let mut extra = HashMap::new();
        extra.insert(
            "aws_secret_access_key".into(),
            json!("secret"),
        );
        let config = EmbedderConfig {
            provider: "bedrock-embedding".to_string(),
            model: "m".to_string(),
            extra,
            ..Default::default()
        };
        assert!(BedrockEmbedder::new(&config).is_err());
    }

    #[test]
    fn test_new_missing_secret_key() {
        let mut extra = HashMap::new();
        extra.insert("aws_access_key_id".into(), json!("AKIA"));
        let config = EmbedderConfig {
            provider: "bedrock-embedding".to_string(),
            model: "m".to_string(),
            extra,
            ..Default::default()
        };
        assert!(BedrockEmbedder::new(&config).is_err());
    }

    #[test]
    fn test_new_with_session_token() {
        let mut extra = HashMap::new();
        extra.insert("aws_access_key_id".into(), json!("AKIA"));
        extra.insert("aws_secret_access_key".into(), json!("secret"));
        extra.insert("aws_session_token".into(), json!("FwoGZX..."));
        extra.insert("aws_region".into(), json!("eu-west-1"));

        let config = EmbedderConfig {
            provider: "bedrock-embedding".to_string(),
            model: "amazon.titan-embed-text-v2:0".to_string(),
            extra,
            ..Default::default()
        };
        let embedder = BedrockEmbedder::new(&config).unwrap();
        assert_eq!(embedder.region, "eu-west-1");
    }

    #[test]
    fn test_default_region() {
        let mut extra = HashMap::new();
        extra.insert("aws_access_key_id".into(), json!("AKIA"));
        extra.insert("aws_secret_access_key".into(), json!("secret"));
        let config = EmbedderConfig {
            provider: "bedrock-embedding".to_string(),
            model: "m".to_string(),
            extra,
            ..Default::default()
        };
        let embedder = BedrockEmbedder::new(&config).unwrap();
        assert_eq!(embedder.region, DEFAULT_REGION);
    }

    #[test]
    fn test_invoke_url() {
        let config = bedrock_config();
        let embedder = BedrockEmbedder::new(&config).unwrap();
        let url = embedder.invoke_url();
        assert!(url.contains("bedrock-runtime.us-east-1.amazonaws.com"));
        assert!(url.contains("amazon.titan-embed-text-v2%3A0"));
        assert!(url.ends_with("/invoke"));
    }

    #[test]
    fn test_sign_request() {
        let config = bedrock_config();
        let embedder = BedrockEmbedder::new(&config).unwrap();
        let url = embedder.invoke_url();
        let body = b"{\"inputText\": \"test\"}";
        let headers = vec![("content-type", "application/json")];

        let signed = embedder
            .sign_request("POST", &url, &headers, body)
            .unwrap();
        // SigV4 signing should produce authorization and x-amz-date headers
        let header_names: Vec<&str> =
            signed.iter().map(|(k, _)| k.as_str()).collect();
        assert!(
            header_names.contains(&"authorization"),
            "Missing authorization header in: {header_names:?}"
        );
    }

    #[test]
    fn test_factory_registration() {
        let factory = crate::embedding::EmbedderFactory::new();
        register_bedrock_embedding_provider(&factory);
        let providers = factory.available_providers();
        assert!(providers.contains(&"bedrock-embedding".to_string()));
    }

    // Integration test — requires valid AWS credentials
    #[tokio::test]
    #[ignore]
    async fn test_bedrock_embed_integration() {
        let mut extra = HashMap::new();
        extra.insert(
            "aws_access_key_id".into(),
            json!(std::env::var("AWS_ACCESS_KEY_ID")
                .expect("AWS_ACCESS_KEY_ID required")),
        );
        extra.insert(
            "aws_secret_access_key".into(),
            json!(std::env::var("AWS_SECRET_ACCESS_KEY")
                .expect("AWS_SECRET_ACCESS_KEY required")),
        );
        if let Ok(token) = std::env::var("AWS_SESSION_TOKEN") {
            extra.insert("aws_session_token".into(), json!(token));
        }
        extra.insert(
            "aws_region".into(),
            json!(std::env::var("AWS_REGION").unwrap_or_else(|_| "us-east-1".to_string())),
        );

        let config = EmbedderConfig {
            provider: "bedrock-embedding".to_string(),
            model: "amazon.titan-embed-text-v2:0".to_string(),
            embedding_dims: Some(1024),
            extra,
            ..Default::default()
        };
        let embedder = BedrockEmbedder::new(&config).unwrap();

        let vec = embedder.embed("Hello world", None).await.unwrap();
        assert_eq!(vec.len(), 1024);
    }
}
