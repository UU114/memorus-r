//! Reranker trait and backend implementations.
//!
//! Provides a unified reranking abstraction with five backends:
//! - **ZeroEntropy**: zero-dependency token-overlap + TF-IDF + position boost (always available)
//! - **Cohere**: Cohere Rerank API (`cohere-reranker` feature)
//! - **CrossEncoder**: ONNX cross-encoder model (`onnx-reranker` feature)
//! - **SentenceTransformer**: cosine rerank via Embedder trait (`onnx-reranker` feature)
//! - **LlmReranker**: LLM-based relevance scoring (`llm-reranker` feature)

pub mod zero_entropy;

#[cfg(feature = "cohere-reranker")]
pub mod cohere;

#[cfg(feature = "onnx-reranker")]
pub mod cross_encoder;

#[cfg(feature = "onnx-reranker")]
pub mod sentence_transformer;

#[cfg(feature = "llm-reranker")]
pub mod llm_reranker;

pub use zero_entropy::ZeroEntropyReranker;

#[cfg(feature = "cohere-reranker")]
pub use cohere::CohereReranker;

#[cfg(feature = "onnx-reranker")]
pub use cross_encoder::CrossEncoderReranker;

#[cfg(feature = "onnx-reranker")]
pub use sentence_transformer::SentenceTransformerReranker;

#[cfg(feature = "llm-reranker")]
pub use llm_reranker::LlmReranker;

use async_trait::async_trait;
use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::Embedder;
use memorus_core::traits::LlmProvider;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

/// A document to be reranked.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    /// Unique identifier for the document.
    pub id: String,
    /// The text content to score against the query.
    pub content: String,
    /// Arbitrary metadata (preserved through reranking).
    #[serde(default)]
    pub metadata: HashMap<String, Value>,
    /// Score from the initial retrieval stage.
    pub original_score: f32,
}

/// A document after reranking, with its new score.
#[derive(Debug, Clone)]
pub struct RankedDocument {
    /// Index in the original input slice.
    pub index: usize,
    /// Relevance score assigned by the reranker.
    pub rerank_score: f32,
    /// The original document.
    pub document: Document,
}

/// Configuration for constructing a reranker via the factory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankerConfig {
    /// Backend: "cohere" | "cross-encoder" | "sentence-transformer" | "zero-entropy" | "llm"
    pub provider: String,
    /// Model name/path (backend-specific).
    #[serde(default)]
    pub model: Option<String>,
    /// API key (for remote backends).
    #[serde(default)]
    pub api_key: Option<String>,
    /// How many top results to return after reranking.
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    /// Extra backend-specific parameters.
    #[serde(default)]
    pub extra: HashMap<String, Value>,
}

fn default_top_k() -> usize {
    5
}

impl Default for RerankerConfig {
    fn default() -> Self {
        Self {
            provider: "zero-entropy".to_string(),
            model: None,
            api_key: None,
            top_k: 5,
            extra: HashMap::new(),
        }
    }
}

/// Unified reranker abstraction.
///
/// All reranker backends implement this trait. Given a query and a list of
/// documents from an initial retrieval pass, the reranker scores each document
/// and returns the top-k most relevant ones.
#[async_trait]
pub trait Reranker: Send + Sync {
    /// Rerank `documents` by relevance to `query`, returning at most `top_k` results.
    async fn rerank(
        &self,
        query: &str,
        documents: &[Document],
        top_k: usize,
    ) -> Result<Vec<RankedDocument>>;

    /// Human-readable name of this reranker backend.
    fn name(&self) -> &str;
}

/// Factory for creating reranker instances from configuration.
pub struct RerankerFactory;

impl RerankerFactory {
    /// Create a reranker from a configuration, optionally injecting shared
    /// LLM and embedder instances for backends that need them.
    pub fn create(
        config: &RerankerConfig,
        _llm: Option<Arc<dyn LlmProvider>>,
        _embedder: Option<Arc<dyn Embedder>>,
    ) -> Result<Box<dyn Reranker>> {
        match config.provider.as_str() {
            "zero-entropy" => {
                let alpha = config
                    .extra
                    .get("alpha")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32);
                let beta = config
                    .extra
                    .get("beta")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32);
                let gamma = config
                    .extra
                    .get("gamma")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32);
                let mut reranker = ZeroEntropyReranker::new();
                if let Some(a) = alpha {
                    reranker = reranker.with_alpha(a);
                }
                if let Some(b) = beta {
                    reranker = reranker.with_beta(b);
                }
                if let Some(g) = gamma {
                    reranker = reranker.with_gamma(g);
                }
                Ok(Box::new(reranker))
            }

            #[cfg(feature = "cohere-reranker")]
            "cohere" => {
                let api_key = config
                    .api_key
                    .clone()
                    .or_else(|| std::env::var("COHERE_API_KEY").ok())
                    .ok_or_else(|| MemoryError::ConfigError {
                        message: "Cohere reranker requires an API key (config.api_key or COHERE_API_KEY env var)".to_string(),
                    })?;
                let model = config
                    .model
                    .clone()
                    .unwrap_or_else(|| "rerank-v3.5".to_string());
                Ok(Box::new(cohere::CohereReranker::new(api_key, model)))
            }

            #[cfg(feature = "onnx-reranker")]
            "cross-encoder" => {
                let model_path = config.model.clone().ok_or_else(|| MemoryError::ConfigError {
                    message: "Cross-encoder reranker requires a model path (config.model)".to_string(),
                })?;
                let max_length = config
                    .extra
                    .get("max_length")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(512);
                let reranker =
                    cross_encoder::CrossEncoderReranker::new(&model_path, max_length)?;
                Ok(Box::new(reranker))
            }

            #[cfg(feature = "onnx-reranker")]
            "sentence-transformer" => {
                let embedder = _embedder.ok_or_else(|| MemoryError::ConfigError {
                    message: "Sentence-transformer reranker requires an Embedder instance".to_string(),
                })?;
                Ok(Box::new(sentence_transformer::SentenceTransformerReranker::new(embedder)))
            }

            #[cfg(feature = "llm-reranker")]
            "llm" => {
                let llm = _llm.ok_or_else(|| MemoryError::ConfigError {
                    message: "LLM reranker requires an LlmProvider instance".to_string(),
                })?;
                Ok(Box::new(llm_reranker::LlmReranker::new(llm)))
            }

            other => Err(MemoryError::ConfigError {
                message: format!(
                    "Unknown reranker provider: '{}'. Available: zero-entropy{}{}{}{}",
                    other,
                    if cfg!(feature = "cohere-reranker") { ", cohere" } else { "" },
                    if cfg!(feature = "onnx-reranker") { ", cross-encoder, sentence-transformer" } else { "" },
                    if cfg!(feature = "llm-reranker") { ", llm" } else { "" },
                    "",
                ),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_document_serde_roundtrip() {
        let doc = Document {
            id: "doc-1".to_string(),
            content: "hello world".to_string(),
            metadata: HashMap::new(),
            original_score: 0.95,
        };
        let json = serde_json::to_string(&doc).unwrap();
        let decoded: Document = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.id, "doc-1");
        assert!((decoded.original_score - 0.95).abs() < 1e-6);
    }

    #[test]
    fn test_reranker_config_default() {
        let config = RerankerConfig::default();
        assert_eq!(config.provider, "zero-entropy");
        assert_eq!(config.top_k, 5);
        assert!(config.model.is_none());
        assert!(config.api_key.is_none());
        assert!(config.extra.is_empty());
    }

    #[test]
    fn test_reranker_config_serde() {
        let json = r#"{"provider":"cohere","model":"rerank-v3.5","top_k":10}"#;
        let config: RerankerConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.provider, "cohere");
        assert_eq!(config.model.as_deref(), Some("rerank-v3.5"));
        assert_eq!(config.top_k, 10);
    }

    #[test]
    fn test_factory_create_zero_entropy() {
        let config = RerankerConfig::default();
        let reranker = RerankerFactory::create(&config, None, None).unwrap();
        assert_eq!(reranker.name(), "zero-entropy");
    }

    #[test]
    fn test_factory_create_zero_entropy_with_weights() {
        let mut extra = HashMap::new();
        extra.insert("alpha".to_string(), serde_json::json!(0.4));
        extra.insert("beta".to_string(), serde_json::json!(0.4));
        extra.insert("gamma".to_string(), serde_json::json!(0.2));
        let config = RerankerConfig {
            provider: "zero-entropy".to_string(),
            extra,
            ..Default::default()
        };
        let reranker = RerankerFactory::create(&config, None, None).unwrap();
        assert_eq!(reranker.name(), "zero-entropy");
    }

    #[test]
    fn test_factory_unknown_provider() {
        let config = RerankerConfig {
            provider: "nonexistent".to_string(),
            ..Default::default()
        };
        let result = RerankerFactory::create(&config, None, None);
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_reranker_trait_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<Box<dyn Reranker>>();
        assert_sync::<Box<dyn Reranker>>();
    }
}
