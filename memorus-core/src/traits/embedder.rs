use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

use crate::error::Result;

/// Indicates the action context for embedding generation.
/// Some providers use different models or parameters for different actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryAction {
    Add,
    Search,
    Update,
}

/// Configuration for an embedder provider.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedderConfig {
    pub provider: String,
    pub model: String,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub embedding_dims: Option<usize>,
    #[serde(default)]
    pub extra: HashMap<String, Value>,
}

impl Default for EmbedderConfig {
    fn default() -> Self {
        Self {
            provider: "mock".to_string(),
            model: "mock".to_string(),
            api_key: None,
            base_url: None,
            embedding_dims: Some(384),
            extra: HashMap::new(),
        }
    }
}

/// Unified embedder abstraction for text-to-vector conversion.
#[async_trait]
pub trait Embedder: Send + Sync {
    /// Embed a single text string into a vector.
    async fn embed(&self, text: &str, action: Option<MemoryAction>) -> Result<Vec<f32>>;

    /// Embed multiple texts into vectors. Default: sequential calls to embed().
    async fn embed_batch(
        &self,
        texts: &[&str],
        action: Option<MemoryAction>,
    ) -> Result<Vec<Vec<f32>>> {
        let mut results = Vec::with_capacity(texts.len());
        for text in texts {
            results.push(self.embed(text, action).await?);
        }
        Ok(results)
    }

    /// Return the dimensionality of the embedding vectors.
    fn dimensions(&self) -> usize;

    /// Return the model name used by this embedder.
    fn model(&self) -> &str;
}

/// Mock embedder that generates deterministic vectors based on text hash.
pub struct MockEmbedder {
    dims: usize,
}

impl MockEmbedder {
    pub fn new(dims: usize) -> Self {
        Self { dims }
    }

    /// Generate a deterministic f32 vector from a text hash seed.
    fn deterministic_vector(&self, text: &str) -> Vec<f32> {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut hasher = DefaultHasher::new();
        text.hash(&mut hasher);
        let mut seed = hasher.finish();

        let mut vector = Vec::with_capacity(self.dims);
        for _ in 0..self.dims {
            // Simple PRNG (xorshift-style) from seed
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Normalize to [-1.0, 1.0]
            let val = (seed as f32) / (u64::MAX as f32) * 2.0 - 1.0;
            vector.push(val);
        }
        vector
    }
}

#[async_trait]
impl Embedder for MockEmbedder {
    async fn embed(&self, text: &str, _action: Option<MemoryAction>) -> Result<Vec<f32>> {
        Ok(self.deterministic_vector(text))
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn model(&self) -> &str {
        "mock"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn _assert_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<Box<dyn Embedder>>();
        assert_sync::<Box<dyn Embedder>>();
    }

    #[tokio::test]
    async fn test_mock_embed() {
        let embedder = MockEmbedder::new(384);
        let result = embedder.embed("hello world", None).await.unwrap();
        assert_eq!(result.len(), 384);
    }

    #[tokio::test]
    async fn test_mock_embed_batch() {
        let embedder = MockEmbedder::new(128);
        let texts = vec!["hello", "world", "test"];
        let results = embedder.embed_batch(&texts, Some(MemoryAction::Add)).await.unwrap();
        assert_eq!(results.len(), 3);
        for vec in &results {
            assert_eq!(vec.len(), 128);
        }
    }

    #[tokio::test]
    async fn test_mock_dimensions() {
        let embedder = MockEmbedder::new(256);
        assert_eq!(embedder.dimensions(), 256);
    }

    #[tokio::test]
    async fn test_mock_model() {
        let embedder = MockEmbedder::new(128);
        assert_eq!(embedder.model(), "mock");
    }

    #[tokio::test]
    async fn test_mock_deterministic_output() {
        let embedder = MockEmbedder::new(64);
        let v1 = embedder.embed("same text", None).await.unwrap();
        let v2 = embedder.embed("same text", None).await.unwrap();
        assert_eq!(v1, v2, "Same text must produce identical vectors");

        let v3 = embedder.embed("different text", None).await.unwrap();
        assert_ne!(v1, v3, "Different text should produce different vectors");
    }

    #[test]
    fn test_embedder_config_default() {
        let config = EmbedderConfig::default();
        assert_eq!(config.provider, "mock");
        assert_eq!(config.model, "mock");
        assert_eq!(config.embedding_dims, Some(384));
        assert!(config.api_key.is_none());
        assert!(config.base_url.is_none());
        assert!(config.extra.is_empty());
    }

    #[test]
    fn test_memory_action_clone_copy() {
        let action = MemoryAction::Add;
        let cloned = action;
        assert_eq!(action, cloned);
    }

    #[test]
    fn test_memory_action_variants() {
        assert_ne!(MemoryAction::Add, MemoryAction::Search);
        assert_ne!(MemoryAction::Search, MemoryAction::Update);
        assert_ne!(MemoryAction::Add, MemoryAction::Update);
    }
}
