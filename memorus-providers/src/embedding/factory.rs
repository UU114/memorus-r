use std::collections::HashMap;
use std::sync::RwLock;

use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{Embedder, EmbedderConfig, MockEmbedder};

type Constructor = Box<dyn Fn(&EmbedderConfig) -> Result<Box<dyn Embedder>> + Send + Sync>;

pub struct EmbedderFactory {
    registry: RwLock<HashMap<String, Constructor>>,
}

impl EmbedderFactory {
    pub fn new() -> Self {
        let factory = Self {
            registry: RwLock::new(HashMap::new()),
        };

        // Always register mock provider (no feature flag needed)
        factory.register("mock", |config: &EmbedderConfig| {
            let dims = config.embedding_dims.unwrap_or(384);
            Ok(Box::new(MockEmbedder::new(dims)))
        });

        // Register OpenAI-compatible providers when the feature is enabled
        #[cfg(feature = "openai-compatible")]
        super::openai_compatible::register_openai_compatible_providers(&factory);

        // Register local embedding providers behind feature flags
        #[cfg(feature = "fastembed")]
        super::local::fastembed_embed::register_fastembed_provider(&factory);

        #[cfg(feature = "onnx")]
        super::local::onnx_embed::register_onnx_provider(&factory);

        #[cfg(feature = "onnx-embedding")]
        super::onnx::register_onnx_native_provider(&factory);

        #[cfg(feature = "gemini-embedding")]
        super::gemini::register_gemini_embedding_provider(&factory);

        #[cfg(feature = "vertex-ai-embedding")]
        super::vertex_ai::register_vertex_ai_embedding_provider(&factory);

        #[cfg(feature = "bedrock-embedding")]
        super::bedrock::register_bedrock_embedding_provider(&factory);

        #[cfg(feature = "huggingface-embedding")]
        super::huggingface::register_huggingface_embedding_provider(&factory);

        factory
    }

    pub fn create(
        &self,
        provider: &str,
        config: &EmbedderConfig,
    ) -> Result<Box<dyn Embedder>> {
        let registry = self
            .registry
            .read()
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("Failed to read registry: {e}"),
                source: Some(Box::new(std::io::Error::other(e.to_string()))),
            })?;
        let constructor =
            registry
                .get(provider)
                .ok_or_else(|| MemoryError::ConfigError {
                    message: format!(
                        "Unknown embedder provider: '{}'. Available: {:?}",
                        provider,
                        registry.keys().collect::<Vec<_>>()
                    ),
                })?;
        constructor(config)
    }

    pub fn register<F>(&self, name: &str, constructor: F)
    where
        F: Fn(&EmbedderConfig) -> Result<Box<dyn Embedder>> + Send + Sync + 'static,
    {
        self.registry
            .write()
            .expect("Failed to write to registry")
            .insert(name.to_string(), Box::new(constructor));
    }

    pub fn available_providers(&self) -> Vec<String> {
        self.registry
            .read()
            .expect("Failed to read registry")
            .keys()
            .cloned()
            .collect()
    }
}

impl Default for EmbedderFactory {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_factory_new_has_mock() {
        let factory = EmbedderFactory::new();
        let providers = factory.available_providers();
        assert!(providers.contains(&"mock".to_string()));
    }

    #[test]
    fn test_factory_create_mock() {
        let factory = EmbedderFactory::new();
        let config = EmbedderConfig::default();
        let embedder = factory.create("mock", &config).unwrap();
        assert_eq!(embedder.dimensions(), 384);
        assert_eq!(embedder.model(), "mock");
    }

    #[test]
    fn test_factory_create_mock_custom_dims() {
        let factory = EmbedderFactory::new();
        let config = EmbedderConfig {
            embedding_dims: Some(768),
            ..Default::default()
        };
        let embedder = factory.create("mock", &config).unwrap();
        assert_eq!(embedder.dimensions(), 768);
    }

    #[test]
    fn test_factory_unknown_provider() {
        let factory = EmbedderFactory::new();
        let config = EmbedderConfig {
            provider: "nonexistent".to_string(),
            ..Default::default()
        };
        let result = factory.create("nonexistent", &config);
        assert!(result.is_err());
    }

    #[test]
    fn test_factory_register_custom() {
        let factory = EmbedderFactory::new();
        factory.register("custom", |config: &EmbedderConfig| {
            let dims = config.embedding_dims.unwrap_or(64);
            Ok(Box::new(MockEmbedder::new(dims)))
        });

        let providers = factory.available_providers();
        assert!(providers.contains(&"custom".to_string()));

        let config = EmbedderConfig {
            provider: "custom".to_string(),
            embedding_dims: Some(64),
            ..Default::default()
        };
        let embedder = factory.create("custom", &config).unwrap();
        assert_eq!(embedder.dimensions(), 64);
    }
}
