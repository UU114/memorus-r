use std::collections::HashMap;
use std::sync::RwLock;

use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{LlmConfig, LlmProvider};

type Constructor = Box<dyn Fn(&LlmConfig) -> Result<Box<dyn LlmProvider>> + Send + Sync>;

/// Factory for creating LLM provider instances by name
pub struct LlmFactory {
    registry: RwLock<HashMap<String, Constructor>>,
}

impl LlmFactory {
    /// Create a new factory with built-in providers registered.
    pub fn new() -> Self {
        let factory = Self {
            registry: RwLock::new(HashMap::new()),
        };

        #[cfg(feature = "openai-compatible")]
        {
            let providers = [
                "openai", "groq", "together", "lmstudio", "deepseek", "xai", "sarvam", "vllm",
                "ollama", "openrouter",
            ];
            for name in providers {
                factory.register(name, |config| {
                    Ok(Box::new(
                        crate::llm::openai_compatible::OpenAiCompatibleLlm::new(config)?,
                    ))
                });
            }
        }

        #[cfg(feature = "anthropic")]
        {
            factory.register("anthropic", |config| {
                Ok(Box::new(
                    crate::llm::anthropic::AnthropicLlmProvider::new(config)?,
                ))
            });
        }

        #[cfg(feature = "google-gemini")]
        {
            factory.register("google-gemini", |config| {
                Ok(Box::new(
                    crate::llm::gemini::GeminiLlmProvider::new(config)?,
                ))
            });
            factory.register("gemini", |config| {
                Ok(Box::new(
                    crate::llm::gemini::GeminiLlmProvider::new(config)?,
                ))
            });
        }

        #[cfg(feature = "azure-openai")]
        {
            factory.register("azure-openai", |config| {
                Ok(Box::new(
                    crate::llm::azure_openai::AzureOpenAiProvider::new(config)?,
                ))
            });
        }

        #[cfg(feature = "aws-bedrock")]
        {
            factory.register("aws-bedrock", |config| {
                Ok(Box::new(
                    crate::llm::bedrock::BedrockLlmProvider::new(config)?,
                ))
            });
        }

        factory
    }

    /// Create an LLM provider instance by provider name
    pub fn create(&self, provider: &str, config: &LlmConfig) -> Result<Box<dyn LlmProvider>> {
        let registry = self
            .registry
            .read()
            .map_err(|e| MemoryError::LlmError {
                message: format!("Failed to read registry: {e}"),
                source: Some(Box::new(std::io::Error::other(e.to_string()))),
            })?;
        let constructor =
            registry
                .get(provider)
                .ok_or_else(|| MemoryError::ConfigError {
                    message: format!(
                        "Unknown LLM provider: '{}'. Available: {:?}",
                        provider,
                        registry.keys().collect::<Vec<_>>()
                    ),
                })?;
        constructor(config)
    }

    /// Register a new LLM provider constructor
    pub fn register<F>(&self, name: &str, constructor: F)
    where
        F: Fn(&LlmConfig) -> Result<Box<dyn LlmProvider>> + Send + Sync + 'static,
    {
        self.registry
            .write()
            .expect("Failed to write to registry")
            .insert(name.to_string(), Box::new(constructor));
    }

    /// List all registered provider names
    pub fn available_providers(&self) -> Vec<String> {
        self.registry
            .read()
            .expect("Failed to read registry")
            .keys()
            .cloned()
            .collect()
    }
}

impl Default for LlmFactory {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use memorus_core::traits::{LlmResponse, Message, ToolChoice, ToolDefinition};

    /// Local mock LLM provider for factory tests
    struct TestLlmProvider {
        model_name: String,
    }

    impl TestLlmProvider {
        fn new(model: &str) -> Self {
            Self {
                model_name: model.to_string(),
            }
        }
    }

    #[async_trait]
    impl LlmProvider for TestLlmProvider {
        async fn generate_response(
            &self,
            _messages: &[Message],
            _tools: Option<&[ToolDefinition]>,
            _tool_choice: Option<ToolChoice>,
        ) -> memorus_core::error::Result<LlmResponse> {
            Ok(LlmResponse::Text("test".to_string()))
        }

        fn model(&self) -> &str {
            &self.model_name
        }
    }

    fn builtin_count() -> usize {
        let mut count = 0;
        #[cfg(feature = "openai-compatible")]
        {
            count += 10;
        }
        #[cfg(feature = "anthropic")]
        {
            count += 1;
        }
        #[cfg(feature = "google-gemini")]
        {
            count += 2; // "google-gemini" and "gemini" aliases
        }
        #[cfg(feature = "azure-openai")]
        {
            count += 1;
        }
        #[cfg(feature = "aws-bedrock")]
        {
            count += 1;
        }
        count
    }

    #[test]
    fn test_factory_new() {
        let factory = LlmFactory::new();
        assert_eq!(factory.available_providers().len(), builtin_count());
    }

    #[test]
    fn test_factory_unknown_provider() {
        let factory = LlmFactory::new();
        let config = LlmConfig {
            provider: "nonexistent".to_string(),
            model: "test".to_string(),
            ..Default::default()
        };
        let result = factory.create("nonexistent", &config);
        match result {
            Err(e) => assert!(e.to_string().contains("nonexistent")),
            Ok(_) => panic!("Expected error for unknown provider"),
        }
    }

    #[test]
    fn test_factory_register_and_list() {
        let factory = LlmFactory::new();
        factory.register("mock", |_config: &LlmConfig| {
            Ok(Box::new(TestLlmProvider::new("default")))
        });

        let providers = factory.available_providers();
        assert_eq!(providers.len(), builtin_count() + 1);
        assert!(providers.contains(&"mock".to_string()));
    }

    #[test]
    fn test_factory_register_and_create() {
        let factory = LlmFactory::new();
        factory.register("mock", |config: &LlmConfig| {
            Ok(Box::new(TestLlmProvider::new(&config.model)))
        });

        let config = LlmConfig {
            provider: "mock".to_string(),
            model: "test-model".to_string(),
            ..Default::default()
        };
        let provider = factory.create("mock", &config).unwrap();
        assert_eq!(provider.model(), "test-model");
    }

    #[test]
    fn test_factory_default() {
        let factory = LlmFactory::default();
        assert_eq!(factory.available_providers().len(), builtin_count());
    }
}
