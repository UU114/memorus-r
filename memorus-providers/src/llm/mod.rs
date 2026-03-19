pub mod factory;
pub use factory::LlmFactory;

#[cfg(any(
    feature = "openai-compatible",
    feature = "anthropic",
    feature = "google-gemini",
    feature = "azure-openai",
    feature = "aws-bedrock"
))]
pub mod stream_utils;

#[cfg(feature = "openai-compatible")]
pub mod openai_compatible;
#[cfg(feature = "openai-compatible")]
pub use openai_compatible::OpenAiCompatibleLlm;

#[cfg(feature = "anthropic")]
pub mod anthropic;
#[cfg(feature = "anthropic")]
pub use anthropic::AnthropicLlmProvider;

#[cfg(feature = "google-gemini")]
pub mod gemini;
#[cfg(feature = "google-gemini")]
pub use gemini::GeminiLlmProvider;

#[cfg(feature = "azure-openai")]
pub mod azure_openai;
#[cfg(feature = "azure-openai")]
pub use azure_openai::AzureOpenAiProvider;

#[cfg(feature = "aws-bedrock")]
pub mod bedrock;
#[cfg(feature = "aws-bedrock")]
pub use bedrock::BedrockLlmProvider;
