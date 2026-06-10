use std::collections::HashMap;
use std::pin::Pin;

use async_trait::async_trait;
use futures_core::Stream;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::Result;

/// Role of a message in a conversation
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

/// Content of a message, either plain text or multimodal
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    MultiModal(Vec<ContentPart>),
}

/// A part of multimodal content
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ContentPart {
    #[serde(rename = "text")]
    Text(String),
    #[serde(rename = "image_url")]
    ImageUrl { url: String },
    #[serde(rename = "image_base64")]
    ImageBase64 { media_type: String, data: String },
}

/// A single message in a conversation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: MessageRole,
    pub content: MessageContent,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

impl Message {
    /// Create a system message
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::System,
            content: MessageContent::Text(content.into()),
            tool_call_id: None,
            tool_calls: None,
        }
    }

    /// Create a user message
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::User,
            content: MessageContent::Text(content.into()),
            tool_call_id: None,
            tool_calls: None,
        }
    }

    /// Create an assistant message
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::Assistant,
            content: MessageContent::Text(content.into()),
            tool_call_id: None,
            tool_calls: None,
        }
    }

    /// Create a tool response message
    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::Tool,
            content: MessageContent::Text(content.into()),
            tool_call_id: Some(tool_call_id.into()),
            tool_calls: None,
        }
    }
}

/// Definition of a tool that can be called by the LLM
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// A tool call requested by the LLM
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// How the LLM should choose which tool to call
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

/// Response from an LLM provider
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum LlmResponse {
    Text(String),
    ToolCalls(Vec<ToolCall>),
}

/// Configuration for an LLM provider
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LlmConfig {
    pub provider: String,
    /// Provider model id. Defaults to empty when absent so Python-era /
    /// mem0-style `[memory.llm]` blocks carrying only `provider` still
    /// deserialize (the deleted local `LlmConfig` had `model: Option<String>`).
    #[serde(default)]
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub enable_vision: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_proxy: Option<String>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub extra: HashMap<String, Value>,
}

// ---------------------------------------------------------------------------
// Streaming types
// ---------------------------------------------------------------------------

/// Incremental chunk emitted during streaming generation.
#[derive(Debug, Clone)]
pub enum StreamChunk {
    /// Incremental text content
    Text(String),

    /// Tool call delta (accumulate across chunks)
    ToolCallDelta {
        index: usize,
        id: Option<String>,
        name: Option<String>,
        arguments_delta: String,
    },

    /// Stream completion marker
    Done {
        finish_reason: Option<FinishReason>,
        usage: Option<Usage>,
    },
}

/// Unified finish reason across all providers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// Normal completion
    Stop,
    /// LLM wants to invoke tool(s)
    ToolCalls,
    /// Hit max_tokens limit
    Length,
    /// Safety / content-policy filter (Gemini-specific)
    Safety,
    /// Any other provider-specific reason
    Other(String),
}

/// Token usage statistics (optional, not all providers report in streaming).
#[derive(Debug, Clone, Default)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// A boxed, pinned stream of `StreamChunk` results.
pub type LlmStream = Pin<Box<dyn Stream<Item = Result<StreamChunk>> + Send>>;

// ---------------------------------------------------------------------------
// LlmProvider trait
// ---------------------------------------------------------------------------

/// Unified LLM provider abstraction.
/// All LLM backends implement this trait.
#[async_trait]
pub trait LlmProvider: Send + Sync {
    /// Generate a response given conversation messages, optional tools, and tool choice
    async fn generate_response(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Result<LlmResponse>;

    /// Return the model identifier
    fn model(&self) -> &str;

    /// Check if this is a reasoning model (o1, o3, gpt-5 prefix)
    fn is_reasoning_model(&self) -> bool {
        let m = self.model();
        m.starts_with("o1") || m.starts_with("o3") || m.starts_with("gpt-5")
    }

    /// Whether this provider supports vision/image inputs
    fn supports_vision(&self) -> bool {
        false
    }

    /// Whether this provider supports streaming responses
    fn supports_streaming(&self) -> bool {
        true
    }

    /// Whether this provider supports tool/function calling
    fn supports_tool_calling(&self) -> bool {
        true
    }

    /// Generate a streaming response.
    ///
    /// Default implementation falls back to `generate_response()` and wraps
    /// the result as a single-chunk stream followed by a `Done` marker.
    async fn generate_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Result<LlmStream> {
        let response = self.generate_response(messages, tools, tool_choice).await?;
        let chunks: Vec<Result<StreamChunk>> = match response {
            LlmResponse::Text(text) => vec![
                Ok(StreamChunk::Text(text)),
                Ok(StreamChunk::Done {
                    finish_reason: Some(FinishReason::Stop),
                    usage: None,
                }),
            ],
            LlmResponse::ToolCalls(calls) => {
                let mut v: Vec<Result<StreamChunk>> = Vec::new();
                for (i, call) in calls.iter().enumerate() {
                    v.push(Ok(StreamChunk::ToolCallDelta {
                        index: i,
                        id: Some(call.id.clone()),
                        name: Some(call.name.clone()),
                        arguments_delta: call.arguments.to_string(),
                    }));
                }
                v.push(Ok(StreamChunk::Done {
                    finish_reason: Some(FinishReason::ToolCalls),
                    usage: None,
                }));
                v
            }
        };
        Ok(Box::pin(VecStream { items: chunks.into() }))
    }
}

/// A simple stream that yields items from a `VecDeque`.
///
/// Used by the default `generate_stream()` fallback implementation.
struct VecStream<T> {
    items: std::collections::VecDeque<T>,
}

impl<T: Unpin> Stream for VecStream<T> {
    type Item = T;

    fn poll_next(
        mut self: Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        std::task::Poll::Ready(self.items.pop_front())
    }
}

#[cfg(test)]
pub mod mock {
    use super::*;

    /// Mock LLM provider for testing, returns a fixed text response
    pub struct MockLlmProvider {
        model_name: String,
        response_text: String,
        should_fail: bool,
    }

    impl MockLlmProvider {
        pub fn new() -> Self {
            Self {
                model_name: "mock-model".to_string(),
                response_text: "Mock response".to_string(),
                should_fail: false,
            }
        }

        pub fn with_response(mut self, response: impl Into<String>) -> Self {
            self.response_text = response.into();
            self
        }

        pub fn with_model(mut self, model: impl Into<String>) -> Self {
            self.model_name = model.into();
            self
        }

        /// Configure this mock to return an error on generate_response.
        pub fn with_failure(mut self) -> Self {
            self.should_fail = true;
            self
        }
    }

    impl Default for MockLlmProvider {
        fn default() -> Self {
            Self::new()
        }
    }

    #[async_trait]
    impl LlmProvider for MockLlmProvider {
        async fn generate_response(
            &self,
            _messages: &[Message],
            _tools: Option<&[ToolDefinition]>,
            _tool_choice: Option<ToolChoice>,
        ) -> Result<LlmResponse> {
            if self.should_fail {
                return Err(crate::error::MemoryError::LlmError {
                    source: None,
                    message: "Mock LLM failure".to_string(),
                });
            }
            Ok(LlmResponse::Text(self.response_text.clone()))
        }

        fn model(&self) -> &str {
            &self.model_name
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::mock::MockLlmProvider;

    // Compile-time Send + Sync verification
    fn _assert_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<Box<dyn LlmProvider>>();
        assert_sync::<Box<dyn LlmProvider>>();
    }

    #[test]
    fn test_message_system() {
        let msg = Message::system("You are a helpful assistant.");
        assert_eq!(msg.role, MessageRole::System);
        assert!(matches!(&msg.content, MessageContent::Text(t) if t == "You are a helpful assistant."));
        assert!(msg.tool_call_id.is_none());
        assert!(msg.tool_calls.is_none());
    }

    #[test]
    fn test_message_user() {
        let msg = Message::user("Hello");
        assert_eq!(msg.role, MessageRole::User);
        assert!(matches!(&msg.content, MessageContent::Text(t) if t == "Hello"));
    }

    #[test]
    fn test_message_assistant() {
        let msg = Message::assistant("Hi there!");
        assert_eq!(msg.role, MessageRole::Assistant);
        assert!(matches!(&msg.content, MessageContent::Text(t) if t == "Hi there!"));
    }

    #[test]
    fn test_message_tool() {
        let msg = Message::tool("call-123", r#"{"result": 42}"#);
        assert_eq!(msg.role, MessageRole::Tool);
        assert_eq!(msg.tool_call_id.as_deref(), Some("call-123"));
        assert!(matches!(&msg.content, MessageContent::Text(t) if t.contains("42")));
    }

    #[test]
    fn test_is_reasoning_model() {
        let mock_o1 = MockLlmProvider::new().with_model("o1-preview");
        assert!(mock_o1.is_reasoning_model());

        let mock_o3 = MockLlmProvider::new().with_model("o3-mini");
        assert!(mock_o3.is_reasoning_model());

        let mock_gpt5 = MockLlmProvider::new().with_model("gpt-5-turbo");
        assert!(mock_gpt5.is_reasoning_model());

        let mock_gpt4 = MockLlmProvider::new().with_model("gpt-4o");
        assert!(!mock_gpt4.is_reasoning_model());

        let mock_claude = MockLlmProvider::new().with_model("claude-3-opus");
        assert!(!mock_claude.is_reasoning_model());
    }

    #[test]
    fn test_default_capabilities() {
        let mock = MockLlmProvider::new();
        assert!(!mock.supports_vision());
        assert!(mock.supports_streaming());
        assert!(mock.supports_tool_calling());
    }

    #[tokio::test]
    async fn test_mock_llm_provider() {
        let provider = MockLlmProvider::new().with_response("Hello, world!");
        let messages = vec![Message::user("Hi")];
        let response = provider
            .generate_response(&messages, None, None)
            .await
            .unwrap();
        match response {
            LlmResponse::Text(text) => assert_eq!(text, "Hello, world!"),
            LlmResponse::ToolCalls(_) => panic!("Expected text response"),
        }
    }

    #[tokio::test]
    async fn test_mock_default_response() {
        let provider = MockLlmProvider::new();
        assert_eq!(provider.model(), "mock-model");

        let messages = vec![
            Message::system("Be concise."),
            Message::user("What is 1+1?"),
        ];
        let response = provider
            .generate_response(&messages, None, None)
            .await
            .unwrap();
        match response {
            LlmResponse::Text(text) => assert_eq!(text, "Mock response"),
            LlmResponse::ToolCalls(_) => panic!("Expected text response"),
        }
    }

    #[test]
    fn test_llm_config_default() {
        let config = LlmConfig::default();
        assert!(config.provider.is_empty());
        assert!(config.model.is_empty());
        assert!(config.api_key.is_none());
        assert!(config.base_url.is_none());
        assert!(config.temperature.is_none());
        assert!(config.max_tokens.is_none());
        assert!(config.top_p.is_none());
        assert!(!config.enable_vision);
        assert!(config.http_proxy.is_none());
        assert!(config.extra.is_empty());
    }

    #[test]
    fn test_llm_config_serialize() {
        let config = LlmConfig {
            provider: "openai".to_string(),
            model: "gpt-4o".to_string(),
            api_key: Some("sk-test".to_string()),
            temperature: Some(0.7),
            ..Default::default()
        };
        let json = serde_json::to_value(&config).unwrap();
        assert_eq!(json["provider"], "openai");
        assert_eq!(json["model"], "gpt-4o");
        let temp = json["temperature"].as_f64().unwrap();
        assert!((temp - 0.7).abs() < 0.001);
    }

    #[test]
    fn test_tool_definition_serialize() {
        let tool = ToolDefinition {
            name: "search".to_string(),
            description: "Search the web".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string" }
                }
            }),
        };
        let json = serde_json::to_value(&tool).unwrap();
        assert_eq!(json["name"], "search");
    }

    #[test]
    fn test_message_role_serde() {
        let role = MessageRole::Assistant;
        let json = serde_json::to_string(&role).unwrap();
        assert_eq!(json, "\"assistant\"");

        let deserialized: MessageRole = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized, MessageRole::Assistant);
    }
}
