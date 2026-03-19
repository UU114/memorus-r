//! OpenAI-compatible LLM provider adapter.
//!
//! Supports any provider exposing an OpenAI-compatible chat completions API,
//! including OpenAI, Groq, Together, DeepSeek, xAI, Ollama, and others.

use std::pin::Pin;
use std::time::Duration;

use async_trait::async_trait;
use futures_core::Stream;
use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{
    ContentPart, FinishReason, LlmConfig, LlmProvider, LlmResponse, LlmStream, Message,
    MessageContent, MessageRole, StreamChunk, ToolCall, ToolChoice, ToolDefinition,
};

use crate::llm::stream_utils;
use reqwest::Client;
use serde_json::{json, Value};
use tracing::{debug, warn};

/// Return the default base URL for a known provider name.
fn default_base_url(provider: &str) -> &'static str {
    match provider {
        "openai" => "https://api.openai.com/v1",
        "groq" => "https://api.groq.com/openai/v1",
        "together" => "https://api.together.xyz/v1",
        "lmstudio" => "http://localhost:1234/v1",
        "deepseek" => "https://api.deepseek.com/v1",
        "xai" => "https://api.x.ai/v1",
        "sarvam" => "https://api.sarvam.ai/v1",
        "vllm" => "http://localhost:8000/v1",
        "ollama" => "http://localhost:11434/v1",
        "openrouter" => "https://openrouter.ai/api/v1",
        _ => "https://api.openai.com/v1",
    }
}

/// OpenAI-compatible LLM provider.
///
/// Works with any API endpoint that follows the OpenAI chat completions
/// request/response format.
pub struct OpenAiCompatibleLlm {
    client: Client,
    config: LlmConfig,
    base_url: String,
}

impl OpenAiCompatibleLlm {
    /// Create a new provider instance from the given config.
    pub fn new(config: &LlmConfig) -> Result<Self> {
        let base_url = config
            .base_url
            .clone()
            .unwrap_or_else(|| default_base_url(&config.provider).to_string());

        let timeout_secs = config
            .extra
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .unwrap_or(60);

        let mut client_builder = Client::builder()
            .timeout(Duration::from_secs(timeout_secs));

        if let Some(proxy_url) = &config.http_proxy {
            let proxy = reqwest::Proxy::all(proxy_url).map_err(|e| MemoryError::LlmError {
                source: Some(Box::new(e)),
                message: format!("Invalid proxy URL: {proxy_url}"),
            })?;
            client_builder = client_builder.proxy(proxy);
        }

        let client = client_builder.build().map_err(|e| MemoryError::LlmError {
            source: Some(Box::new(e)),
            message: "Failed to build HTTP client".to_string(),
        })?;

        Ok(Self {
            client,
            config: config.clone(),
            base_url,
        })
    }

    /// Build the JSON request body for the chat completions endpoint.
    pub(crate) fn build_request_body(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Value {
        let is_reasoning = self.is_reasoning_model();
        let converted_messages = self.convert_messages(messages, is_reasoning);

        let mut body = json!({
            "model": self.config.model,
            "messages": converted_messages,
        });

        if is_reasoning {
            // Reasoning models use max_completion_tokens, not max_tokens
            if let Some(max) = self.config.max_tokens {
                body["max_completion_tokens"] = json!(max);
            }
            // Omit temperature and top_p for reasoning models
        } else {
            if let Some(temp) = self.config.temperature {
                body["temperature"] = json!(temp);
            }
            if let Some(top_p) = self.config.top_p {
                body["top_p"] = json!(top_p);
            }
            if let Some(max) = self.config.max_tokens {
                body["max_tokens"] = json!(max);
            }
        }

        if let Some(tools_slice) = tools {
            if !tools_slice.is_empty() {
                body["tools"] = self.convert_tools(tools_slice);
            }
        }

        if let Some(choice) = tool_choice {
            body["tool_choice"] = self.convert_tool_choice(choice);
        }

        // Pass through response_format from extra config
        if let Some(fmt) = self.config.extra.get("response_format") {
            body["response_format"] = fmt.clone();
        }

        body
    }

    /// Convert internal messages to OpenAI-format JSON values.
    pub(crate) fn convert_messages(&self, messages: &[Message], is_reasoning: bool) -> Vec<Value> {
        messages
            .iter()
            .map(|msg| {
                let role = if is_reasoning && msg.role == MessageRole::System {
                    // Reasoning models do not support system messages; convert to user
                    "user"
                } else {
                    match msg.role {
                        MessageRole::System => "system",
                        MessageRole::User => "user",
                        MessageRole::Assistant => "assistant",
                        MessageRole::Tool => "tool",
                    }
                };

                let content = match &msg.content {
                    MessageContent::Text(text) => json!(text),
                    MessageContent::MultiModal(parts) => {
                        let converted: Vec<Value> = parts
                            .iter()
                            .map(|part| match part {
                                ContentPart::Text(text) => json!({
                                    "type": "text",
                                    "text": text,
                                }),
                                ContentPart::ImageUrl { url } => json!({
                                    "type": "image_url",
                                    "image_url": { "url": url },
                                }),
                                ContentPart::ImageBase64 { media_type, data } => json!({
                                    "type": "image_url",
                                    "image_url": {
                                        "url": format!("data:{media_type};base64,{data}")
                                    },
                                }),
                            })
                            .collect();
                        json!(converted)
                    }
                };

                let mut obj = json!({
                    "role": role,
                    "content": content,
                });

                if let Some(tc_id) = &msg.tool_call_id {
                    obj["tool_call_id"] = json!(tc_id);
                }

                if let Some(tool_calls) = &msg.tool_calls {
                    let tc_json: Vec<Value> = tool_calls
                        .iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments.to_string(),
                                }
                            })
                        })
                        .collect();
                    obj["tool_calls"] = json!(tc_json);
                }

                obj
            })
            .collect()
    }

    /// Convert tool definitions to OpenAI tools format.
    pub(crate) fn convert_tools(&self, tools: &[ToolDefinition]) -> Value {
        let tools_json: Vec<Value> = tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    }
                })
            })
            .collect();
        json!(tools_json)
    }

    /// Convert a ToolChoice enum to OpenAI tool_choice JSON.
    pub(crate) fn convert_tool_choice(&self, choice: ToolChoice) -> Value {
        match choice {
            ToolChoice::Auto => json!("auto"),
            ToolChoice::None => json!("none"),
            ToolChoice::Required => json!("required"),
            ToolChoice::Named(name) => json!({
                "type": "function",
                "function": { "name": name }
            }),
        }
    }

    /// Parse a chat completion response JSON into an LlmResponse.
    pub(crate) fn parse_response(body: &Value) -> Result<LlmResponse> {
        let choices = body["choices"]
            .as_array()
            .ok_or_else(|| MemoryError::LlmError {
                source: None,
                message: format!("Missing 'choices' in response: {body}"),
            })?;

        let first = choices.first().ok_or_else(|| MemoryError::LlmError {
            source: None,
            message: "Empty 'choices' array in response".to_string(),
        })?;

        let message = &first["message"];

        // Check for tool calls first
        if let Some(tool_calls) = message["tool_calls"].as_array() {
            if !tool_calls.is_empty() {
                let parsed: Vec<ToolCall> = tool_calls
                    .iter()
                    .filter_map(|tc| {
                        let id = tc["id"].as_str()?.to_string();
                        let name = tc["function"]["name"].as_str()?.to_string();
                        let args_str = tc["function"]["arguments"].as_str()?;
                        let arguments: Value = serde_json::from_str(args_str).ok()?;
                        Some(ToolCall {
                            id,
                            name,
                            arguments,
                        })
                    })
                    .collect();

                if !parsed.is_empty() {
                    return Ok(LlmResponse::ToolCalls(parsed));
                }
            }
        }

        // Fall back to text content
        let content = message["content"]
            .as_str()
            .unwrap_or("")
            .to_string();

        Ok(LlmResponse::Text(content))
    }

    /// Generate a streaming response. Returns an SSE stream of text deltas.
    pub async fn generate_response_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<String>> + Send>>> {
        let mut body = self.build_request_body(messages, tools, tool_choice);
        body["stream"] = json!(true);

        let url = format!("{}/chat/completions", self.base_url);

        let mut req = self.client.post(&url).json(&body);

        if let Some(key) = &self.config.api_key {
            req = req.bearer_auth(key);
        }

        let response = req.send().await.map_err(|e| MemoryError::LlmError {
            source: Some(Box::new(e)),
            message: "Streaming request failed".to_string(),
        })?;

        let status = response.status();
        if !status.is_success() {
            let error_body = response.text().await.unwrap_or_default();
            return Err(MemoryError::LlmError {
                source: None,
                message: format!("HTTP {status}: {error_body}"),
            });
        }

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<String>>(32);

        let mut byte_stream = response.bytes_stream();

        tokio::spawn(async move {
            use tokio_stream::StreamExt as _;
            let mut buffer = String::new();

            while let Some(chunk_result) = byte_stream.next().await {
                match chunk_result {
                    Ok(bytes) => {
                        let text = match std::str::from_utf8(&bytes) {
                            Ok(t) => t,
                            Err(_) => {
                                let _ = tx
                                    .send(Err(MemoryError::LlmError {
                                        source: None,
                                        message: "Invalid UTF-8 in stream".to_string(),
                                    }))
                                    .await;
                                return;
                            }
                        };
                        buffer.push_str(text);

                        // Process complete lines from the buffer
                        while let Some(pos) = buffer.find('\n') {
                            let line = buffer[..pos].trim().to_string();
                            buffer = buffer[pos + 1..].to_string();

                            if line.is_empty() {
                                continue;
                            }
                            if line == "data: [DONE]" {
                                return;
                            }
                            if let Some(data) = line.strip_prefix("data: ") {
                                if let Ok(parsed) = serde_json::from_str::<Value>(data) {
                                    if let Some(content) =
                                        parsed["choices"][0]["delta"]["content"].as_str()
                                    {
                                        if tx.send(Ok(content.to_string())).await.is_err() {
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        let _ = tx
                            .send(Err(MemoryError::LlmError {
                                source: Some(Box::new(e)),
                                message: "Stream read error".to_string(),
                            }))
                            .await;
                        return;
                    }
                }
            }

            // Process any remaining data in the buffer
            let trimmed = buffer.trim();
            if !trimmed.is_empty() && trimmed != "data: [DONE]" {
                if let Some(data) = trimmed.strip_prefix("data: ") {
                    if let Ok(parsed) = serde_json::from_str::<Value>(data) {
                        if let Some(content) = parsed["choices"][0]["delta"]["content"].as_str() {
                            let _ = tx.send(Ok(content.to_string())).await;
                        }
                    }
                }
            }
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}

#[async_trait]
impl LlmProvider for OpenAiCompatibleLlm {
    async fn generate_response(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Result<LlmResponse> {
        let body = self.build_request_body(messages, tools, tool_choice);
        let url = format!("{}/chat/completions", self.base_url);

        debug!(url = %url, model = %self.config.model, "Sending chat completion request");

        let mut req = self.client.post(&url).json(&body);

        if let Some(key) = &self.config.api_key {
            req = req.bearer_auth(key);
        }

        let response = req.send().await.map_err(|e| MemoryError::LlmError {
            source: Some(Box::new(e)),
            message: format!("Request to {} failed", url),
        })?;

        let status = response.status();
        if !status.is_success() {
            let error_body = response.text().await.unwrap_or_default();
            warn!(status = %status, body = %error_body, "LLM API error");
            return Err(MemoryError::LlmError {
                source: None,
                message: format!("HTTP {status}: {error_body}"),
            });
        }

        let response_body: Value = response.json().await.map_err(|e| MemoryError::LlmError {
            source: Some(Box::new(e)),
            message: "Failed to parse response JSON".to_string(),
        })?;

        Self::parse_response(&response_body)
    }

    fn model(&self) -> &str {
        &self.config.model
    }

    fn supports_vision(&self) -> bool {
        self.config.enable_vision
    }

    async fn generate_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Result<LlmStream> {
        let mut body = self.build_request_body(messages, tools, tool_choice);
        body["stream"] = json!(true);
        // Request usage info in streaming mode (OpenAI extension)
        body["stream_options"] = json!({"include_usage": true});

        let url = format!("{}/chat/completions", self.base_url);

        let mut req = self.client.post(&url).json(&body);

        if let Some(key) = &self.config.api_key {
            req = req.bearer_auth(key);
        }

        let response = req.send().await.map_err(|e| MemoryError::LlmError {
            source: Some(Box::new(e)),
            message: "Streaming request failed".to_string(),
        })?;

        let status = response.status();
        if !status.is_success() {
            let error_body = response.text().await.unwrap_or_default();
            return Err(MemoryError::LlmError {
                source: None,
                message: format!("HTTP {status}: {error_body}"),
            });
        }

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<StreamChunk>>(32);

        let mut byte_stream = response.bytes_stream();

        tokio::spawn(async move {
            use tokio_stream::StreamExt as _;
            let mut buffer = String::new();
            let mut last_usage: Option<memorus_core::traits::Usage> = None;
            let mut last_finish_reason: Option<FinishReason> = None;

            while let Some(chunk_result) = byte_stream.next().await {
                match chunk_result {
                    Ok(bytes) => {
                        let text = match std::str::from_utf8(&bytes) {
                            Ok(t) => t,
                            Err(_) => {
                                let _ = tx
                                    .send(Err(MemoryError::LlmError {
                                        source: None,
                                        message: "Invalid UTF-8 in stream".to_string(),
                                    }))
                                    .await;
                                return;
                            }
                        };
                        buffer.push_str(text);

                        while let Some(pos) = buffer.find('\n') {
                            let line = buffer[..pos].trim().to_string();
                            buffer = buffer[pos + 1..].to_string();

                            if line.is_empty() {
                                continue;
                            }
                            if line == "data: [DONE]" {
                                // Emit Done chunk
                                let _ = tx
                                    .send(Ok(StreamChunk::Done {
                                        finish_reason: last_finish_reason.take(),
                                        usage: last_usage.take(),
                                    }))
                                    .await;
                                return;
                            }
                            if let Some(data) = line.strip_prefix("data: ") {
                                if let Ok(parsed) = serde_json::from_str::<Value>(data) {
                                    // Extract usage if present
                                    if let Some(u) = stream_utils::extract_openai_usage(&parsed) {
                                        last_usage = Some(u);
                                    }

                                    let choice = &parsed["choices"][0];

                                    // Extract finish_reason
                                    if let Some(reason) = choice["finish_reason"].as_str() {
                                        last_finish_reason =
                                            Some(stream_utils::map_openai_finish_reason(reason));
                                    }

                                    let delta = &choice["delta"];

                                    // Text delta
                                    if let Some(content) = delta["content"].as_str() {
                                        if !content.is_empty()
                                            && tx
                                                .send(Ok(StreamChunk::Text(
                                                    content.to_string(),
                                                )))
                                                .await
                                                .is_err()
                                        {
                                            return;
                                        }
                                    }

                                    // Tool call deltas
                                    if let Some(tool_calls) = delta["tool_calls"].as_array() {
                                        for tc in tool_calls {
                                            let index =
                                                tc["index"].as_u64().unwrap_or(0) as usize;
                                            let id = tc["id"]
                                                .as_str()
                                                .map(|s| s.to_string());
                                            let name = tc["function"]["name"]
                                                .as_str()
                                                .map(|s| s.to_string());
                                            let args_delta = tc["function"]["arguments"]
                                                .as_str()
                                                .unwrap_or("")
                                                .to_string();

                                            if tx
                                                .send(Ok(StreamChunk::ToolCallDelta {
                                                    index,
                                                    id,
                                                    name,
                                                    arguments_delta: args_delta,
                                                }))
                                                .await
                                                .is_err()
                                            {
                                                return;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        let _ = tx
                            .send(Err(MemoryError::LlmError {
                                source: Some(Box::new(e)),
                                message: "Stream read error".to_string(),
                            }))
                            .await;
                        return;
                    }
                }
            }

            // Stream ended without [DONE] — emit Done anyway
            let _ = tx
                .send(Ok(StreamChunk::Done {
                    finish_reason: last_finish_reason.take(),
                    usage: last_usage.take(),
                }))
                .await;
        });

        let inner = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(Box::pin(stream_utils::TimeoutStream::new(inner)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn make_config(provider: &str, model: &str) -> LlmConfig {
        LlmConfig {
            provider: provider.to_string(),
            model: model.to_string(),
            api_key: Some("test-key".to_string()),
            ..Default::default()
        }
    }

    #[test]
    fn test_default_base_urls() {
        assert_eq!(default_base_url("openai"), "https://api.openai.com/v1");
        assert_eq!(
            default_base_url("groq"),
            "https://api.groq.com/openai/v1"
        );
        assert_eq!(
            default_base_url("together"),
            "https://api.together.xyz/v1"
        );
        assert_eq!(default_base_url("lmstudio"), "http://localhost:1234/v1");
        assert_eq!(
            default_base_url("deepseek"),
            "https://api.deepseek.com/v1"
        );
        assert_eq!(default_base_url("xai"), "https://api.x.ai/v1");
        assert_eq!(default_base_url("sarvam"), "https://api.sarvam.ai/v1");
        assert_eq!(default_base_url("vllm"), "http://localhost:8000/v1");
        assert_eq!(default_base_url("ollama"), "http://localhost:11434/v1");
        assert_eq!(
            default_base_url("openrouter"),
            "https://openrouter.ai/api/v1"
        );
        // Unknown provider falls back to OpenAI
        assert_eq!(
            default_base_url("unknown"),
            "https://api.openai.com/v1"
        );
    }

    #[test]
    fn test_new_with_default_config() {
        let config = make_config("openai", "gpt-4o");
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();
        assert_eq!(llm.base_url, "https://api.openai.com/v1");
        assert_eq!(llm.model(), "gpt-4o");
    }

    #[test]
    fn test_new_with_custom_base_url() {
        let config = LlmConfig {
            provider: "custom".to_string(),
            model: "my-model".to_string(),
            base_url: Some("http://my-server:9000/v1".to_string()),
            ..Default::default()
        };
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();
        assert_eq!(llm.base_url, "http://my-server:9000/v1");
    }

    #[test]
    fn test_new_with_custom_timeout() {
        let mut extra = HashMap::new();
        extra.insert("timeout_secs".to_string(), json!(120));
        let config = LlmConfig {
            provider: "openai".to_string(),
            model: "gpt-4o".to_string(),
            extra,
            ..Default::default()
        };
        // Should construct without error
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();
        assert_eq!(llm.model(), "gpt-4o");
    }

    #[test]
    fn test_build_request_body_basic() {
        let config = LlmConfig {
            provider: "openai".to_string(),
            model: "gpt-4o".to_string(),
            temperature: Some(0.7),
            max_tokens: Some(1024),
            top_p: Some(0.9),
            ..Default::default()
        };
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();
        let messages = vec![
            Message::system("Be helpful."),
            Message::user("Hello"),
        ];

        let body = llm.build_request_body(&messages, None, None);

        assert_eq!(body["model"], "gpt-4o");
        assert_eq!(body["messages"].as_array().unwrap().len(), 2);
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][1]["role"], "user");
        assert_eq!(body["messages"][1]["content"], "Hello");
        let temp = body["temperature"].as_f64().unwrap();
        assert!((temp - 0.7).abs() < 0.001);
        assert_eq!(body["max_tokens"], 1024);
        let top_p = body["top_p"].as_f64().unwrap();
        assert!((top_p - 0.9).abs() < 0.001);
        // No tools or tool_choice
        assert!(body.get("tools").is_none());
        assert!(body.get("tool_choice").is_none());
    }

    #[test]
    fn test_build_request_body_reasoning_model() {
        let config = LlmConfig {
            provider: "openai".to_string(),
            model: "o3-mini".to_string(),
            temperature: Some(0.5),
            max_tokens: Some(2048),
            top_p: Some(0.8),
            ..Default::default()
        };
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();
        let messages = vec![
            Message::system("System prompt."),
            Message::user("Question"),
        ];

        let body = llm.build_request_body(&messages, None, None);

        assert_eq!(body["model"], "o3-mini");
        // Reasoning model: system messages become user messages
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "System prompt.");
        // Reasoning model: no temperature, no top_p
        assert!(body.get("temperature").is_none());
        assert!(body.get("top_p").is_none());
        // Reasoning model: max_completion_tokens instead of max_tokens
        assert_eq!(body["max_completion_tokens"], 2048);
        assert!(body.get("max_tokens").is_none());
    }

    #[test]
    fn test_build_request_body_with_tools() {
        let config = make_config("openai", "gpt-4o");
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();
        let messages = vec![Message::user("Search for cats")];
        let tools = vec![ToolDefinition {
            name: "search".to_string(),
            description: "Search the web".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string" }
                }
            }),
        }];

        let body = llm.build_request_body(
            &messages,
            Some(&tools),
            Some(ToolChoice::Auto),
        );

        let tools_arr = body["tools"].as_array().unwrap();
        assert_eq!(tools_arr.len(), 1);
        assert_eq!(tools_arr[0]["type"], "function");
        assert_eq!(tools_arr[0]["function"]["name"], "search");
        assert_eq!(body["tool_choice"], "auto");
    }

    #[test]
    fn test_convert_messages() {
        let config = make_config("openai", "gpt-4o");
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();
        let messages = vec![
            Message::system("System prompt"),
            Message::user("Hello"),
            Message::assistant("Hi there"),
            Message::tool("call-1", r#"{"result":"ok"}"#),
        ];

        let converted = llm.convert_messages(&messages, false);

        assert_eq!(converted.len(), 4);
        assert_eq!(converted[0]["role"], "system");
        assert_eq!(converted[0]["content"], "System prompt");
        assert_eq!(converted[1]["role"], "user");
        assert_eq!(converted[1]["content"], "Hello");
        assert_eq!(converted[2]["role"], "assistant");
        assert_eq!(converted[2]["content"], "Hi there");
        assert_eq!(converted[3]["role"], "tool");
        assert_eq!(converted[3]["tool_call_id"], "call-1");
    }

    #[test]
    fn test_convert_messages_with_tool_calls() {
        let config = make_config("openai", "gpt-4o");
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();

        let msg = Message {
            role: MessageRole::Assistant,
            content: MessageContent::Text(String::new()),
            tool_call_id: None,
            tool_calls: Some(vec![ToolCall {
                id: "call-abc".to_string(),
                name: "get_weather".to_string(),
                arguments: json!({"city": "Tokyo"}),
            }]),
        };

        let converted = llm.convert_messages(&[msg], false);
        let tc = &converted[0]["tool_calls"][0];
        assert_eq!(tc["id"], "call-abc");
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "get_weather");
    }

    #[test]
    fn test_convert_tool_choice() {
        let config = make_config("openai", "gpt-4o");
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();

        assert_eq!(llm.convert_tool_choice(ToolChoice::Auto), json!("auto"));
        assert_eq!(llm.convert_tool_choice(ToolChoice::None), json!("none"));
        assert_eq!(
            llm.convert_tool_choice(ToolChoice::Required),
            json!("required")
        );

        let named = llm.convert_tool_choice(ToolChoice::Named("my_func".to_string()));
        assert_eq!(named["type"], "function");
        assert_eq!(named["function"]["name"], "my_func");
    }

    #[test]
    fn test_parse_text_response() {
        let response_json = json!({
            "id": "chatcmpl-abc",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello, how can I help?"
                },
                "finish_reason": "stop"
            }]
        });

        let result = OpenAiCompatibleLlm::parse_response(&response_json).unwrap();
        match result {
            LlmResponse::Text(text) => assert_eq!(text, "Hello, how can I help?"),
            LlmResponse::ToolCalls(_) => panic!("Expected text response"),
        }
    }

    #[test]
    fn test_parse_tool_call_response() {
        let response_json = json!({
            "id": "chatcmpl-xyz",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call-123",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"city\":\"Tokyo\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });

        let result = OpenAiCompatibleLlm::parse_response(&response_json).unwrap();
        match result {
            LlmResponse::ToolCalls(calls) => {
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].id, "call-123");
                assert_eq!(calls[0].name, "get_weather");
                assert_eq!(calls[0].arguments, json!({"city": "Tokyo"}));
            }
            LlmResponse::Text(_) => panic!("Expected tool calls response"),
        }
    }

    #[test]
    fn test_parse_response_missing_choices() {
        let bad_json = json!({"id": "abc"});
        let result = OpenAiCompatibleLlm::parse_response(&bad_json);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("choices"));
    }

    #[test]
    fn test_parse_response_empty_choices() {
        let bad_json = json!({"choices": []});
        let result = OpenAiCompatibleLlm::parse_response(&bad_json);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("Empty"));
    }

    #[test]
    fn test_parse_response_null_content() {
        let response_json = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null
                }
            }]
        });

        let result = OpenAiCompatibleLlm::parse_response(&response_json).unwrap();
        match result {
            LlmResponse::Text(text) => assert_eq!(text, ""),
            LlmResponse::ToolCalls(_) => panic!("Expected text response"),
        }
    }

    #[test]
    fn test_build_request_body_with_response_format() {
        let mut extra = HashMap::new();
        extra.insert(
            "response_format".to_string(),
            json!({"type": "json_object"}),
        );
        let config = LlmConfig {
            provider: "openai".to_string(),
            model: "gpt-4o".to_string(),
            extra,
            ..Default::default()
        };
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();
        let messages = vec![Message::user("Give me JSON")];

        let body = llm.build_request_body(&messages, None, None);
        assert_eq!(body["response_format"]["type"], "json_object");
    }

    #[test]
    fn test_supports_vision() {
        let config = LlmConfig {
            provider: "openai".to_string(),
            model: "gpt-4o".to_string(),
            enable_vision: true,
            ..Default::default()
        };
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();
        assert!(llm.supports_vision());

        let config2 = make_config("openai", "gpt-4o");
        let llm2 = OpenAiCompatibleLlm::new(&config2).unwrap();
        assert!(!llm2.supports_vision());
    }

    #[test]
    fn test_factory_registers_all_providers() {
        use crate::llm::LlmFactory;

        let factory = LlmFactory::new();
        let providers = factory.available_providers();
        let expected = [
            "openai", "groq", "together", "lmstudio", "deepseek", "xai", "sarvam", "vllm",
            "ollama", "openrouter",
        ];
        for name in &expected {
            assert!(
                providers.contains(&name.to_string()),
                "Provider '{name}' should be registered"
            );
        }
        assert!(providers.len() >= expected.len());
    }

    #[test]
    fn test_factory_creates_openai_provider() {
        use crate::llm::LlmFactory;

        let factory = LlmFactory::new();
        let config = make_config("openai", "gpt-4o");
        let provider = factory.create("openai", &config).unwrap();
        assert_eq!(provider.model(), "gpt-4o");
    }

    #[test]
    fn test_convert_multimodal_messages() {
        let config = make_config("openai", "gpt-4o");
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();
        let msg = Message {
            role: MessageRole::User,
            content: MessageContent::MultiModal(vec![
                ContentPart::Text("Describe this image".to_string()),
                ContentPart::ImageUrl {
                    url: "https://example.com/img.png".to_string(),
                },
            ]),
            tool_call_id: None,
            tool_calls: None,
        };

        let converted = llm.convert_messages(&[msg], false);
        let content = &converted[0]["content"];
        assert!(content.is_array());
        let parts = content.as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[0]["text"], "Describe this image");
        assert_eq!(parts[1]["type"], "image_url");
        assert_eq!(
            parts[1]["image_url"]["url"],
            "https://example.com/img.png"
        );
    }

    #[test]
    fn test_convert_base64_image() {
        let config = make_config("openai", "gpt-4o");
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();
        let msg = Message {
            role: MessageRole::User,
            content: MessageContent::MultiModal(vec![ContentPart::ImageBase64 {
                media_type: "image/png".to_string(),
                data: "iVBOR...".to_string(),
            }]),
            tool_call_id: None,
            tool_calls: None,
        };

        let converted = llm.convert_messages(&[msg], false);
        let url = converted[0]["content"][0]["image_url"]["url"]
            .as_str()
            .unwrap();
        assert!(url.starts_with("data:image/png;base64,"));
    }

    // Integration tests requiring real API keys
    #[tokio::test]
    #[ignore]
    async fn test_integration_openai_chat() {
        let config = LlmConfig {
            provider: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            api_key: std::env::var("OPENAI_API_KEY").ok(),
            ..Default::default()
        };
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();
        let messages = vec![Message::user("Say hello in one word.")];
        let result = llm.generate_response(&messages, None, None).await;
        assert!(result.is_ok(), "API call should succeed: {result:?}");
    }

    #[tokio::test]
    #[ignore]
    async fn test_integration_streaming() {
        let config = LlmConfig {
            provider: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            api_key: std::env::var("OPENAI_API_KEY").ok(),
            ..Default::default()
        };
        let llm = OpenAiCompatibleLlm::new(&config).unwrap();
        let messages = vec![Message::user("Count from 1 to 5.")];
        let stream_result = llm
            .generate_response_stream(&messages, None, None)
            .await;
        assert!(
            stream_result.is_ok(),
            "Stream creation should succeed"
        );
    }
}
