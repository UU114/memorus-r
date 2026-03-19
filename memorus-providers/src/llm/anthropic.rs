//! Anthropic Claude LLM provider adapter.
//!
//! Supports Anthropic's Messages API (`/v1/messages`), handling the unique
//! format differences from OpenAI: system prompt as a top-level parameter,
//! `tool_use` content blocks, and Server-Sent Events streaming.

use std::pin::Pin;
use std::time::Duration;

use async_trait::async_trait;
use futures_core::Stream;
use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{
    ContentPart, LlmConfig, LlmProvider, LlmResponse, LlmStream, Message, MessageContent,
    MessageRole, StreamChunk, ToolCall, ToolChoice, ToolDefinition,
};

use crate::llm::stream_utils;
use reqwest::Client;
use serde_json::{json, Value};
use tracing::{debug, warn};

const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
const API_VERSION: &str = "2023-06-01";
const DEFAULT_MAX_TOKENS: u32 = 4096;

/// Anthropic Claude LLM provider.
///
/// Implements the `LlmProvider` trait for Anthropic's Messages API,
/// with full support for tool use, vision, and streaming.
pub struct AnthropicLlmProvider {
    client: Client,
    config: LlmConfig,
    base_url: String,
}

impl AnthropicLlmProvider {
    /// Create a new Anthropic provider instance from the given config.
    pub fn new(config: &LlmConfig) -> Result<Self> {
        let base_url = config
            .base_url
            .as_deref()
            .unwrap_or(DEFAULT_BASE_URL)
            .trim_end_matches('/')
            .to_string();

        let timeout_secs = config
            .extra
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .unwrap_or(120);

        let mut client_builder = Client::builder().timeout(Duration::from_secs(timeout_secs));

        if let Some(proxy_url) = &config.http_proxy {
            let proxy = reqwest::Proxy::all(proxy_url).map_err(|e| MemoryError::LlmError {
                source: Some(Box::new(e)),
                message: format!("Invalid proxy URL: {proxy_url}"),
            })?;
            client_builder = client_builder.proxy(proxy);
        }

        let client = client_builder
            .build()
            .map_err(|e| MemoryError::LlmError {
                source: Some(Box::new(e)),
                message: "Failed to build HTTP client".to_string(),
            })?;

        Ok(Self {
            client,
            config: config.clone(),
            base_url,
        })
    }

    /// Extract system prompts from messages and return them separately.
    ///
    /// Anthropic requires system prompts as a top-level `system` parameter,
    /// not inside the messages array. Multiple system messages are concatenated.
    fn extract_system_prompt(messages: &[Message]) -> (Option<String>, Vec<&Message>) {
        let mut system = None;
        let mut filtered = Vec::new();

        for msg in messages {
            if msg.role == MessageRole::System {
                let text = match &msg.content {
                    MessageContent::Text(t) => t.clone(),
                    MessageContent::MultiModal(parts) => parts
                        .iter()
                        .filter_map(|p| match p {
                            ContentPart::Text(t) => Some(t.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n"),
                };
                system = Some(match system {
                    Some(existing) => format!("{existing}\n\n{text}"),
                    None => text,
                });
            } else {
                filtered.push(msg);
            }
        }

        (system, filtered)
    }

    /// Convert internal messages to Anthropic Messages API format.
    ///
    /// Handles:
    /// - Tool role messages converted to `tool_result` content blocks inside user messages
    /// - Consecutive same-role messages merged (Anthropic requires alternating user/assistant)
    /// - MultiModal content converted to Anthropic content block format
    fn convert_messages(messages: &[&Message]) -> Vec<Value> {
        let mut result: Vec<Value> = Vec::new();

        for msg in messages {
            let (role, content) = match msg.role {
                MessageRole::System => {
                    // Should have been filtered out by extract_system_prompt
                    continue;
                }
                MessageRole::Tool => {
                    // Tool results become user messages with tool_result content blocks
                    let tool_use_id = msg.tool_call_id.as_deref().unwrap_or("unknown");
                    let text = match &msg.content {
                        MessageContent::Text(t) => t.clone(),
                        MessageContent::MultiModal(parts) => parts
                            .iter()
                            .filter_map(|p| match p {
                                ContentPart::Text(t) => Some(t.as_str()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n"),
                    };
                    let content = json!([{
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": text,
                    }]);
                    ("user", content)
                }
                MessageRole::User => {
                    let content = Self::convert_message_content(&msg.content);
                    ("user", content)
                }
                MessageRole::Assistant => {
                    // If assistant message has tool_calls, convert to Anthropic format
                    if let Some(tool_calls) = &msg.tool_calls {
                        if !tool_calls.is_empty() {
                            let mut blocks: Vec<Value> = Vec::new();
                            // Include text content if present
                            let text = match &msg.content {
                                MessageContent::Text(t) if !t.is_empty() => Some(t.clone()),
                                _ => None,
                            };
                            if let Some(text) = text {
                                blocks.push(json!({"type": "text", "text": text}));
                            }
                            // Add tool_use blocks
                            for tc in tool_calls {
                                blocks.push(json!({
                                    "type": "tool_use",
                                    "id": tc.id,
                                    "name": tc.name,
                                    "input": tc.arguments,
                                }));
                            }
                            ("assistant", json!(blocks))
                        } else {
                            let content = Self::convert_message_content(&msg.content);
                            ("assistant", content)
                        }
                    } else {
                        let content = Self::convert_message_content(&msg.content);
                        ("assistant", content)
                    }
                }
            };

            // Merge consecutive messages with the same role (Anthropic requires alternation)
            if let Some(last) = result.last_mut() {
                if last["role"].as_str() == Some(role) {
                    // Merge content arrays
                    let existing = last.get_mut("content").unwrap();
                    if let (Some(existing_arr), Some(new_arr)) =
                        (existing.as_array_mut(), content.as_array())
                    {
                        existing_arr.extend(new_arr.iter().cloned());
                        continue;
                    } else if let Some(existing_str) = existing.as_str() {
                        // Convert string content to array and merge
                        let mut arr = vec![json!({"type": "text", "text": existing_str})];
                        if let Some(new_arr) = content.as_array() {
                            arr.extend(new_arr.iter().cloned());
                        } else if let Some(new_str) = content.as_str() {
                            arr.push(json!({"type": "text", "text": new_str}));
                        }
                        *existing = json!(arr);
                        continue;
                    }
                }
            }

            result.push(json!({
                "role": role,
                "content": content,
            }));
        }

        result
    }

    /// Convert MessageContent to Anthropic content format.
    fn convert_message_content(content: &MessageContent) -> Value {
        match content {
            MessageContent::Text(text) => json!(text),
            MessageContent::MultiModal(parts) => {
                let blocks: Vec<Value> = parts
                    .iter()
                    .map(|part| match part {
                        ContentPart::Text(text) => json!({"type": "text", "text": text}),
                        ContentPart::ImageBase64 { media_type, data } => json!({
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": data,
                            }
                        }),
                        ContentPart::ImageUrl { url } => json!({
                            "type": "image",
                            "source": {
                                "type": "url",
                                "url": url,
                            }
                        }),
                    })
                    .collect();
                json!(blocks)
            }
        }
    }

    /// Convert tool definitions to Anthropic tools format.
    ///
    /// OpenAI format: `{"type": "function", "function": {"name": ..., "parameters": ...}}`
    /// Anthropic format: `{"name": ..., "description": ..., "input_schema": ...}`
    fn convert_tools(tools: &[ToolDefinition]) -> Value {
        let tools_json: Vec<Value> = tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                })
            })
            .collect();
        json!(tools_json)
    }

    /// Convert ToolChoice to Anthropic tool_choice format.
    ///
    /// - Auto -> `{"type": "auto"}`
    /// - None -> None (omit tool_choice)
    /// - Required -> `{"type": "any"}`
    /// - Named(name) -> `{"type": "tool", "name": "..."}`
    fn convert_tool_choice(choice: &ToolChoice) -> Option<Value> {
        match choice {
            ToolChoice::Auto => Some(json!({"type": "auto"})),
            ToolChoice::None => None, // Omit tool_choice entirely
            ToolChoice::Required => Some(json!({"type": "any"})),
            ToolChoice::Named(name) => Some(json!({"type": "tool", "name": name})),
        }
    }

    /// Build the JSON request body for the Anthropic Messages API.
    fn build_request_body(
        &self,
        system: Option<&str>,
        messages: &[Value],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Value {
        let mut body = json!({
            "model": self.config.model,
            "max_tokens": self.config.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
            "messages": messages,
        });

        if let Some(sys) = system {
            body["system"] = json!(sys);
        }

        if let Some(temp) = self.config.temperature {
            body["temperature"] = json!(temp);
        }

        if let Some(top_p) = self.config.top_p {
            body["top_p"] = json!(top_p);
        }

        if let Some(tools_slice) = tools {
            if !tools_slice.is_empty() {
                body["tools"] = Self::convert_tools(tools_slice);
            }
        }

        if let Some(choice) = tool_choice {
            if let Some(tc_val) = Self::convert_tool_choice(&choice) {
                body["tool_choice"] = tc_val;
            }
        }

        body
    }

    /// Build request headers for the Anthropic API.
    fn build_request(
        &self,
        body: &Value,
    ) -> reqwest::RequestBuilder {
        let url = format!("{}/v1/messages", self.base_url);

        let mut req = self
            .client
            .post(&url)
            .header("content-type", "application/json")
            .header("anthropic-version", API_VERSION)
            .json(body);

        if let Some(key) = &self.config.api_key {
            req = req.header("x-api-key", key.as_str());
        }

        // Support anthropic-beta header from extra config
        if let Some(beta) = self.config.extra.get("anthropic-beta") {
            if let Some(beta_str) = beta.as_str() {
                req = req.header("anthropic-beta", beta_str);
            }
        }

        req
    }

    /// Parse a non-streaming Anthropic Messages API response.
    fn parse_response(body: &Value) -> Result<LlmResponse> {
        // Check for API error response
        if body.get("type").and_then(|t| t.as_str()) == Some("error") {
            let error_type = body["error"]["type"].as_str().unwrap_or("unknown");
            let error_msg = body["error"]["message"]
                .as_str()
                .unwrap_or("Unknown error");
            return Err(MemoryError::LlmError {
                source: None,
                message: format!("Anthropic API error ({error_type}): {error_msg}"),
            });
        }

        let content = body["content"]
            .as_array()
            .ok_or_else(|| MemoryError::LlmError {
                source: None,
                message: format!("Missing 'content' array in response: {body}"),
            })?;

        // Collect tool_use blocks
        let tool_calls: Vec<ToolCall> = content
            .iter()
            .filter(|block| block["type"].as_str() == Some("tool_use"))
            .filter_map(|block| {
                let id = block["id"].as_str()?.to_string();
                let name = block["name"].as_str()?.to_string();
                let arguments = block["input"].clone();
                Some(ToolCall {
                    id,
                    name,
                    arguments,
                })
            })
            .collect();

        if !tool_calls.is_empty() {
            return Ok(LlmResponse::ToolCalls(tool_calls));
        }

        // Collect text blocks
        let text: String = content
            .iter()
            .filter(|block| block["type"].as_str() == Some("text"))
            .filter_map(|block| block["text"].as_str())
            .collect::<Vec<_>>()
            .join("");

        Ok(LlmResponse::Text(text))
    }

    /// Generate a streaming response using Server-Sent Events.
    ///
    /// Returns a stream of text deltas. Handles the Anthropic SSE event types:
    /// `message_start`, `content_block_start`, `content_block_delta`,
    /// `message_delta`, `message_stop`.
    pub async fn generate_response_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<String>> + Send>>> {
        let (system, filtered) = Self::extract_system_prompt(messages);
        let converted = Self::convert_messages(&filtered);

        let mut body =
            self.build_request_body(system.as_deref(), &converted, tools, tool_choice);
        body["stream"] = json!(true);

        let req = self.build_request(&body);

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

                            if let Some(data) = line.strip_prefix("data: ") {
                                if let Ok(parsed) = serde_json::from_str::<Value>(data) {
                                    let event_type =
                                        parsed["type"].as_str().unwrap_or("");
                                    match event_type {
                                        "content_block_delta" => {
                                            // Text delta
                                            if let Some(text) =
                                                parsed["delta"]["text"].as_str()
                                            {
                                                if tx
                                                    .send(Ok(text.to_string()))
                                                    .await
                                                    .is_err()
                                                {
                                                    return;
                                                }
                                            }
                                        }
                                        "message_stop" => {
                                            return;
                                        }
                                        "error" => {
                                            let msg = parsed["error"]["message"]
                                                .as_str()
                                                .unwrap_or("Stream error");
                                            let _ = tx
                                                .send(Err(MemoryError::LlmError {
                                                    source: None,
                                                    message: msg.to_string(),
                                                }))
                                                .await;
                                            return;
                                        }
                                        // message_start, content_block_start,
                                        // content_block_stop, message_delta, ping
                                        _ => {}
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
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}

#[async_trait]
impl LlmProvider for AnthropicLlmProvider {
    async fn generate_response(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Result<LlmResponse> {
        let (system, filtered) = Self::extract_system_prompt(messages);
        let converted = Self::convert_messages(&filtered);

        let body =
            self.build_request_body(system.as_deref(), &converted, tools, tool_choice);

        debug!(
            url = %format!("{}/v1/messages", self.base_url),
            model = %self.config.model,
            "Sending Anthropic Messages API request"
        );

        let req = self.build_request(&body);

        let response = req.send().await.map_err(|e| MemoryError::LlmError {
            source: Some(Box::new(e)),
            message: format!("Request to {}/v1/messages failed", self.base_url),
        })?;

        let status = response.status();
        if !status.is_success() {
            let error_body = response.text().await.unwrap_or_default();
            warn!(status = %status, body = %error_body, "Anthropic API error");
            return Err(MemoryError::LlmError {
                source: None,
                message: format!("HTTP {status}: {error_body}"),
            });
        }

        let response_body: Value = response.json().await.map_err(|e| MemoryError::LlmError {
            source: Some(Box::new(e)),
            message: "Failed to parse Anthropic response JSON".to_string(),
        })?;

        Self::parse_response(&response_body)
    }

    fn model(&self) -> &str {
        &self.config.model
    }

    fn is_reasoning_model(&self) -> bool {
        self.config.model.contains("opus")
    }

    fn supports_vision(&self) -> bool {
        true
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    fn supports_tool_calling(&self) -> bool {
        true
    }

    async fn generate_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Result<LlmStream> {
        let (system, filtered) = Self::extract_system_prompt(messages);
        let converted = Self::convert_messages(&filtered);

        let mut body =
            self.build_request_body(system.as_deref(), &converted, tools, tool_choice);
        body["stream"] = json!(true);

        let req = self.build_request(&body);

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
            let mut accumulated_usage: Option<memorus_core::traits::Usage> = None;
            let mut current_tool_index: usize = 0;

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

                            // Anthropic SSE has "event: ..." lines; we only
                            // need the "data: ..." lines that follow.
                            if let Some(data) = line.strip_prefix("data: ") {
                                if let Ok(parsed) = serde_json::from_str::<Value>(data) {
                                    let event_type =
                                        parsed["type"].as_str().unwrap_or("");
                                    match event_type {
                                        "message_start" => {
                                            // Extract initial usage
                                            if let Some(u) =
                                                stream_utils::extract_anthropic_usage(&parsed)
                                            {
                                                accumulated_usage = Some(u);
                                            }
                                        }
                                        "content_block_start" => {
                                            // Check if this is a tool_use block
                                            let cb = &parsed["content_block"];
                                            if cb["type"].as_str() == Some("tool_use") {
                                                let id = cb["id"]
                                                    .as_str()
                                                    .map(|s| s.to_string());
                                                let name = cb["name"]
                                                    .as_str()
                                                    .map(|s| s.to_string());
                                                let idx = parsed["index"]
                                                    .as_u64()
                                                    .unwrap_or(current_tool_index as u64)
                                                    as usize;
                                                current_tool_index = idx + 1;

                                                if tx
                                                    .send(Ok(StreamChunk::ToolCallDelta {
                                                        index: idx,
                                                        id,
                                                        name,
                                                        arguments_delta: String::new(),
                                                    }))
                                                    .await
                                                    .is_err()
                                                {
                                                    return;
                                                }
                                            }
                                        }
                                        "content_block_delta" => {
                                            let delta = &parsed["delta"];
                                            let delta_type =
                                                delta["type"].as_str().unwrap_or("");

                                            match delta_type {
                                                "text_delta" => {
                                                    if let Some(text) =
                                                        delta["text"].as_str()
                                                    {
                                                        if tx
                                                            .send(Ok(StreamChunk::Text(
                                                                text.to_string(),
                                                            )))
                                                            .await
                                                            .is_err()
                                                        {
                                                            return;
                                                        }
                                                    }
                                                }
                                                "input_json_delta" => {
                                                    let partial_json = delta
                                                        ["partial_json"]
                                                        .as_str()
                                                        .unwrap_or("")
                                                        .to_string();
                                                    let idx = parsed["index"]
                                                        .as_u64()
                                                        .unwrap_or(0)
                                                        as usize;

                                                    if tx
                                                        .send(Ok(
                                                            StreamChunk::ToolCallDelta {
                                                                index: idx,
                                                                id: None,
                                                                name: None,
                                                                arguments_delta: partial_json,
                                                            },
                                                        ))
                                                        .await
                                                        .is_err()
                                                    {
                                                        return;
                                                    }
                                                }
                                                _ => {}
                                            }
                                        }
                                        "message_delta" => {
                                            // Contains stop_reason + usage update
                                            let stop_reason = parsed["delta"]["stop_reason"]
                                                .as_str()
                                                .map(
                                                    stream_utils::map_anthropic_finish_reason,
                                                );

                                            // Update usage from delta
                                            if let Some(out_tokens) =
                                                parsed["usage"]["output_tokens"].as_u64()
                                            {
                                                if let Some(ref mut u) = accumulated_usage {
                                                    u.completion_tokens = out_tokens as u32;
                                                    u.total_tokens =
                                                        u.prompt_tokens + u.completion_tokens;
                                                }
                                            }

                                            let _ = tx
                                                .send(Ok(StreamChunk::Done {
                                                    finish_reason: stop_reason,
                                                    usage: accumulated_usage.take(),
                                                }))
                                                .await;
                                        }
                                        "message_stop" => {
                                            return;
                                        }
                                        "error" => {
                                            let msg = parsed["error"]["message"]
                                                .as_str()
                                                .unwrap_or("Stream error");
                                            let _ = tx
                                                .send(Err(MemoryError::LlmError {
                                                    source: None,
                                                    message: msg.to_string(),
                                                }))
                                                .await;
                                            return;
                                        }
                                        // ping, content_block_stop
                                        _ => {}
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

            // Stream ended without message_stop
            let _ = tx
                .send(Ok(StreamChunk::Done {
                    finish_reason: None,
                    usage: accumulated_usage.take(),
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

    fn make_config(model: &str) -> LlmConfig {
        LlmConfig {
            provider: "anthropic".to_string(),
            model: model.to_string(),
            api_key: Some("sk-ant-test-key".to_string()),
            ..Default::default()
        }
    }

    #[test]
    fn test_new_default_base_url() {
        let config = make_config("claude-sonnet-4-6-20250514");
        let provider = AnthropicLlmProvider::new(&config).unwrap();
        assert_eq!(provider.base_url, "https://api.anthropic.com");
        assert_eq!(provider.model(), "claude-sonnet-4-6-20250514");
    }

    #[test]
    fn test_new_custom_base_url() {
        let config = LlmConfig {
            provider: "anthropic".to_string(),
            model: "claude-sonnet-4-6-20250514".to_string(),
            base_url: Some("https://my-proxy.example.com/".to_string()),
            ..Default::default()
        };
        let provider = AnthropicLlmProvider::new(&config).unwrap();
        // Trailing slash should be trimmed
        assert_eq!(provider.base_url, "https://my-proxy.example.com");
    }

    #[test]
    fn test_new_custom_timeout() {
        let mut extra = HashMap::new();
        extra.insert("timeout_secs".to_string(), json!(300));
        let config = LlmConfig {
            provider: "anthropic".to_string(),
            model: "claude-sonnet-4-6-20250514".to_string(),
            extra,
            ..Default::default()
        };
        let provider = AnthropicLlmProvider::new(&config).unwrap();
        assert_eq!(provider.model(), "claude-sonnet-4-6-20250514");
    }

    #[test]
    fn test_extract_system_prompt_single() {
        let messages = vec![
            Message::system("You are a helpful assistant."),
            Message::user("Hello"),
        ];
        let (system, filtered) = AnthropicLlmProvider::extract_system_prompt(&messages);
        assert_eq!(system.as_deref(), Some("You are a helpful assistant."));
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].role, MessageRole::User);
    }

    #[test]
    fn test_extract_system_prompt_multiple() {
        let messages = vec![
            Message::system("Instruction 1."),
            Message::system("Instruction 2."),
            Message::user("Hello"),
        ];
        let (system, filtered) = AnthropicLlmProvider::extract_system_prompt(&messages);
        assert_eq!(
            system.as_deref(),
            Some("Instruction 1.\n\nInstruction 2.")
        );
        assert_eq!(filtered.len(), 1);
    }

    #[test]
    fn test_extract_system_prompt_none() {
        let messages = vec![Message::user("Hello")];
        let (system, filtered) = AnthropicLlmProvider::extract_system_prompt(&messages);
        assert!(system.is_none());
        assert_eq!(filtered.len(), 1);
    }

    #[test]
    fn test_convert_messages_basic() {
        let messages = vec![Message::user("Hello"), Message::assistant("Hi there!")];
        let refs: Vec<&Message> = messages.iter().collect();
        let converted = AnthropicLlmProvider::convert_messages(&refs);

        assert_eq!(converted.len(), 2);
        assert_eq!(converted[0]["role"], "user");
        assert_eq!(converted[0]["content"], "Hello");
        assert_eq!(converted[1]["role"], "assistant");
        assert_eq!(converted[1]["content"], "Hi there!");
    }

    #[test]
    fn test_convert_messages_tool_result() {
        let messages = vec![Message::tool("toolu_abc", r#"{"result": 42}"#)];
        let refs: Vec<&Message> = messages.iter().collect();
        let converted = AnthropicLlmProvider::convert_messages(&refs);

        assert_eq!(converted.len(), 1);
        assert_eq!(converted[0]["role"], "user");
        let content = converted[0]["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "tool_result");
        assert_eq!(content[0]["tool_use_id"], "toolu_abc");
        assert_eq!(content[0]["content"], r#"{"result": 42}"#);
    }

    #[test]
    fn test_convert_messages_assistant_with_tool_calls() {
        let msg = Message {
            role: MessageRole::Assistant,
            content: MessageContent::Text(String::new()),
            tool_call_id: None,
            tool_calls: Some(vec![ToolCall {
                id: "toolu_123".to_string(),
                name: "get_weather".to_string(),
                arguments: json!({"city": "Tokyo"}),
            }]),
        };
        let refs: Vec<&Message> = vec![&msg];
        let converted = AnthropicLlmProvider::convert_messages(&refs);

        assert_eq!(converted[0]["role"], "assistant");
        let content = converted[0]["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "tool_use");
        assert_eq!(content[0]["id"], "toolu_123");
        assert_eq!(content[0]["name"], "get_weather");
        assert_eq!(content[0]["input"]["city"], "Tokyo");
    }

    #[test]
    fn test_convert_messages_merge_consecutive_user() {
        // Anthropic requires alternating user/assistant. Consecutive user
        // messages (e.g., user + tool_result) must be merged.
        let messages = vec![
            Message::user("Hello"),
            Message::tool("toolu_abc", "result data"),
        ];
        let refs: Vec<&Message> = messages.iter().collect();
        let converted = AnthropicLlmProvider::convert_messages(&refs);

        // Both should be merged into a single "user" message
        assert_eq!(converted.len(), 1);
        assert_eq!(converted[0]["role"], "user");
        let content = converted[0]["content"].as_array().unwrap();
        // First element is the text content from the user message
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[0]["text"], "Hello");
        // Second element is the tool_result
        assert_eq!(content[1]["type"], "tool_result");
    }

    #[test]
    fn test_convert_tools() {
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
        let converted = AnthropicLlmProvider::convert_tools(&tools);
        let arr = converted.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["name"], "search");
        assert_eq!(arr[0]["description"], "Search the web");
        assert_eq!(arr[0]["input_schema"]["type"], "object");
        // Ensure it does NOT have OpenAI "function" wrapper
        assert!(arr[0].get("function").is_none());
        assert!(arr[0].get("type").is_none());
    }

    #[test]
    fn test_convert_tool_choice_auto() {
        let result = AnthropicLlmProvider::convert_tool_choice(&ToolChoice::Auto);
        assert_eq!(result, Some(json!({"type": "auto"})));
    }

    #[test]
    fn test_convert_tool_choice_none() {
        let result = AnthropicLlmProvider::convert_tool_choice(&ToolChoice::None);
        assert!(result.is_none());
    }

    #[test]
    fn test_convert_tool_choice_required() {
        let result = AnthropicLlmProvider::convert_tool_choice(&ToolChoice::Required);
        assert_eq!(result, Some(json!({"type": "any"})));
    }

    #[test]
    fn test_convert_tool_choice_named() {
        let result =
            AnthropicLlmProvider::convert_tool_choice(&ToolChoice::Named("my_func".to_string()));
        assert_eq!(result, Some(json!({"type": "tool", "name": "my_func"})));
    }

    #[test]
    fn test_build_request_body_basic() {
        let config = LlmConfig {
            provider: "anthropic".to_string(),
            model: "claude-sonnet-4-6-20250514".to_string(),
            temperature: Some(0.7),
            max_tokens: Some(2048),
            top_p: Some(0.9),
            ..Default::default()
        };
        let provider = AnthropicLlmProvider::new(&config).unwrap();

        let messages = vec![json!({"role": "user", "content": "Hello"})];

        let body =
            provider.build_request_body(Some("Be helpful."), &messages, None, None);

        assert_eq!(body["model"], "claude-sonnet-4-6-20250514");
        assert_eq!(body["max_tokens"], 2048);
        assert_eq!(body["system"], "Be helpful.");
        let temp = body["temperature"].as_f64().unwrap();
        assert!((temp - 0.7).abs() < 0.001);
        let top_p = body["top_p"].as_f64().unwrap();
        assert!((top_p - 0.9).abs() < 0.001);
        assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn test_build_request_body_default_max_tokens() {
        let config = make_config("claude-sonnet-4-6-20250514");
        let provider = AnthropicLlmProvider::new(&config).unwrap();
        let messages = vec![json!({"role": "user", "content": "Hello"})];

        let body = provider.build_request_body(None, &messages, None, None);

        // max_tokens should default to 4096
        assert_eq!(body["max_tokens"], DEFAULT_MAX_TOKENS);
        // system should not be present
        assert!(body.get("system").is_none());
    }

    #[test]
    fn test_build_request_body_with_tools() {
        let config = make_config("claude-sonnet-4-6-20250514");
        let provider = AnthropicLlmProvider::new(&config).unwrap();
        let messages = vec![json!({"role": "user", "content": "Search for cats"})];
        let tools = vec![ToolDefinition {
            name: "search".to_string(),
            description: "Search the web".to_string(),
            parameters: json!({"type": "object", "properties": {"query": {"type": "string"}}}),
        }];

        let body = provider.build_request_body(
            None,
            &messages,
            Some(&tools),
            Some(ToolChoice::Auto),
        );

        let tools_arr = body["tools"].as_array().unwrap();
        assert_eq!(tools_arr.len(), 1);
        assert_eq!(tools_arr[0]["name"], "search");
        assert_eq!(body["tool_choice"]["type"], "auto");
    }

    #[test]
    fn test_build_request_body_tool_choice_none_omitted() {
        let config = make_config("claude-sonnet-4-6-20250514");
        let provider = AnthropicLlmProvider::new(&config).unwrap();
        let messages = vec![json!({"role": "user", "content": "Hello"})];

        let body = provider.build_request_body(
            None,
            &messages,
            None,
            Some(ToolChoice::None),
        );

        // ToolChoice::None means omit tool_choice
        assert!(body.get("tool_choice").is_none());
    }

    #[test]
    fn test_parse_response_text() {
        let response = json!({
            "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
            "type": "message",
            "role": "assistant",
            "content": [{
                "type": "text",
                "text": "Hello, how can I help?"
            }],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 7}
        });

        let result = AnthropicLlmProvider::parse_response(&response).unwrap();
        match result {
            LlmResponse::Text(text) => assert_eq!(text, "Hello, how can I help?"),
            LlmResponse::ToolCalls(_) => panic!("Expected text response"),
        }
    }

    #[test]
    fn test_parse_response_tool_use() {
        let response = json!({
            "id": "msg_01xyz",
            "type": "message",
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": "toolu_01A09q90qw90lq917835lqs136",
                "name": "get_weather",
                "input": {"location": "San Francisco, CA"}
            }],
            "stop_reason": "tool_use"
        });

        let result = AnthropicLlmProvider::parse_response(&response).unwrap();
        match result {
            LlmResponse::ToolCalls(calls) => {
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].id, "toolu_01A09q90qw90lq917835lqs136");
                assert_eq!(calls[0].name, "get_weather");
                assert_eq!(calls[0].arguments["location"], "San Francisco, CA");
            }
            LlmResponse::Text(_) => panic!("Expected tool calls response"),
        }
    }

    #[test]
    fn test_parse_response_mixed_text_and_tool_use() {
        let response = json!({
            "id": "msg_abc",
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me look that up."},
                {
                    "type": "tool_use",
                    "id": "toolu_xyz",
                    "name": "search",
                    "input": {"query": "weather today"}
                }
            ],
            "stop_reason": "tool_use"
        });

        let result = AnthropicLlmProvider::parse_response(&response).unwrap();
        // Tool calls take priority
        match result {
            LlmResponse::ToolCalls(calls) => {
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].name, "search");
            }
            LlmResponse::Text(_) => panic!("Expected tool calls when tool_use blocks present"),
        }
    }

    #[test]
    fn test_parse_response_error() {
        let response = json!({
            "type": "error",
            "error": {
                "type": "authentication_error",
                "message": "invalid x-api-key"
            }
        });

        let result = AnthropicLlmProvider::parse_response(&response);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("authentication_error"));
        assert!(err.contains("invalid x-api-key"));
    }

    #[test]
    fn test_parse_response_missing_content() {
        let response = json!({"id": "msg_abc"});
        let result = AnthropicLlmProvider::parse_response(&response);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("content"));
    }

    #[test]
    fn test_parse_response_empty_content() {
        let response = json!({
            "id": "msg_abc",
            "type": "message",
            "content": [],
            "stop_reason": "end_turn"
        });

        let result = AnthropicLlmProvider::parse_response(&response).unwrap();
        match result {
            LlmResponse::Text(text) => assert_eq!(text, ""),
            LlmResponse::ToolCalls(_) => panic!("Expected text response"),
        }
    }

    #[test]
    fn test_is_reasoning_model() {
        let config = make_config("claude-opus-4-0-20250514");
        let provider = AnthropicLlmProvider::new(&config).unwrap();
        assert!(provider.is_reasoning_model());

        let config2 = make_config("claude-sonnet-4-6-20250514");
        let provider2 = AnthropicLlmProvider::new(&config2).unwrap();
        assert!(!provider2.is_reasoning_model());
    }

    #[test]
    fn test_capabilities() {
        let config = make_config("claude-sonnet-4-6-20250514");
        let provider = AnthropicLlmProvider::new(&config).unwrap();
        assert!(provider.supports_vision());
        assert!(provider.supports_streaming());
        assert!(provider.supports_tool_calling());
    }

    #[test]
    fn test_convert_multimodal_content() {
        let content = MessageContent::MultiModal(vec![
            ContentPart::Text("Describe this image".to_string()),
            ContentPart::ImageBase64 {
                media_type: "image/png".to_string(),
                data: "iVBOR...".to_string(),
            },
            ContentPart::ImageUrl {
                url: "https://example.com/img.png".to_string(),
            },
        ]);

        let converted = AnthropicLlmProvider::convert_message_content(&content);
        let arr = converted.as_array().unwrap();
        assert_eq!(arr.len(), 3);

        assert_eq!(arr[0]["type"], "text");
        assert_eq!(arr[0]["text"], "Describe this image");

        assert_eq!(arr[1]["type"], "image");
        assert_eq!(arr[1]["source"]["type"], "base64");
        assert_eq!(arr[1]["source"]["media_type"], "image/png");
        assert_eq!(arr[1]["source"]["data"], "iVBOR...");

        assert_eq!(arr[2]["type"], "image");
        assert_eq!(arr[2]["source"]["type"], "url");
        assert_eq!(arr[2]["source"]["url"], "https://example.com/img.png");
    }

    #[test]
    fn test_full_tool_use_flow() {
        // Simulate a complete tool use conversation:
        // 1. User asks a question
        // 2. Assistant responds with tool_use
        // 3. User sends tool_result
        // 4. Check all messages convert correctly

        let user_msg = Message::user("What's the weather in Tokyo?");
        let assistant_msg = Message {
            role: MessageRole::Assistant,
            content: MessageContent::Text(String::new()),
            tool_call_id: None,
            tool_calls: Some(vec![ToolCall {
                id: "toolu_abc".to_string(),
                name: "get_weather".to_string(),
                arguments: json!({"city": "Tokyo"}),
            }]),
        };
        let tool_result = Message::tool("toolu_abc", r#"{"temp": 22, "condition": "sunny"}"#);

        let all_msgs = vec![user_msg, assistant_msg, tool_result];
        let (system, filtered) = AnthropicLlmProvider::extract_system_prompt(&all_msgs);
        assert!(system.is_none());
        assert_eq!(filtered.len(), 3);

        let converted = AnthropicLlmProvider::convert_messages(&filtered);
        assert_eq!(converted.len(), 3);

        // User message
        assert_eq!(converted[0]["role"], "user");

        // Assistant with tool_use
        assert_eq!(converted[1]["role"], "assistant");
        let asst_content = converted[1]["content"].as_array().unwrap();
        assert_eq!(asst_content[0]["type"], "tool_use");
        assert_eq!(asst_content[0]["name"], "get_weather");

        // Tool result (as user message)
        assert_eq!(converted[2]["role"], "user");
        let tool_content = converted[2]["content"].as_array().unwrap();
        assert_eq!(tool_content[0]["type"], "tool_result");
        assert_eq!(tool_content[0]["tool_use_id"], "toolu_abc");
    }

    // Integration tests requiring real API key
    #[tokio::test]
    #[ignore]
    async fn test_integration_anthropic_chat() {
        let config = LlmConfig {
            provider: "anthropic".to_string(),
            model: "claude-sonnet-4-6-20250514".to_string(),
            api_key: std::env::var("ANTHROPIC_API_KEY").ok(),
            ..Default::default()
        };
        let provider = AnthropicLlmProvider::new(&config).unwrap();
        let messages = vec![
            Message::system("You are a helpful assistant."),
            Message::user("Say hello in one word."),
        ];
        let result = provider.generate_response(&messages, None, None).await;
        assert!(result.is_ok(), "API call should succeed: {result:?}");
        if let Ok(LlmResponse::Text(text)) = &result {
            assert!(!text.is_empty(), "Response should not be empty");
        }
    }

    #[tokio::test]
    #[ignore]
    async fn test_integration_anthropic_tool_calling() {
        let config = LlmConfig {
            provider: "anthropic".to_string(),
            model: "claude-sonnet-4-6-20250514".to_string(),
            api_key: std::env::var("ANTHROPIC_API_KEY").ok(),
            ..Default::default()
        };
        let provider = AnthropicLlmProvider::new(&config).unwrap();

        let tools = vec![ToolDefinition {
            name: "get_weather".to_string(),
            description: "Get the current weather for a location".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "location": { "type": "string", "description": "City name" }
                },
                "required": ["location"]
            }),
        }];

        let messages = vec![
            Message::system("Use the get_weather tool when asked about weather."),
            Message::user("What's the weather in San Francisco?"),
        ];

        let result = provider
            .generate_response(&messages, Some(&tools), Some(ToolChoice::Auto))
            .await;
        assert!(result.is_ok(), "Tool calling should succeed: {result:?}");
    }

    #[tokio::test]
    #[ignore]
    async fn test_integration_anthropic_streaming() {
        let config = LlmConfig {
            provider: "anthropic".to_string(),
            model: "claude-sonnet-4-6-20250514".to_string(),
            api_key: std::env::var("ANTHROPIC_API_KEY").ok(),
            ..Default::default()
        };
        let provider = AnthropicLlmProvider::new(&config).unwrap();
        let messages = vec![Message::user("Count from 1 to 5.")];
        let stream_result = provider
            .generate_response_stream(&messages, None, None)
            .await;
        assert!(stream_result.is_ok(), "Stream creation should succeed");
    }

    #[tokio::test]
    #[ignore]
    async fn test_integration_anthropic_invalid_key() {
        let config = LlmConfig {
            provider: "anthropic".to_string(),
            model: "claude-sonnet-4-6-20250514".to_string(),
            api_key: Some("sk-ant-invalid-key".to_string()),
            ..Default::default()
        };
        let provider = AnthropicLlmProvider::new(&config).unwrap();
        let messages = vec![Message::user("Hello")];
        let result = provider.generate_response(&messages, None, None).await;
        assert!(result.is_err(), "Invalid key should fail");
    }
}
