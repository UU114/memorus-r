//! Azure OpenAI LLM provider adapter.
//!
//! Supports Azure-hosted OpenAI models via the chat completions API.
//! The request/response format is identical to OpenAI, but the URL structure
//! uses deployment-based routing and authentication uses either an API Key
//! (`api-key` header) or Azure AD Bearer token.

use std::time::Duration;

use async_trait::async_trait;
use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{
    FinishReason, LlmConfig, LlmProvider, LlmResponse, LlmStream, Message, MessageContent,
    MessageRole, StreamChunk, ToolCall, ToolChoice, ToolDefinition,
};

use crate::llm::stream_utils;
use reqwest::Client;
use serde_json::{json, Value};
use tracing::{debug, warn};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const DEFAULT_API_VERSION: &str = "2024-08-01-preview";
const DEFAULT_TIMEOUT_SECS: u64 = 60;

// ---------------------------------------------------------------------------
// AzureOpenAiProvider
// ---------------------------------------------------------------------------

/// Azure OpenAI LLM provider.
///
/// Wraps Azure-hosted OpenAI deployments, supporting chat completions,
/// streaming (SSE), and tool calling with the same request/response format
/// as the standard OpenAI API.
pub struct AzureOpenAiProvider {
    client: Client,
    config: LlmConfig,
    resource_name: String,
    deployment_name: String,
    api_version: String,
    api_key: Option<String>,
    bearer_token: Option<String>,
}

impl std::fmt::Debug for AzureOpenAiProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AzureOpenAiProvider")
            .field("resource_name", &self.resource_name)
            .field("deployment_name", &self.deployment_name)
            .field("api_version", &self.api_version)
            .field("api_key", &self.api_key.as_ref().map(|_| "***"))
            .field("bearer_token", &self.bearer_token.as_ref().map(|_| "***"))
            .finish()
    }
}

impl AzureOpenAiProvider {
    /// Create a new Azure OpenAI provider instance from the given config.
    ///
    /// Required configuration:
    /// - `base_url`: `https://{resource}.openai.azure.com` (the resource name
    ///   is extracted from this URL), OR `extra.resource_name`.
    /// - `extra.deployment_name`: the Azure deployment name.
    /// - `api_key`: API Key authentication, OR `extra.bearer_token` for Azure AD.
    /// - `extra.api_version`: optional, defaults to `2024-08-01-preview`.
    pub fn new(config: &LlmConfig) -> Result<Self> {
        // Extract resource name: either from explicit extra field or from base_url
        let resource_name = config
            .extra
            .get("resource_name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| {
                // Try to parse from base_url like "https://myresource.openai.azure.com"
                config.base_url.as_ref().and_then(|url| {
                    let url = url.trim_end_matches('/');
                    url.strip_prefix("https://")
                        .and_then(|rest| rest.strip_suffix(".openai.azure.com"))
                        .map(|s| s.to_string())
                })
            })
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Azure OpenAI requires extra.resource_name or base_url \
                          (https://{resource}.openai.azure.com)"
                    .to_string(),
            })?;

        let deployment_name = config
            .extra
            .get("deployment_name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Azure OpenAI requires extra.deployment_name".to_string(),
            })?;

        let api_version = config
            .extra
            .get("api_version")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| DEFAULT_API_VERSION.to_string());

        let api_key = config.api_key.clone();
        let bearer_token = config
            .extra
            .get("bearer_token")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        if api_key.is_none() && bearer_token.is_none() {
            return Err(MemoryError::ConfigError {
                message: "Azure OpenAI requires api_key or extra.bearer_token".to_string(),
            });
        }

        let timeout_secs = config
            .extra
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .unwrap_or(DEFAULT_TIMEOUT_SECS);

        let mut client_builder = Client::builder().timeout(Duration::from_secs(timeout_secs));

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
            resource_name,
            deployment_name,
            api_version,
            api_key,
            bearer_token,
        })
    }

    /// Build the Azure OpenAI chat completions endpoint URL.
    fn endpoint(&self) -> String {
        format!(
            "https://{}.openai.azure.com/openai/deployments/{}/chat/completions?api-version={}",
            self.resource_name, self.deployment_name, self.api_version
        )
    }

    /// Add authentication headers to a request builder.
    fn apply_auth(
        &self,
        req: reqwest::RequestBuilder,
    ) -> reqwest::RequestBuilder {
        if let Some(key) = &self.api_key {
            req.header("api-key", key)
        } else if let Some(token) = &self.bearer_token {
            req.bearer_auth(token)
        } else {
            req
        }
    }

    /// Build the JSON request body (OpenAI-compatible format).
    fn build_request_body(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Value {
        let converted_messages = Self::convert_messages(messages);

        let mut body = json!({
            "messages": converted_messages,
        });

        if let Some(temp) = self.config.temperature {
            body["temperature"] = json!(temp);
        }
        if let Some(top_p) = self.config.top_p {
            body["top_p"] = json!(top_p);
        }
        if let Some(max) = self.config.max_tokens {
            body["max_tokens"] = json!(max);
        }

        if let Some(tools_slice) = tools {
            if !tools_slice.is_empty() {
                body["tools"] = Self::convert_tools(tools_slice);
            }
        }

        if let Some(choice) = tool_choice {
            body["tool_choice"] = Self::convert_tool_choice(choice);
        }

        // Pass through response_format from extra config
        if let Some(fmt) = self.config.extra.get("response_format") {
            body["response_format"] = fmt.clone();
        }

        body
    }

    /// Convert internal messages to OpenAI-format JSON values.
    fn convert_messages(messages: &[Message]) -> Vec<Value> {
        messages
            .iter()
            .map(|msg| {
                let role = match msg.role {
                    MessageRole::System => "system",
                    MessageRole::User => "user",
                    MessageRole::Assistant => "assistant",
                    MessageRole::Tool => "tool",
                };

                let content = match &msg.content {
                    MessageContent::Text(text) => json!(text),
                    MessageContent::MultiModal(parts) => {
                        let converted: Vec<Value> = parts
                            .iter()
                            .map(|part| match part {
                                memorus_core::traits::ContentPart::Text(text) => json!({
                                    "type": "text",
                                    "text": text,
                                }),
                                memorus_core::traits::ContentPart::ImageUrl { url } => json!({
                                    "type": "image_url",
                                    "image_url": { "url": url },
                                }),
                                memorus_core::traits::ContentPart::ImageBase64 {
                                    media_type,
                                    data,
                                } => json!({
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
    fn convert_tools(tools: &[ToolDefinition]) -> Value {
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
    fn convert_tool_choice(choice: ToolChoice) -> Value {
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
    fn parse_response(body: &Value) -> Result<LlmResponse> {
        // Check for error response from Azure
        if let Some(err) = body.get("error") {
            let message = err["message"]
                .as_str()
                .unwrap_or("Unknown Azure API error");
            return Err(MemoryError::LlmError {
                source: None,
                message: format!("Azure OpenAI API error: {message}"),
            });
        }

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
        let content = message["content"].as_str().unwrap_or("").to_string();

        Ok(LlmResponse::Text(content))
    }
}

#[async_trait]
impl LlmProvider for AzureOpenAiProvider {
    async fn generate_response(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Result<LlmResponse> {
        let body = self.build_request_body(messages, tools, tool_choice);
        let url = self.endpoint();

        debug!(
            url = %url,
            model = %self.config.model,
            deployment = %self.deployment_name,
            "Sending Azure OpenAI chat completion request"
        );

        let req = self.apply_auth(self.client.post(&url).json(&body));

        let response = req.send().await.map_err(|e| MemoryError::LlmError {
            source: Some(Box::new(e)),
            message: format!("Request to {} failed", url),
        })?;

        let status = response.status();
        if !status.is_success() {
            let error_body = response.text().await.unwrap_or_default();
            warn!(status = %status, body = %error_body, "Azure OpenAI API error");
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

        let url = self.endpoint();

        debug!(
            url = %url,
            deployment = %self.deployment_name,
            "Starting Azure OpenAI streaming request"
        );

        let req = self.apply_auth(self.client.post(&url).json(&body));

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
                                    if let Some(u) =
                                        stream_utils::extract_openai_usage(&parsed)
                                    {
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
                                                .send(Ok(StreamChunk::Text(content.to_string())))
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
                                            let id =
                                                tc["id"].as_str().map(|s| s.to_string());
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

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn azure_config() -> LlmConfig {
        let mut extra = HashMap::new();
        extra.insert(
            "deployment_name".to_string(),
            json!("gpt-4o-deployment"),
        );
        extra.insert(
            "api_version".to_string(),
            json!("2024-08-01-preview"),
        );

        LlmConfig {
            provider: "azure-openai".to_string(),
            model: "gpt-4o".to_string(),
            api_key: Some("test-azure-key".to_string()),
            base_url: Some("https://myresource.openai.azure.com".to_string()),
            extra,
            ..Default::default()
        }
    }

    fn azure_config_with_extra() -> LlmConfig {
        let mut extra = HashMap::new();
        extra.insert(
            "deployment_name".to_string(),
            json!("gpt-4o-deployment"),
        );
        extra.insert(
            "api_version".to_string(),
            json!("2024-08-01-preview"),
        );
        extra.insert(
            "resource_name".to_string(),
            json!("myresource"),
        );

        LlmConfig {
            provider: "azure-openai".to_string(),
            model: "gpt-4o".to_string(),
            api_key: Some("test-azure-key".to_string()),
            extra,
            ..Default::default()
        }
    }

    #[test]
    fn test_new_with_base_url() {
        let config = azure_config();
        let provider = AzureOpenAiProvider::new(&config).unwrap();
        assert_eq!(provider.resource_name, "myresource");
        assert_eq!(provider.deployment_name, "gpt-4o-deployment");
        assert_eq!(provider.api_version, "2024-08-01-preview");
        assert_eq!(provider.model(), "gpt-4o");
    }

    #[test]
    fn test_new_with_resource_name() {
        let config = azure_config_with_extra();
        let provider = AzureOpenAiProvider::new(&config).unwrap();
        assert_eq!(provider.resource_name, "myresource");
    }

    #[test]
    fn test_new_missing_deployment() {
        let config = LlmConfig {
            provider: "azure-openai".to_string(),
            model: "gpt-4o".to_string(),
            api_key: Some("key".to_string()),
            base_url: Some("https://res.openai.azure.com".to_string()),
            ..Default::default()
        };
        let result = AzureOpenAiProvider::new(&config);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("deployment_name"));
    }

    #[test]
    fn test_new_missing_resource() {
        let mut extra = HashMap::new();
        extra.insert("deployment_name".to_string(), json!("dep"));
        let config = LlmConfig {
            provider: "azure-openai".to_string(),
            model: "gpt-4o".to_string(),
            api_key: Some("key".to_string()),
            extra,
            ..Default::default()
        };
        let result = AzureOpenAiProvider::new(&config);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("resource_name") || err.contains("base_url"));
    }

    #[test]
    fn test_new_missing_auth() {
        let mut extra = HashMap::new();
        extra.insert("deployment_name".to_string(), json!("dep"));
        extra.insert("resource_name".to_string(), json!("res"));
        let config = LlmConfig {
            provider: "azure-openai".to_string(),
            model: "gpt-4o".to_string(),
            extra,
            ..Default::default()
        };
        let result = AzureOpenAiProvider::new(&config);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("api_key") || err.contains("bearer_token"));
    }

    #[test]
    fn test_new_with_bearer_token() {
        let mut extra = HashMap::new();
        extra.insert("deployment_name".to_string(), json!("dep"));
        extra.insert("resource_name".to_string(), json!("res"));
        extra.insert("bearer_token".to_string(), json!("token-xyz"));
        let config = LlmConfig {
            provider: "azure-openai".to_string(),
            model: "gpt-4o".to_string(),
            extra,
            ..Default::default()
        };
        let provider = AzureOpenAiProvider::new(&config).unwrap();
        assert!(provider.api_key.is_none());
        assert_eq!(provider.bearer_token.as_deref(), Some("token-xyz"));
    }

    #[test]
    fn test_endpoint_url() {
        let config = azure_config_with_extra();
        let provider = AzureOpenAiProvider::new(&config).unwrap();
        let url = provider.endpoint();
        assert_eq!(
            url,
            "https://myresource.openai.azure.com/openai/deployments/gpt-4o-deployment/chat/completions?api-version=2024-08-01-preview"
        );
    }

    #[test]
    fn test_default_api_version() {
        let mut extra = HashMap::new();
        extra.insert("deployment_name".to_string(), json!("dep"));
        extra.insert("resource_name".to_string(), json!("res"));
        let config = LlmConfig {
            provider: "azure-openai".to_string(),
            model: "gpt-4o".to_string(),
            api_key: Some("key".to_string()),
            extra,
            ..Default::default()
        };
        let provider = AzureOpenAiProvider::new(&config).unwrap();
        assert_eq!(provider.api_version, DEFAULT_API_VERSION);
    }

    #[test]
    fn test_build_request_body_basic() {
        let config = azure_config_with_extra();
        let provider = AzureOpenAiProvider::new(&config).unwrap();
        let messages = vec![
            Message::system("Be helpful."),
            Message::user("Hello"),
        ];

        let body = provider.build_request_body(&messages, None, None);

        assert_eq!(body["messages"].as_array().unwrap().len(), 2);
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][1]["role"], "user");
        assert_eq!(body["messages"][1]["content"], "Hello");
        // model field is NOT included (Azure uses deployment in URL)
        assert!(body.get("model").is_none());
    }

    #[test]
    fn test_build_request_body_with_tools() {
        let config = azure_config_with_extra();
        let provider = AzureOpenAiProvider::new(&config).unwrap();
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

        let body = provider.build_request_body(&messages, Some(&tools), Some(ToolChoice::Auto));

        let tools_arr = body["tools"].as_array().unwrap();
        assert_eq!(tools_arr.len(), 1);
        assert_eq!(tools_arr[0]["type"], "function");
        assert_eq!(tools_arr[0]["function"]["name"], "search");
        assert_eq!(body["tool_choice"], "auto");
    }

    #[test]
    fn test_build_request_body_with_response_format() {
        let mut extra = HashMap::new();
        extra.insert("deployment_name".to_string(), json!("dep"));
        extra.insert("resource_name".to_string(), json!("res"));
        extra.insert(
            "response_format".to_string(),
            json!({"type": "json_object"}),
        );
        let config = LlmConfig {
            provider: "azure-openai".to_string(),
            model: "gpt-4o".to_string(),
            api_key: Some("key".to_string()),
            extra,
            ..Default::default()
        };
        let provider = AzureOpenAiProvider::new(&config).unwrap();
        let messages = vec![Message::user("Give me JSON")];

        let body = provider.build_request_body(&messages, None, None);
        assert_eq!(body["response_format"]["type"], "json_object");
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
                    "content": "Hello from Azure!"
                },
                "finish_reason": "stop"
            }]
        });

        let result = AzureOpenAiProvider::parse_response(&response_json).unwrap();
        match result {
            LlmResponse::Text(text) => assert_eq!(text, "Hello from Azure!"),
            LlmResponse::ToolCalls(_) => panic!("Expected text response"),
        }
    }

    #[test]
    fn test_parse_tool_call_response() {
        let response_json = json!({
            "id": "chatcmpl-xyz",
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

        let result = AzureOpenAiProvider::parse_response(&response_json).unwrap();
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
    fn test_parse_error_response() {
        let error_json = json!({
            "error": {
                "message": "Deployment not found",
                "type": "invalid_request_error",
                "code": "DeploymentNotFound"
            }
        });

        let result = AzureOpenAiProvider::parse_response(&error_json);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("Deployment not found"));
    }

    #[test]
    fn test_parse_response_missing_choices() {
        let bad_json = json!({"id": "abc"});
        let result = AzureOpenAiProvider::parse_response(&bad_json);
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_response_empty_choices() {
        let bad_json = json!({"choices": []});
        let result = AzureOpenAiProvider::parse_response(&bad_json);
        assert!(result.is_err());
    }

    #[test]
    fn test_supports_vision() {
        let mut config = azure_config_with_extra();
        config.enable_vision = true;
        let provider = AzureOpenAiProvider::new(&config).unwrap();
        assert!(provider.supports_vision());
    }

    #[test]
    fn test_convert_tool_choice() {
        assert_eq!(AzureOpenAiProvider::convert_tool_choice(ToolChoice::Auto), json!("auto"));
        assert_eq!(AzureOpenAiProvider::convert_tool_choice(ToolChoice::None), json!("none"));
        assert_eq!(
            AzureOpenAiProvider::convert_tool_choice(ToolChoice::Required),
            json!("required")
        );
        let named = AzureOpenAiProvider::convert_tool_choice(ToolChoice::Named("func".to_string()));
        assert_eq!(named["type"], "function");
        assert_eq!(named["function"]["name"], "func");
    }

    #[test]
    fn test_factory_registration() {
        let factory = crate::llm::LlmFactory::new();
        let providers = factory.available_providers();
        assert!(
            providers.contains(&"azure-openai".to_string()),
            "azure-openai should be registered. Available: {providers:?}"
        );
    }

    #[test]
    fn test_factory_create() {
        let factory = crate::llm::LlmFactory::new();
        let config = azure_config_with_extra();
        let provider = factory.create("azure-openai", &config).unwrap();
        assert_eq!(provider.model(), "gpt-4o");
    }

    // Integration test — requires real Azure OpenAI credentials
    #[tokio::test]
    #[ignore]
    async fn test_integration_azure_openai_chat() {
        let mut extra = HashMap::new();
        extra.insert(
            "deployment_name".to_string(),
            json!(std::env::var("AZURE_OPENAI_DEPLOYMENT").expect("AZURE_OPENAI_DEPLOYMENT")),
        );
        extra.insert(
            "resource_name".to_string(),
            json!(std::env::var("AZURE_OPENAI_RESOURCE").expect("AZURE_OPENAI_RESOURCE")),
        );

        let config = LlmConfig {
            provider: "azure-openai".to_string(),
            model: "gpt-4o".to_string(),
            api_key: std::env::var("AZURE_OPENAI_API_KEY").ok(),
            extra,
            ..Default::default()
        };
        let provider = AzureOpenAiProvider::new(&config).unwrap();
        let messages = vec![Message::user("Say hello in one word.")];
        let result = provider.generate_response(&messages, None, None).await;
        assert!(result.is_ok(), "Azure OpenAI call should succeed: {result:?}");
    }

    #[tokio::test]
    #[ignore]
    async fn test_integration_azure_openai_stream() {
        let mut extra = HashMap::new();
        extra.insert(
            "deployment_name".to_string(),
            json!(std::env::var("AZURE_OPENAI_DEPLOYMENT").expect("AZURE_OPENAI_DEPLOYMENT")),
        );
        extra.insert(
            "resource_name".to_string(),
            json!(std::env::var("AZURE_OPENAI_RESOURCE").expect("AZURE_OPENAI_RESOURCE")),
        );

        let config = LlmConfig {
            provider: "azure-openai".to_string(),
            model: "gpt-4o".to_string(),
            api_key: std::env::var("AZURE_OPENAI_API_KEY").ok(),
            extra,
            ..Default::default()
        };
        let provider = AzureOpenAiProvider::new(&config).unwrap();
        let messages = vec![Message::user("Count from 1 to 3.")];
        let stream_result = provider.generate_stream(&messages, None, None).await;
        assert!(stream_result.is_ok(), "Stream creation should succeed");
    }
}
