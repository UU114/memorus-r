//! AWS Bedrock LLM provider adapter.
//!
//! Uses the Converse API (`/model/{modelId}/converse`) and ConverseStream API
//! (`/model/{modelId}/converse-stream`) with SigV4 request signing.
//! Supports models from Anthropic (Claude), Amazon (Titan), Meta (Llama),
//! and Mistral hosted on AWS Bedrock.

use std::time::Duration;

use async_trait::async_trait;
use aws_credential_types::Credentials;
use aws_sigv4::http_request::{
    sign, SignableBody, SignableRequest, SigningParams, SigningSettings,
};
use aws_sigv4::sign::v4;
use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{
    FinishReason, LlmConfig, LlmProvider, LlmResponse, LlmStream, Message, MessageContent,
    MessageRole, StreamChunk, ToolCall, ToolChoice, ToolDefinition, Usage,
};

use crate::llm::stream_utils;
use reqwest::Client;
use serde_json::{json, Value};
use std::time::SystemTime;
use tracing::{debug, warn};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const DEFAULT_REGION: &str = "us-east-1";
const DEFAULT_TIMEOUT_SECS: u64 = 60;
const SERVICE_NAME: &str = "bedrock";

// ---------------------------------------------------------------------------
// BedrockLlmProvider
// ---------------------------------------------------------------------------

/// AWS Bedrock LLM provider.
///
/// Implements the `LlmProvider` trait using the Bedrock Converse API,
/// with SigV4 request signing and support for tool use (toolConfig).
pub struct BedrockLlmProvider {
    client: Client,
    config: LlmConfig,
    model_id: String,
    region: String,
    credentials: Credentials,
}

impl std::fmt::Debug for BedrockLlmProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BedrockLlmProvider")
            .field("model_id", &self.model_id)
            .field("region", &self.region)
            .field("credentials", &"***")
            .finish()
    }
}

impl BedrockLlmProvider {
    /// Create a new Bedrock LLM provider instance from the given config.
    ///
    /// Credential resolution order:
    /// 1. Explicit config: `extra.access_key_id` + `extra.secret_access_key`
    /// 2. Environment variables: `AWS_ACCESS_KEY_ID` + `AWS_SECRET_ACCESS_KEY`
    pub fn new(config: &LlmConfig) -> Result<Self> {
        let model_id = if config.model.is_empty() {
            return Err(MemoryError::ConfigError {
                message: "Bedrock LLM requires a model ID (e.g. anthropic.claude-sonnet-4-6-20250514-v1:0)"
                    .to_string(),
            });
        } else {
            config.model.clone()
        };

        let region = config
            .extra
            .get("region")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_REGION").ok())
            .or_else(|| std::env::var("AWS_DEFAULT_REGION").ok())
            .unwrap_or_else(|| DEFAULT_REGION.to_string());

        // Resolve credentials: config > env
        let access_key = config
            .extra
            .get("access_key_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_ACCESS_KEY_ID").ok())
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Bedrock LLM requires extra.access_key_id or AWS_ACCESS_KEY_ID env var"
                    .to_string(),
            })?;

        let secret_key = config
            .extra
            .get("secret_access_key")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_SECRET_ACCESS_KEY").ok())
            .ok_or_else(|| MemoryError::ConfigError {
                message:
                    "Bedrock LLM requires extra.secret_access_key or AWS_SECRET_ACCESS_KEY env var"
                        .to_string(),
            })?;

        let session_token = config
            .extra
            .get("session_token")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_SESSION_TOKEN").ok());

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

        let credentials = Credentials::new(
            access_key,
            secret_key,
            session_token,
            None, // expiry
            "memorus-bedrock-llm",
        );

        Ok(Self {
            client,
            config: config.clone(),
            model_id,
            region,
            credentials,
        })
    }

    /// Build the Converse API endpoint URL.
    fn converse_url(&self) -> String {
        let encoded_model = self.model_id.replace(':', "%3A").replace('/', "%2F");
        format!(
            "https://bedrock-runtime.{}.amazonaws.com/model/{}/converse",
            self.region, encoded_model
        )
    }

    /// Build the ConverseStream API endpoint URL.
    fn converse_stream_url(&self) -> String {
        let encoded_model = self.model_id.replace(':', "%3A").replace('/', "%2F");
        format!(
            "https://bedrock-runtime.{}.amazonaws.com/model/{}/converse-stream",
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
            .map_err(|e| MemoryError::LlmError {
                source: None,
                message: format!("Failed to build SigV4 signing params: {e}"),
            })?;

        let signable_request = SignableRequest::new(
            method,
            url,
            headers.iter().copied(),
            SignableBody::Bytes(body),
        )
        .map_err(|e| MemoryError::LlmError {
            source: None,
            message: format!("Failed to create signable request: {e}"),
        })?;

        let signing_params = SigningParams::V4(signing_params);
        let (signing_instructions, _signature) =
            sign(signable_request, &signing_params)
                .map_err(|e| MemoryError::LlmError {
                    source: None,
                    message: format!("SigV4 signing failed: {e}"),
                })?
                .into_parts();

        let mut signed_headers = Vec::new();
        for (name, value) in signing_instructions.headers() {
            signed_headers.push((name.to_string(), value.to_string()));
        }

        Ok(signed_headers)
    }

    /// Build the Converse API request body.
    fn build_converse_body(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Value {
        // Separate system messages from conversation messages
        let (system_blocks, converse_messages) = Self::convert_messages(messages);

        let mut body = json!({
            "messages": converse_messages,
        });

        if !system_blocks.is_empty() {
            body["system"] = json!(system_blocks);
        }

        // Inference config
        let mut inference_config = json!({});
        if let Some(temp) = self.config.temperature {
            inference_config["temperature"] = json!(temp);
        }
        if let Some(max) = self.config.max_tokens {
            inference_config["maxTokens"] = json!(max);
        }
        if let Some(top_p) = self.config.top_p {
            inference_config["topP"] = json!(top_p);
        }
        if inference_config.as_object().is_some_and(|o| !o.is_empty()) {
            body["inferenceConfig"] = inference_config;
        }

        // Tool config
        if let Some(tools_slice) = tools {
            if !tools_slice.is_empty() {
                let tool_config = Self::build_tool_config(tools_slice, tool_choice);
                body["toolConfig"] = tool_config;
            }
        }

        body
    }

    /// Convert internal messages to Bedrock Converse API format.
    ///
    /// Returns (system_blocks, conversation_messages).
    /// System messages become `system` blocks; all others become `messages`.
    fn convert_messages(messages: &[Message]) -> (Vec<Value>, Vec<Value>) {
        let mut system_blocks = Vec::new();
        let mut converse_messages = Vec::new();

        for msg in messages {
            match msg.role {
                MessageRole::System => {
                    let text = match &msg.content {
                        MessageContent::Text(t) => t.clone(),
                        MessageContent::MultiModal(parts) => parts
                            .iter()
                            .filter_map(|p| match p {
                                memorus_core::traits::ContentPart::Text(t) => Some(t.as_str()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n"),
                    };
                    system_blocks.push(json!({"text": text}));
                }
                MessageRole::User => {
                    let content = Self::convert_content(&msg.content);
                    converse_messages.push(json!({
                        "role": "user",
                        "content": content,
                    }));
                }
                MessageRole::Assistant => {
                    let mut content = Vec::new();

                    // Text content
                    match &msg.content {
                        MessageContent::Text(t) if !t.is_empty() => {
                            content.push(json!({"text": t}));
                        }
                        _ => {}
                    }

                    // Tool use blocks
                    if let Some(tool_calls) = &msg.tool_calls {
                        for tc in tool_calls {
                            content.push(json!({
                                "toolUse": {
                                    "toolUseId": tc.id,
                                    "name": tc.name,
                                    "input": tc.arguments,
                                }
                            }));
                        }
                    }

                    if content.is_empty() {
                        content.push(json!({"text": ""}));
                    }

                    converse_messages.push(json!({
                        "role": "assistant",
                        "content": content,
                    }));
                }
                MessageRole::Tool => {
                    // Tool results in Bedrock are sent as user messages with toolResult blocks
                    let tool_use_id = msg.tool_call_id.clone().unwrap_or_default();
                    let text = match &msg.content {
                        MessageContent::Text(t) => t.clone(),
                        MessageContent::MultiModal(parts) => parts
                            .iter()
                            .filter_map(|p| match p {
                                memorus_core::traits::ContentPart::Text(t) => Some(t.as_str()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n"),
                    };

                    converse_messages.push(json!({
                        "role": "user",
                        "content": [{
                            "toolResult": {
                                "toolUseId": tool_use_id,
                                "content": [{"text": text}],
                            }
                        }],
                    }));
                }
            }
        }

        (system_blocks, converse_messages)
    }

    /// Convert message content to Bedrock content blocks.
    fn convert_content(content: &MessageContent) -> Vec<Value> {
        match content {
            MessageContent::Text(text) => vec![json!({"text": text})],
            MessageContent::MultiModal(parts) => {
                parts
                    .iter()
                    .map(|part| match part {
                        memorus_core::traits::ContentPart::Text(text) => {
                            json!({"text": text})
                        }
                        memorus_core::traits::ContentPart::ImageUrl { url } => {
                            // Bedrock expects base64 images; URL references are not directly
                            // supported. We pass as-is and let the API handle errors.
                            json!({"text": format!("[Image: {url}]")})
                        }
                        memorus_core::traits::ContentPart::ImageBase64 { media_type, data } => {
                            let format = media_type
                                .strip_prefix("image/")
                                .unwrap_or("png")
                                .to_string();
                            json!({
                                "image": {
                                    "format": format,
                                    "source": {
                                        "bytes": data,
                                    }
                                }
                            })
                        }
                    })
                    .collect()
            }
        }
    }

    /// Build the toolConfig block for the Converse API request.
    fn build_tool_config(tools: &[ToolDefinition], tool_choice: Option<ToolChoice>) -> Value {
        let tool_specs: Vec<Value> = tools
            .iter()
            .map(|tool| {
                json!({
                    "toolSpec": {
                        "name": tool.name,
                        "description": tool.description,
                        "inputSchema": {
                            "json": tool.parameters,
                        }
                    }
                })
            })
            .collect();

        let mut config = json!({
            "tools": tool_specs,
        });

        if let Some(choice) = tool_choice {
            config["toolChoice"] = match choice {
                ToolChoice::Auto => json!({"auto": {}}),
                ToolChoice::Required => json!({"any": {}}),
                ToolChoice::Named(name) => json!({"tool": {"name": name}}),
                ToolChoice::None => {
                    // Bedrock does not have a direct "none" tool choice;
                    // omit toolConfig entirely would be the right approach,
                    // but since tools are provided, we just use "auto"
                    json!({"auto": {}})
                }
            };
        }

        config
    }

    /// Parse a Converse API response into an LlmResponse.
    fn parse_converse_response(body: &Value) -> Result<LlmResponse> {
        // Check for error
        if let Some(err_msg) = body.get("message").and_then(|v| v.as_str()) {
            if body.get("output").is_none() {
                return Err(MemoryError::LlmError {
                    source: None,
                    message: format!("Bedrock API error: {err_msg}"),
                });
            }
        }

        let output = body
            .get("output")
            .ok_or_else(|| MemoryError::LlmError {
                source: None,
                message: format!("Missing 'output' in Bedrock response: {body}"),
            })?;

        let message = output
            .get("message")
            .ok_or_else(|| MemoryError::LlmError {
                source: None,
                message: "Missing 'output.message' in Bedrock response".to_string(),
            })?;

        let content = message["content"]
            .as_array()
            .ok_or_else(|| MemoryError::LlmError {
                source: None,
                message: "Missing 'content' array in Bedrock response message".to_string(),
            })?;

        // Collect tool calls and text
        let mut tool_calls = Vec::new();
        let mut text_parts = Vec::new();

        for block in content {
            if let Some(tool_use) = block.get("toolUse") {
                let id = tool_use["toolUseId"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                let name = tool_use["name"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                let input = tool_use
                    .get("input")
                    .cloned()
                    .unwrap_or(json!({}));

                tool_calls.push(ToolCall {
                    id,
                    name,
                    arguments: input,
                });
            } else if let Some(text) = block.get("text").and_then(|v| v.as_str()) {
                text_parts.push(text.to_string());
            }
        }

        if !tool_calls.is_empty() {
            Ok(LlmResponse::ToolCalls(tool_calls))
        } else {
            Ok(LlmResponse::Text(text_parts.join("")))
        }
    }

    /// Send a signed POST request and return the response.
    async fn send_signed_request(
        &self,
        url: &str,
        body_bytes: &[u8],
    ) -> Result<reqwest::Response> {
        let content_type = "application/json";
        let accept = "application/json";
        let headers_for_signing: Vec<(&str, &str)> =
            vec![("content-type", content_type), ("accept", accept)];

        let signed_headers = self.sign_request("POST", url, &headers_for_signing, body_bytes)?;

        let mut request = self
            .client
            .post(url)
            .header("content-type", content_type)
            .header("accept", accept);

        for (name, value) in &signed_headers {
            request = request.header(name.as_str(), value.as_str());
        }

        let response = request
            .body(body_bytes.to_vec())
            .send()
            .await
            .map_err(|e| MemoryError::LlmError {
                source: Some(Box::new(e)),
                message: "Bedrock HTTP request failed".to_string(),
            })?;

        let status = response.status();
        if !status.is_success() {
            let body_text = response.text().await.unwrap_or_default();
            warn!(status = %status, body = %body_text, "Bedrock API error");
            return Err(MemoryError::LlmError {
                source: None,
                message: format!("Bedrock HTTP {}: {}", status.as_u16(), body_text),
            });
        }

        Ok(response)
    }
}

#[async_trait]
impl LlmProvider for BedrockLlmProvider {
    async fn generate_response(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Result<LlmResponse> {
        let body = self.build_converse_body(messages, tools, tool_choice);
        let url = self.converse_url();

        debug!(
            url = %url,
            model = %self.model_id,
            region = %self.region,
            "Sending Bedrock Converse request"
        );

        let body_bytes = serde_json::to_vec(&body).map_err(|e| MemoryError::LlmError {
            source: Some(Box::new(e)),
            message: "Failed to serialize Bedrock request".to_string(),
        })?;

        let response = self.send_signed_request(&url, &body_bytes).await?;

        let response_body: Value = response.json().await.map_err(|e| MemoryError::LlmError {
            source: Some(Box::new(e)),
            message: "Failed to parse Bedrock response JSON".to_string(),
        })?;

        Self::parse_converse_response(&response_body)
    }

    fn model(&self) -> &str {
        &self.model_id
    }

    fn supports_vision(&self) -> bool {
        // Claude models on Bedrock support vision
        self.model_id.contains("claude")
    }

    async fn generate_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Result<LlmStream> {
        let body = self.build_converse_body(messages, tools, tool_choice);
        let url = self.converse_stream_url();

        debug!(
            url = %url,
            model = %self.model_id,
            "Starting Bedrock ConverseStream request"
        );

        let body_bytes = serde_json::to_vec(&body).map_err(|e| MemoryError::LlmError {
            source: Some(Box::new(e)),
            message: "Failed to serialize Bedrock stream request".to_string(),
        })?;

        // For streaming, use vnd.amazon.eventstream accept header
        let content_type = "application/json";
        let accept = "application/vnd.amazon.eventstream";
        let headers_for_signing: Vec<(&str, &str)> =
            vec![("content-type", content_type), ("accept", accept)];

        let signed_headers =
            self.sign_request("POST", &url, &headers_for_signing, &body_bytes)?;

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
            .map_err(|e| MemoryError::LlmError {
                source: Some(Box::new(e)),
                message: "Bedrock stream request failed".to_string(),
            })?;

        let status = response.status();
        if !status.is_success() {
            let error_body = response.text().await.unwrap_or_default();
            return Err(MemoryError::LlmError {
                source: None,
                message: format!("Bedrock HTTP {}: {}", status.as_u16(), error_body),
            });
        }

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<StreamChunk>>(32);

        let mut byte_stream = response.bytes_stream();

        tokio::spawn(async move {
            use tokio_stream::StreamExt as _;
            let mut buffer = Vec::new();
            let mut last_usage: Option<Usage> = None;
            let mut last_finish_reason: Option<FinishReason> = None;
            let mut current_tool_use_id: Option<String> = None;
            let mut current_tool_name: Option<String> = None;
            let mut tool_index: usize = 0;

            while let Some(chunk_result) = byte_stream.next().await {
                match chunk_result {
                    Ok(bytes) => {
                        buffer.extend_from_slice(&bytes);

                        // Bedrock event stream: try to parse JSON objects from the buffer.
                        // The response may contain binary event stream framing or
                        // newline-delimited JSON events depending on the SDK version.
                        // We attempt a pragmatic approach: scan for complete JSON objects.
                        loop {
                            let buf_str = match std::str::from_utf8(&buffer) {
                                Ok(s) => s.to_string(),
                                Err(_) => {
                                    // Not valid UTF-8 yet — might be partial binary framing.
                                    // Try to find the start of a JSON object.
                                    let start = buffer.iter().position(|&b| b == b'{');
                                    if let Some(pos) = start {
                                        buffer = buffer[pos..].to_vec();
                                        match std::str::from_utf8(&buffer) {
                                            Ok(s) => s.to_string(),
                                            Err(_) => break,
                                        }
                                    } else {
                                        buffer.clear();
                                        break;
                                    }
                                }
                            };

                            // Find complete JSON objects by tracking brace depth
                            if let Some(json_end) = find_json_end(&buf_str) {
                                let json_str = &buf_str[..=json_end];
                                let remaining = buf_str[json_end + 1..].to_string();
                                buffer = remaining.into_bytes();

                                if let Ok(event) = serde_json::from_str::<Value>(json_str) {
                                    // Process Bedrock event stream events
                                    if let Some(delta) =
                                        event.get("contentBlockDelta")
                                    {
                                        if let Some(d) = delta.get("delta") {
                                            // Text delta
                                            if let Some(text) =
                                                d.get("text").and_then(|v| v.as_str())
                                            {
                                                if !text.is_empty()
                                                    && tx
                                                        .send(Ok(StreamChunk::Text(
                                                            text.to_string(),
                                                        )))
                                                        .await
                                                        .is_err()
                                                {
                                                    return;
                                                }
                                            }
                                            // Tool use input delta
                                            if let Some(input) =
                                                d.get("toolUse").and_then(|tu| {
                                                    tu.get("input").and_then(|v| v.as_str())
                                                })
                                            {
                                                if tx
                                                    .send(Ok(StreamChunk::ToolCallDelta {
                                                        index: tool_index.saturating_sub(1),
                                                        id: None,
                                                        name: None,
                                                        arguments_delta: input.to_string(),
                                                    }))
                                                    .await
                                                    .is_err()
                                                {
                                                    return;
                                                }
                                            }
                                        }
                                    } else if let Some(start) =
                                        event.get("contentBlockStart")
                                    {
                                        if let Some(block_start) = start.get("start") {
                                            if let Some(tool_use) =
                                                block_start.get("toolUse")
                                            {
                                                let id = tool_use["toolUseId"]
                                                    .as_str()
                                                    .map(|s| s.to_string());
                                                let name = tool_use["name"]
                                                    .as_str()
                                                    .map(|s| s.to_string());
                                                current_tool_use_id = id.clone();
                                                current_tool_name = name.clone();

                                                // Emit initial tool call delta
                                                if tx
                                                    .send(Ok(StreamChunk::ToolCallDelta {
                                                        index: tool_index,
                                                        id,
                                                        name,
                                                        arguments_delta: String::new(),
                                                    }))
                                                    .await
                                                    .is_err()
                                                {
                                                    return;
                                                }
                                                tool_index += 1;
                                            }
                                        }
                                    } else if event.get("contentBlockStop").is_some() {
                                        // Content block ended — reset state
                                        current_tool_use_id = None;
                                        current_tool_name = None;
                                    } else if let Some(meta) =
                                        event.get("metadata")
                                    {
                                        // Extract usage from metadata
                                        if let Some(u) = extract_bedrock_usage(meta) {
                                            last_usage = Some(u);
                                        }
                                    } else if let Some(stop) =
                                        event.get("messageStop")
                                    {
                                        if let Some(reason) =
                                            stop.get("stopReason").and_then(|v| v.as_str())
                                        {
                                            last_finish_reason =
                                                Some(map_bedrock_finish_reason(reason));
                                        }
                                    } else if event.get("messageStart").is_some() {
                                        // Message started — no action needed
                                    }
                                }
                            } else {
                                // No complete JSON object found
                                buffer = buf_str.into_bytes();
                                break;
                            }
                        }
                    }
                    Err(e) => {
                        let _ = tx
                            .send(Err(MemoryError::LlmError {
                                source: Some(Box::new(e)),
                                message: "Bedrock stream read error".to_string(),
                            }))
                            .await;
                        return;
                    }
                }
            }

            // Suppress unused variable warnings
            let _ = current_tool_use_id;
            let _ = current_tool_name;

            // Stream ended — emit Done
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

/// Extract usage from a Bedrock Converse response.
fn extract_bedrock_usage(body: &Value) -> Option<Usage> {
    let u = body.get("usage")?;
    let input = u["inputTokens"].as_u64().unwrap_or(0) as u32;
    let output = u["outputTokens"].as_u64().unwrap_or(0) as u32;
    Some(Usage {
        prompt_tokens: input,
        completion_tokens: output,
        total_tokens: input + output,
    })
}

/// Find the end index of the first complete JSON object in a string.
/// Returns the index of the closing `}` if found, or None.
fn find_json_end(s: &str) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escape = false;

    for (i, c) in s.char_indices() {
        if escape {
            escape = false;
            continue;
        }

        if c == '\\' && in_string {
            escape = true;
            continue;
        }

        if c == '"' {
            in_string = !in_string;
            continue;
        }

        if in_string {
            continue;
        }

        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }

    None
}

/// Map a Bedrock stop reason string to FinishReason.
fn map_bedrock_finish_reason(reason: &str) -> FinishReason {
    match reason {
        "end_turn" | "stop" => FinishReason::Stop,
        "tool_use" => FinishReason::ToolCalls,
        "max_tokens" => FinishReason::Length,
        "content_filtered" => FinishReason::Safety,
        other => FinishReason::Other(other.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn bedrock_config() -> LlmConfig {
        let mut extra = HashMap::new();
        extra.insert("access_key_id".into(), json!("AKIAIOSFODNN7EXAMPLE"));
        extra.insert(
            "secret_access_key".into(),
            json!("wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"),
        );
        extra.insert("region".into(), json!("us-east-1"));

        LlmConfig {
            provider: "aws-bedrock".to_string(),
            model: "anthropic.claude-sonnet-4-6-20250514-v1:0".to_string(),
            extra,
            ..Default::default()
        }
    }

    #[test]
    fn test_new_valid_config() {
        let config = bedrock_config();
        let provider = BedrockLlmProvider::new(&config).unwrap();
        assert_eq!(provider.model(), "anthropic.claude-sonnet-4-6-20250514-v1:0");
        assert_eq!(provider.region, "us-east-1");
    }

    #[test]
    fn test_new_missing_model() {
        let mut extra = HashMap::new();
        extra.insert("access_key_id".into(), json!("AKIA"));
        extra.insert("secret_access_key".into(), json!("secret"));
        let config = LlmConfig {
            provider: "aws-bedrock".to_string(),
            model: String::new(),
            extra,
            ..Default::default()
        };
        assert!(BedrockLlmProvider::new(&config).is_err());
    }

    #[test]
    fn test_new_missing_access_key() {
        let mut extra = HashMap::new();
        extra.insert("secret_access_key".into(), json!("secret"));
        extra.insert("region".into(), json!("us-east-1"));
        let config = LlmConfig {
            provider: "aws-bedrock".to_string(),
            model: "anthropic.claude-sonnet-4-6-20250514-v1:0".to_string(),
            extra,
            ..Default::default()
        };
        // May pass if AWS_ACCESS_KEY_ID env var is set
        if std::env::var("AWS_ACCESS_KEY_ID").is_err() {
            assert!(BedrockLlmProvider::new(&config).is_err());
        }
    }

    #[test]
    fn test_new_missing_secret_key() {
        let mut extra = HashMap::new();
        extra.insert("access_key_id".into(), json!("AKIA"));
        extra.insert("region".into(), json!("us-east-1"));
        let config = LlmConfig {
            provider: "aws-bedrock".to_string(),
            model: "anthropic.claude-sonnet-4-6-20250514-v1:0".to_string(),
            extra,
            ..Default::default()
        };
        // May pass if AWS_SECRET_ACCESS_KEY env var is set
        if std::env::var("AWS_SECRET_ACCESS_KEY").is_err() {
            assert!(BedrockLlmProvider::new(&config).is_err());
        }
    }

    #[test]
    fn test_new_with_session_token() {
        let mut extra = HashMap::new();
        extra.insert("access_key_id".into(), json!("AKIA"));
        extra.insert("secret_access_key".into(), json!("secret"));
        extra.insert("session_token".into(), json!("FwoGZXIv..."));
        extra.insert("region".into(), json!("eu-west-1"));
        let config = LlmConfig {
            provider: "aws-bedrock".to_string(),
            model: "meta.llama3-1-70b-instruct-v1:0".to_string(),
            extra,
            ..Default::default()
        };
        let provider = BedrockLlmProvider::new(&config).unwrap();
        assert_eq!(provider.region, "eu-west-1");
    }

    #[test]
    fn test_converse_url() {
        let config = bedrock_config();
        let provider = BedrockLlmProvider::new(&config).unwrap();
        let url = provider.converse_url();
        assert!(url.contains("bedrock-runtime.us-east-1.amazonaws.com"));
        assert!(url.contains("anthropic.claude-sonnet-4-6-20250514-v1%3A0"));
        assert!(url.ends_with("/converse"));
    }

    #[test]
    fn test_converse_stream_url() {
        let config = bedrock_config();
        let provider = BedrockLlmProvider::new(&config).unwrap();
        let url = provider.converse_stream_url();
        assert!(url.ends_with("/converse-stream"));
    }

    #[test]
    fn test_sign_request() {
        let config = bedrock_config();
        let provider = BedrockLlmProvider::new(&config).unwrap();
        let url = provider.converse_url();
        let body = b"{\"messages\": []}";
        let headers = vec![("content-type", "application/json")];

        let signed = provider
            .sign_request("POST", &url, &headers, body)
            .unwrap();
        let header_names: Vec<&str> = signed.iter().map(|(k, _)| k.as_str()).collect();
        assert!(
            header_names.contains(&"authorization"),
            "Missing authorization header in: {header_names:?}"
        );
    }

    #[test]
    fn test_build_converse_body_basic() {
        let config = bedrock_config();
        let provider = BedrockLlmProvider::new(&config).unwrap();
        let messages = vec![
            Message::system("Be helpful."),
            Message::user("Hello"),
        ];

        let body = provider.build_converse_body(&messages, None, None);

        // System should be a separate top-level field
        let system = body["system"].as_array().unwrap();
        assert_eq!(system.len(), 1);
        assert_eq!(system[0]["text"], "Be helpful.");

        // Messages should only contain user message
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[0]["content"][0]["text"], "Hello");
    }

    #[test]
    fn test_build_converse_body_with_inference_config() {
        let mut config = bedrock_config();
        config.temperature = Some(0.7);
        config.max_tokens = Some(1024);
        config.top_p = Some(0.9);
        let provider = BedrockLlmProvider::new(&config).unwrap();
        let messages = vec![Message::user("Hi")];

        let body = provider.build_converse_body(&messages, None, None);

        let inf = &body["inferenceConfig"];
        let temp = inf["temperature"].as_f64().unwrap();
        assert!((temp - 0.7).abs() < 0.001);
        assert_eq!(inf["maxTokens"], 1024);
        let top_p = inf["topP"].as_f64().unwrap();
        assert!((top_p - 0.9).abs() < 0.001);
    }

    #[test]
    fn test_build_converse_body_with_tools() {
        let config = bedrock_config();
        let provider = BedrockLlmProvider::new(&config).unwrap();
        let messages = vec![Message::user("What is the weather?")];
        let tools = vec![ToolDefinition {
            name: "get_weather".to_string(),
            description: "Get current weather".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string" }
                }
            }),
        }];

        let body =
            provider.build_converse_body(&messages, Some(&tools), Some(ToolChoice::Auto));

        let tool_config = &body["toolConfig"];
        let tool_specs = tool_config["tools"].as_array().unwrap();
        assert_eq!(tool_specs.len(), 1);
        assert_eq!(tool_specs[0]["toolSpec"]["name"], "get_weather");
        assert_eq!(tool_config["toolChoice"]["auto"], json!({}));
    }

    #[test]
    fn test_build_converse_body_tool_choice_named() {
        let config = bedrock_config();
        let provider = BedrockLlmProvider::new(&config).unwrap();
        let messages = vec![Message::user("Call func")];
        let tools = vec![ToolDefinition {
            name: "my_func".to_string(),
            description: "A function".to_string(),
            parameters: json!({}),
        }];

        let body = provider.build_converse_body(
            &messages,
            Some(&tools),
            Some(ToolChoice::Named("my_func".to_string())),
        );

        assert_eq!(
            body["toolConfig"]["toolChoice"]["tool"]["name"],
            "my_func"
        );
    }

    #[test]
    fn test_parse_converse_response_text() {
        let response = json!({
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "Hello from Bedrock!"}]
                }
            },
            "stopReason": "end_turn",
            "usage": {
                "inputTokens": 10,
                "outputTokens": 5,
                "totalTokens": 15
            }
        });

        let result = BedrockLlmProvider::parse_converse_response(&response).unwrap();
        match result {
            LlmResponse::Text(text) => assert_eq!(text, "Hello from Bedrock!"),
            LlmResponse::ToolCalls(_) => panic!("Expected text response"),
        }
    }

    #[test]
    fn test_parse_converse_response_tool_use() {
        let response = json!({
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{
                        "toolUse": {
                            "toolUseId": "tu-123",
                            "name": "get_weather",
                            "input": {"city": "Tokyo"}
                        }
                    }]
                }
            },
            "stopReason": "tool_use"
        });

        let result = BedrockLlmProvider::parse_converse_response(&response).unwrap();
        match result {
            LlmResponse::ToolCalls(calls) => {
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].id, "tu-123");
                assert_eq!(calls[0].name, "get_weather");
                assert_eq!(calls[0].arguments, json!({"city": "Tokyo"}));
            }
            LlmResponse::Text(_) => panic!("Expected tool calls response"),
        }
    }

    #[test]
    fn test_parse_converse_response_mixed_content() {
        let response = json!({
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"text": "I'll check the weather."},
                        {
                            "toolUse": {
                                "toolUseId": "tu-456",
                                "name": "weather",
                                "input": {"city": "NYC"}
                            }
                        }
                    ]
                }
            }
        });

        let result = BedrockLlmProvider::parse_converse_response(&response).unwrap();
        // Tool calls take priority
        match result {
            LlmResponse::ToolCalls(calls) => {
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].name, "weather");
            }
            LlmResponse::Text(_) => panic!("Expected tool calls response"),
        }
    }

    #[test]
    fn test_parse_converse_response_missing_output() {
        let bad = json!({"stopReason": "end_turn"});
        assert!(BedrockLlmProvider::parse_converse_response(&bad).is_err());
    }

    #[test]
    fn test_extract_bedrock_usage() {
        let body = json!({
            "usage": {
                "inputTokens": 50,
                "outputTokens": 100,
            }
        });
        let u = extract_bedrock_usage(&body).unwrap();
        assert_eq!(u.prompt_tokens, 50);
        assert_eq!(u.completion_tokens, 100);
        assert_eq!(u.total_tokens, 150);
    }

    #[test]
    fn test_extract_bedrock_usage_missing() {
        let body = json!({});
        assert!(extract_bedrock_usage(&body).is_none());
    }

    #[test]
    fn test_map_bedrock_finish_reason() {
        assert_eq!(map_bedrock_finish_reason("end_turn"), FinishReason::Stop);
        assert_eq!(map_bedrock_finish_reason("tool_use"), FinishReason::ToolCalls);
        assert_eq!(map_bedrock_finish_reason("max_tokens"), FinishReason::Length);
        assert_eq!(
            map_bedrock_finish_reason("content_filtered"),
            FinishReason::Safety
        );
        assert_eq!(
            map_bedrock_finish_reason("unknown"),
            FinishReason::Other("unknown".to_string())
        );
    }

    #[test]
    fn test_find_json_end() {
        assert_eq!(find_json_end(r#"{"key":"value"}"#), Some(14));
        assert_eq!(find_json_end(r#"{"a":{"b":1}}"#), Some(12));
        assert_eq!(find_json_end(r#"{"key":"va}ue"}"#), Some(14));
        assert_eq!(find_json_end(r#"{"a":1}{"b":2}"#), Some(6));
        assert_eq!(find_json_end(r#"{"incomplete""#), None);
        assert_eq!(find_json_end(""), None);
    }

    #[test]
    fn test_find_json_end_with_escapes() {
        assert_eq!(find_json_end(r#"{"key":"val\"ue"}"#), Some(16));
        assert_eq!(find_json_end(r#"{"key":"val\\ue"}"#), Some(16));
    }

    #[test]
    fn test_convert_messages_basic() {
        let messages = vec![
            Message::system("System"),
            Message::user("Hello"),
            Message::assistant("Hi"),
        ];
        let (system, msgs) = BedrockLlmProvider::convert_messages(&messages);
        assert_eq!(system.len(), 1);
        assert_eq!(system[0]["text"], "System");
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[1]["role"], "assistant");
    }

    #[test]
    fn test_convert_messages_tool_result() {
        let messages = vec![
            Message::user("Call the tool"),
            Message::tool("call-1", r#"{"result": "ok"}"#),
        ];
        let (_, msgs) = BedrockLlmProvider::convert_messages(&messages);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[1]["role"], "user");
        assert!(msgs[1]["content"][0]["toolResult"].is_object());
        assert_eq!(msgs[1]["content"][0]["toolResult"]["toolUseId"], "call-1");
    }

    #[test]
    fn test_supports_vision() {
        let config = bedrock_config();
        let provider = BedrockLlmProvider::new(&config).unwrap();
        // Claude model should support vision
        assert!(provider.supports_vision());

        // Non-claude model
        let mut config2 = bedrock_config();
        config2.model = "amazon.titan-text-express-v1".to_string();
        let provider2 = BedrockLlmProvider::new(&config2).unwrap();
        assert!(!provider2.supports_vision());
    }

    #[test]
    fn test_factory_registration() {
        let factory = crate::llm::LlmFactory::new();
        let providers = factory.available_providers();
        assert!(
            providers.contains(&"aws-bedrock".to_string()),
            "aws-bedrock should be registered. Available: {providers:?}"
        );
    }

    #[test]
    fn test_factory_create() {
        let factory = crate::llm::LlmFactory::new();
        let config = bedrock_config();
        let provider = factory.create("aws-bedrock", &config).unwrap();
        assert_eq!(provider.model(), "anthropic.claude-sonnet-4-6-20250514-v1:0");
    }

    // Integration test — requires real AWS Bedrock access
    #[tokio::test]
    #[ignore]
    async fn test_integration_bedrock_converse() {
        let mut extra = HashMap::new();
        extra.insert(
            "access_key_id".into(),
            json!(std::env::var("AWS_ACCESS_KEY_ID").expect("AWS_ACCESS_KEY_ID")),
        );
        extra.insert(
            "secret_access_key".into(),
            json!(std::env::var("AWS_SECRET_ACCESS_KEY").expect("AWS_SECRET_ACCESS_KEY")),
        );
        if let Ok(token) = std::env::var("AWS_SESSION_TOKEN") {
            extra.insert("session_token".into(), json!(token));
        }
        extra.insert(
            "region".into(),
            json!(std::env::var("AWS_REGION").unwrap_or_else(|_| "us-east-1".to_string())),
        );

        let config = LlmConfig {
            provider: "aws-bedrock".to_string(),
            model: "anthropic.claude-sonnet-4-6-20250514-v1:0".to_string(),
            extra,
            ..Default::default()
        };
        let provider = BedrockLlmProvider::new(&config).unwrap();
        let messages = vec![Message::user("Say hello in one word.")];
        let result = provider.generate_response(&messages, None, None).await;
        assert!(result.is_ok(), "Bedrock call should succeed: {result:?}");
    }

    #[tokio::test]
    #[ignore]
    async fn test_integration_bedrock_stream() {
        let mut extra = HashMap::new();
        extra.insert(
            "access_key_id".into(),
            json!(std::env::var("AWS_ACCESS_KEY_ID").expect("AWS_ACCESS_KEY_ID")),
        );
        extra.insert(
            "secret_access_key".into(),
            json!(std::env::var("AWS_SECRET_ACCESS_KEY").expect("AWS_SECRET_ACCESS_KEY")),
        );
        if let Ok(token) = std::env::var("AWS_SESSION_TOKEN") {
            extra.insert("session_token".into(), json!(token));
        }
        extra.insert(
            "region".into(),
            json!(std::env::var("AWS_REGION").unwrap_or_else(|_| "us-east-1".to_string())),
        );

        let config = LlmConfig {
            provider: "aws-bedrock".to_string(),
            model: "anthropic.claude-sonnet-4-6-20250514-v1:0".to_string(),
            extra,
            ..Default::default()
        };
        let provider = BedrockLlmProvider::new(&config).unwrap();
        let messages = vec![Message::user("Count from 1 to 3.")];
        let stream_result = provider.generate_stream(&messages, None, None).await;
        assert!(stream_result.is_ok(), "Bedrock stream should succeed");
    }
}
