//! Google Gemini LLM provider adapter.
//!
//! Supports Google's `generateContent` API, handling the unique format
//! differences from OpenAI/Anthropic: `systemInstruction` as a top-level
//! parameter, `functionDeclarations`/`functionCall`/`functionResponse` for
//! tool calling, safety settings, and Server-Sent Events streaming via
//! `streamGenerateContent`.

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

const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com";
const DEFAULT_MAX_TOKENS: u32 = 4096;

/// Google Gemini LLM provider.
///
/// Implements the `LlmProvider` trait for Google's generateContent API,
/// with full support for tool calling, vision, streaming, and safety settings.
pub struct GeminiLlmProvider {
    client: Client,
    config: LlmConfig,
    base_url: String,
}

impl GeminiLlmProvider {
    /// Create a new Gemini provider instance from the given config.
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

    // ------------------------------------------------------------------
    // Message conversion
    // ------------------------------------------------------------------

    /// Extract system prompts from messages and return them separately.
    ///
    /// Gemini requires system prompts as a top-level `systemInstruction`
    /// parameter, not inside the `contents` array.
    /// Multiple system messages are concatenated with double newlines.
    fn extract_system_instruction(messages: &[Message]) -> (Option<String>, Vec<&Message>) {
        let mut system_text: Option<String> = None;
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
                system_text = Some(match system_text {
                    Some(existing) => format!("{existing}\n\n{text}"),
                    None => text,
                });
            } else {
                filtered.push(msg);
            }
        }

        (system_text, filtered)
    }

    /// Convert internal messages to Gemini `contents` array format.
    ///
    /// Handles:
    /// - User messages -> role "user"
    /// - Assistant messages -> role "model" (with optional functionCall parts)
    /// - Tool messages -> role "function" with functionResponse parts
    /// - Consecutive same-role messages are merged (Gemini requires alternation)
    fn convert_messages(messages: &[&Message]) -> Vec<Value> {
        let mut result: Vec<Value> = Vec::new();

        for msg in messages {
            let (role, parts) = match msg.role {
                MessageRole::System => {
                    // Should already be filtered out by extract_system_instruction
                    continue;
                }
                MessageRole::User => {
                    let parts = Self::convert_content_to_parts(&msg.content);
                    ("user", parts)
                }
                MessageRole::Assistant => {
                    let mut parts = Self::convert_content_to_parts(&msg.content);
                    // Append tool calls as functionCall parts
                    if let Some(tool_calls) = &msg.tool_calls {
                        for tc in tool_calls {
                            parts.push(json!({
                                "functionCall": {
                                    "name": tc.name,
                                    "args": tc.arguments,
                                }
                            }));
                        }
                    }
                    ("model", parts)
                }
                MessageRole::Tool => {
                    // Tool results become functionResponse parts.
                    // The name field should match the function name, which is
                    // stored in tool_call_id for our internal representation.
                    let name = msg.tool_call_id.as_deref().unwrap_or("unknown");
                    let response_content = match &msg.content {
                        MessageContent::Text(t) => {
                            // Try to parse as JSON; fall back to wrapping as string
                            serde_json::from_str::<Value>(t)
                                .unwrap_or_else(|_| json!({"result": t}))
                        }
                        MessageContent::MultiModal(parts) => {
                            let text: String = parts
                                .iter()
                                .filter_map(|p| match p {
                                    ContentPart::Text(t) => Some(t.as_str()),
                                    _ => None,
                                })
                                .collect::<Vec<_>>()
                                .join("\n");
                            json!({"result": text})
                        }
                    };
                    let parts = vec![json!({
                        "functionResponse": {
                            "name": name,
                            "response": response_content,
                        }
                    })];
                    ("function", parts)
                }
            };

            // Merge consecutive messages with the same role
            if let Some(last) = result.last_mut() {
                if last["role"].as_str() == Some(role) {
                    if let Some(existing_parts) = last.get_mut("parts").and_then(|p| p.as_array_mut())
                    {
                        existing_parts.extend(parts);
                        continue;
                    }
                }
            }

            result.push(json!({
                "role": role,
                "parts": parts,
            }));
        }

        result
    }

    /// Convert MessageContent into Gemini `parts` array elements.
    fn convert_content_to_parts(content: &MessageContent) -> Vec<Value> {
        match content {
            MessageContent::Text(text) => {
                if text.is_empty() {
                    vec![]
                } else {
                    vec![json!({"text": text})]
                }
            }
            MessageContent::MultiModal(parts) => parts
                .iter()
                .map(|part| match part {
                    ContentPart::Text(text) => json!({"text": text}),
                    ContentPart::ImageBase64 { media_type, data } => json!({
                        "inlineData": {
                            "mimeType": media_type,
                            "data": data,
                        }
                    }),
                    ContentPart::ImageUrl { url } => {
                        // Gemini supports fileData for URLs; for inline we use
                        // inlineData.  For a URL reference we pass it as
                        // fileData with a fileUri.
                        json!({
                            "fileData": {
                                "fileUri": url,
                                "mimeType": "image/jpeg",
                            }
                        })
                    }
                })
                .collect(),
        }
    }

    // ------------------------------------------------------------------
    // Tool conversion
    // ------------------------------------------------------------------

    /// Convert tool definitions to Gemini `tools` format with `functionDeclarations`.
    fn convert_tools(tools: &[ToolDefinition]) -> Value {
        let declarations: Vec<Value> = tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                })
            })
            .collect();
        json!([{"functionDeclarations": declarations}])
    }

    /// Convert ToolChoice to Gemini `toolConfig` format.
    ///
    /// - Auto -> mode: "AUTO"
    /// - None -> mode: "NONE"
    /// - Required -> mode: "ANY"
    /// - Named(name) -> mode: "ANY" + allowedFunctionNames: [name]
    fn convert_tool_choice(choice: &ToolChoice) -> Value {
        match choice {
            ToolChoice::Auto => json!({
                "functionCallingConfig": {
                    "mode": "AUTO"
                }
            }),
            ToolChoice::None => json!({
                "functionCallingConfig": {
                    "mode": "NONE"
                }
            }),
            ToolChoice::Required => json!({
                "functionCallingConfig": {
                    "mode": "ANY"
                }
            }),
            ToolChoice::Named(name) => json!({
                "functionCallingConfig": {
                    "mode": "ANY",
                    "allowedFunctionNames": [name]
                }
            }),
        }
    }

    // ------------------------------------------------------------------
    // Safety settings
    // ------------------------------------------------------------------

    /// Return safety settings from config or defaults.
    ///
    /// Custom settings can be specified via `extra.safety_settings` as a JSON array.
    /// Default: all categories set to `BLOCK_ONLY_HIGH`.
    fn get_safety_settings(&self) -> Vec<Value> {
        if let Some(custom) = self.config.extra.get("safety_settings") {
            if let Some(arr) = custom.as_array() {
                return arr.clone();
            }
        }
        Self::default_safety_settings()
    }

    /// Default safety settings: all categories at BLOCK_ONLY_HIGH.
    fn default_safety_settings() -> Vec<Value> {
        vec![
            json!({"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"}),
            json!({"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH"}),
            json!({"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_ONLY_HIGH"}),
            json!({"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"}),
        ]
    }

    // ------------------------------------------------------------------
    // Request building
    // ------------------------------------------------------------------

    /// Build the JSON request body for the Gemini generateContent API.
    fn build_request_body(
        &self,
        system_instruction: Option<&str>,
        contents: &[Value],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Value {
        let mut body = json!({
            "contents": contents,
            "safetySettings": self.get_safety_settings(),
        });

        // System instruction as top-level parameter
        if let Some(sys) = system_instruction {
            body["systemInstruction"] = json!({
                "parts": [{"text": sys}]
            });
        }

        // Generation config
        let mut gen_config = json!({});
        if let Some(temp) = self.config.temperature {
            gen_config["temperature"] = json!(temp);
        }
        if let Some(max_tokens) = self.config.max_tokens {
            gen_config["maxOutputTokens"] = json!(max_tokens);
        } else {
            gen_config["maxOutputTokens"] = json!(DEFAULT_MAX_TOKENS);
        }
        if let Some(top_p) = self.config.top_p {
            gen_config["topP"] = json!(top_p);
        }
        body["generationConfig"] = gen_config;

        // Tools
        if let Some(tools_slice) = tools {
            if !tools_slice.is_empty() {
                body["tools"] = Self::convert_tools(tools_slice);
            }
        }

        // Tool choice -> toolConfig
        if let Some(choice) = tool_choice {
            body["toolConfig"] = Self::convert_tool_choice(&choice);
        }

        body
    }

    /// Build the full URL for a generateContent request.
    ///
    /// The API key is sent via the `x-goog-api-key` header (see
    /// [`Self::api_key`]), NOT as a `?key=` query parameter, so it cannot leak
    /// into proxy/middlebox access logs or request tracing (CWE-598).
    fn build_url(&self, streaming: bool) -> String {
        let action = if streaming {
            "streamGenerateContent"
        } else {
            "generateContent"
        };
        let mut url = format!(
            "{}/v1beta/models/{}:{}",
            self.base_url, self.config.model, action
        );
        if streaming {
            url.push_str("?alt=sse");
        }
        url
    }

    /// The configured API key, sent via the `x-goog-api-key` request header.
    fn api_key(&self) -> &str {
        self.config.api_key.as_deref().unwrap_or("")
    }

    // ------------------------------------------------------------------
    // Response parsing
    // ------------------------------------------------------------------

    /// Parse a non-streaming Gemini generateContent response.
    fn parse_response(body: &Value) -> Result<LlmResponse> {
        // Check for API-level error
        if let Some(error) = body.get("error") {
            let code = error["code"].as_i64().unwrap_or(0);
            let message = error["message"].as_str().unwrap_or("Unknown error");
            let status = error["status"].as_str().unwrap_or("UNKNOWN");
            return Err(MemoryError::LlmError {
                source: None,
                message: format!("Gemini API error ({status}, code {code}): {message}"),
            });
        }

        // Check for empty candidates (safety block or other issue)
        let candidates = body["candidates"].as_array();
        if candidates.is_none() || candidates.is_some_and(|c| c.is_empty()) {
            // Check for prompt-level safety block
            if let Some(feedback) = body.get("promptFeedback") {
                let block_reason = feedback["blockReason"].as_str().unwrap_or("UNKNOWN");
                return Err(MemoryError::LlmError {
                    source: None,
                    message: format!(
                        "Gemini request blocked by safety filter: {block_reason}"
                    ),
                });
            }
            return Err(MemoryError::LlmError {
                source: None,
                message: "Gemini returned no candidates".to_string(),
            });
        }

        let candidate = &candidates.unwrap()[0];

        // Check candidate-level finish reason for safety blocks
        if let Some(finish_reason) = candidate["finishReason"].as_str() {
            if finish_reason == "SAFETY" {
                let ratings = candidate
                    .get("safetyRatings")
                    .map(|r| r.to_string())
                    .unwrap_or_default();
                return Err(MemoryError::LlmError {
                    source: None,
                    message: format!(
                        "Gemini response blocked by safety filter (finishReason=SAFETY): {ratings}"
                    ),
                });
            }
        }

        let parts = candidate["content"]["parts"]
            .as_array()
            .ok_or_else(|| MemoryError::LlmError {
                source: None,
                message: format!("Missing 'content.parts' in Gemini response: {body}"),
            })?;

        // Collect functionCall parts
        let tool_calls: Vec<ToolCall> = parts
            .iter()
            .filter_map(|part| {
                let fc = part.get("functionCall")?;
                let name = fc["name"].as_str()?.to_string();
                let args = fc.get("args").cloned().unwrap_or(json!({}));
                // Gemini does not return a tool call ID; generate one
                let id = format!("call_{}", uuid::Uuid::new_v4().simple());
                Some(ToolCall {
                    id,
                    name,
                    arguments: args,
                })
            })
            .collect();

        if !tool_calls.is_empty() {
            return Ok(LlmResponse::ToolCalls(tool_calls));
        }

        // Collect text parts
        let text: String = parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect::<Vec<_>>()
            .join("");

        Ok(LlmResponse::Text(text))
    }

    // ------------------------------------------------------------------
    // Streaming
    // ------------------------------------------------------------------

    /// Generate a streaming response using Server-Sent Events.
    ///
    /// Uses the `streamGenerateContent?alt=sse` endpoint.
    /// Returns a stream of text deltas. Tool calls in streaming mode are
    /// accumulated and returned as the final chunk.
    pub async fn generate_response_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<String>> + Send>>> {
        let (system, filtered) = Self::extract_system_instruction(messages);
        let contents = Self::convert_messages(&filtered);
        let body =
            self.build_request_body(system.as_deref(), &contents, tools, tool_choice);

        let url = self.build_url(true);

        debug!(
            url_base = %self.base_url,
            model = %self.config.model,
            "Sending Gemini streaming request"
        );

        let response = self
            .client
            .post(&url)
            .header("content-type", "application/json")
            .header("x-goog-api-key", self.api_key())
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::LlmError {
                source: Some(Box::new(e)),
                message: "Gemini streaming request failed".to_string(),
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

                        // Process complete SSE lines from the buffer
                        while let Some(pos) = buffer.find('\n') {
                            let line = buffer[..pos].trim().to_string();
                            buffer = buffer[pos + 1..].to_string();

                            if line.is_empty() {
                                continue;
                            }

                            if let Some(data) = line.strip_prefix("data: ") {
                                if let Ok(parsed) = serde_json::from_str::<Value>(data) {
                                    // Extract text from streaming chunks
                                    if let Some(parts) = parsed["candidates"][0]["content"]
                                        ["parts"]
                                        .as_array()
                                    {
                                        for part in parts {
                                            if let Some(text) = part["text"].as_str() {
                                                if tx
                                                    .send(Ok(text.to_string()))
                                                    .await
                                                    .is_err()
                                                {
                                                    return;
                                                }
                                            }
                                        }
                                    }

                                    // Check for error in stream
                                    if let Some(error) = parsed.get("error") {
                                        let msg = error["message"]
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
impl LlmProvider for GeminiLlmProvider {
    async fn generate_response(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<ToolChoice>,
    ) -> Result<LlmResponse> {
        let (system, filtered) = Self::extract_system_instruction(messages);
        let contents = Self::convert_messages(&filtered);
        let body =
            self.build_request_body(system.as_deref(), &contents, tools, tool_choice);

        let url = self.build_url(false);

        debug!(
            url_base = %self.base_url,
            model = %self.config.model,
            "Sending Gemini generateContent request"
        );

        let response = self
            .client
            .post(&url)
            .header("content-type", "application/json")
            .header("x-goog-api-key", self.api_key())
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::LlmError {
                source: Some(Box::new(e)),
                message: format!(
                    "Request to {}/v1beta/models/{}:generateContent failed",
                    self.base_url, self.config.model
                ),
            })?;

        let status = response.status();
        if !status.is_success() {
            let error_body = response.text().await.unwrap_or_default();
            warn!(status = %status, body = %error_body, "Gemini API error");
            return Err(MemoryError::LlmError {
                source: None,
                message: format!("HTTP {status}: {error_body}"),
            });
        }

        let response_body: Value = response.json().await.map_err(|e| MemoryError::LlmError {
            source: Some(Box::new(e)),
            message: "Failed to parse Gemini response JSON".to_string(),
        })?;

        Self::parse_response(&response_body)
    }

    fn model(&self) -> &str {
        &self.config.model
    }

    fn is_reasoning_model(&self) -> bool {
        self.config.model.contains("thinking")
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
        let (system, filtered) = Self::extract_system_instruction(messages);
        let contents = Self::convert_messages(&filtered);
        let body =
            self.build_request_body(system.as_deref(), &contents, tools, tool_choice);

        let url = self.build_url(true);

        debug!(
            url_base = %self.base_url,
            model = %self.config.model,
            "Sending Gemini streaming request"
        );

        let response = self
            .client
            .post(&url)
            .header("content-type", "application/json")
            .header("x-goog-api-key", self.api_key())
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::LlmError {
                source: Some(Box::new(e)),
                message: "Gemini streaming request failed".to_string(),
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

                            if let Some(data) = line.strip_prefix("data: ") {
                                if let Ok(parsed) = serde_json::from_str::<Value>(data) {
                                    // Check for API error
                                    if let Some(error) = parsed.get("error") {
                                        let msg = error["message"]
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

                                    // Extract usage metadata
                                    if let Some(u) =
                                        stream_utils::extract_gemini_usage(&parsed)
                                    {
                                        last_usage = Some(u);
                                    }

                                    // Check finish reason
                                    if let Some(reason) =
                                        parsed["candidates"][0]["finishReason"].as_str()
                                    {
                                        last_finish_reason = Some(
                                            stream_utils::map_gemini_finish_reason(reason),
                                        );
                                    }

                                    // Process parts
                                    if let Some(parts) = parsed["candidates"][0]["content"]
                                        ["parts"]
                                        .as_array()
                                    {
                                        for (i, part) in parts.iter().enumerate() {
                                            // Text content
                                            if let Some(text) = part["text"].as_str() {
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

                                            // Function call (Gemini sends complete
                                            // function calls per chunk, not deltas)
                                            if let Some(fc) = part.get("functionCall") {
                                                let name = fc["name"]
                                                    .as_str()
                                                    .map(|s| s.to_string());
                                                let args = fc
                                                    .get("args")
                                                    .map(|a| a.to_string())
                                                    .unwrap_or_else(|| "{}".to_string());
                                                let id = format!(
                                                    "call_{}",
                                                    uuid::Uuid::new_v4().simple()
                                                );

                                                if tx
                                                    .send(Ok(
                                                        StreamChunk::ToolCallDelta {
                                                            index: i,
                                                            id: Some(id),
                                                            name,
                                                            arguments_delta: args,
                                                        },
                                                    ))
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

            // Emit Done chunk at end of stream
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

// ======================================================================
// Tests
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn make_config(model: &str) -> LlmConfig {
        LlmConfig {
            provider: "google-gemini".to_string(),
            model: model.to_string(),
            api_key: Some("AIza-test-key".to_string()),
            ..Default::default()
        }
    }

    // ------------------------------------------------------------------
    // Constructor tests
    // ------------------------------------------------------------------

    #[test]
    fn test_new_default_base_url() {
        let config = make_config("gemini-2.0-flash");
        let provider = GeminiLlmProvider::new(&config).unwrap();
        assert_eq!(
            provider.base_url,
            "https://generativelanguage.googleapis.com"
        );
        assert_eq!(provider.model(), "gemini-2.0-flash");
    }

    #[test]
    fn test_new_custom_base_url() {
        let config = LlmConfig {
            provider: "google-gemini".to_string(),
            model: "gemini-2.0-flash".to_string(),
            base_url: Some("https://my-proxy.example.com/".to_string()),
            ..Default::default()
        };
        let provider = GeminiLlmProvider::new(&config).unwrap();
        assert_eq!(provider.base_url, "https://my-proxy.example.com");
    }

    #[test]
    fn test_new_custom_timeout() {
        let mut extra = HashMap::new();
        extra.insert("timeout_secs".to_string(), json!(300));
        let config = LlmConfig {
            provider: "google-gemini".to_string(),
            model: "gemini-2.0-flash".to_string(),
            extra,
            ..Default::default()
        };
        let provider = GeminiLlmProvider::new(&config).unwrap();
        assert_eq!(provider.model(), "gemini-2.0-flash");
    }

    // ------------------------------------------------------------------
    // System instruction extraction
    // ------------------------------------------------------------------

    #[test]
    fn test_extract_system_instruction_single() {
        let messages = vec![
            Message::system("You are a helpful assistant."),
            Message::user("Hello"),
        ];
        let (system, filtered) = GeminiLlmProvider::extract_system_instruction(&messages);
        assert_eq!(system.as_deref(), Some("You are a helpful assistant."));
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].role, MessageRole::User);
    }

    #[test]
    fn test_extract_system_instruction_multiple() {
        let messages = vec![
            Message::system("Instruction 1."),
            Message::system("Instruction 2."),
            Message::user("Hello"),
        ];
        let (system, filtered) = GeminiLlmProvider::extract_system_instruction(&messages);
        assert_eq!(
            system.as_deref(),
            Some("Instruction 1.\n\nInstruction 2.")
        );
        assert_eq!(filtered.len(), 1);
    }

    #[test]
    fn test_extract_system_instruction_none() {
        let messages = vec![Message::user("Hello")];
        let (system, filtered) = GeminiLlmProvider::extract_system_instruction(&messages);
        assert!(system.is_none());
        assert_eq!(filtered.len(), 1);
    }

    // ------------------------------------------------------------------
    // Message conversion
    // ------------------------------------------------------------------

    #[test]
    fn test_convert_messages_basic() {
        let messages = vec![Message::user("Hello"), Message::assistant("Hi there!")];
        let refs: Vec<&Message> = messages.iter().collect();
        let converted = GeminiLlmProvider::convert_messages(&refs);

        assert_eq!(converted.len(), 2);
        assert_eq!(converted[0]["role"], "user");
        assert_eq!(converted[0]["parts"][0]["text"], "Hello");
        assert_eq!(converted[1]["role"], "model");
        assert_eq!(converted[1]["parts"][0]["text"], "Hi there!");
    }

    #[test]
    fn test_convert_messages_tool_response() {
        let messages = vec![Message::tool("get_weather", r#"{"temp": 22}"#)];
        let refs: Vec<&Message> = messages.iter().collect();
        let converted = GeminiLlmProvider::convert_messages(&refs);

        assert_eq!(converted.len(), 1);
        assert_eq!(converted[0]["role"], "function");
        let fr = &converted[0]["parts"][0]["functionResponse"];
        assert_eq!(fr["name"], "get_weather");
        assert_eq!(fr["response"]["temp"], 22);
    }

    #[test]
    fn test_convert_messages_tool_response_plain_text() {
        let messages = vec![Message::tool("my_func", "plain text result")];
        let refs: Vec<&Message> = messages.iter().collect();
        let converted = GeminiLlmProvider::convert_messages(&refs);

        let fr = &converted[0]["parts"][0]["functionResponse"];
        assert_eq!(fr["name"], "my_func");
        assert_eq!(fr["response"]["result"], "plain text result");
    }

    #[test]
    fn test_convert_messages_assistant_with_tool_calls() {
        let msg = Message {
            role: MessageRole::Assistant,
            content: MessageContent::Text(String::new()),
            tool_call_id: None,
            tool_calls: Some(vec![ToolCall {
                id: "call_123".to_string(),
                name: "get_weather".to_string(),
                arguments: json!({"city": "Tokyo"}),
            }]),
        };
        let refs: Vec<&Message> = vec![&msg];
        let converted = GeminiLlmProvider::convert_messages(&refs);

        assert_eq!(converted[0]["role"], "model");
        let fc = &converted[0]["parts"][0]["functionCall"];
        assert_eq!(fc["name"], "get_weather");
        assert_eq!(fc["args"]["city"], "Tokyo");
    }

    #[test]
    fn test_convert_messages_merge_consecutive_same_role() {
        // Gemini requires alternating roles; consecutive same-role must merge
        let messages = vec![Message::user("Hello"), Message::user("How are you?")];
        let refs: Vec<&Message> = messages.iter().collect();
        let converted = GeminiLlmProvider::convert_messages(&refs);

        assert_eq!(converted.len(), 1);
        assert_eq!(converted[0]["role"], "user");
        let parts = converted[0]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["text"], "Hello");
        assert_eq!(parts[1]["text"], "How are you?");
    }

    // ------------------------------------------------------------------
    // Content parts conversion
    // ------------------------------------------------------------------

    #[test]
    fn test_convert_content_text() {
        let content = MessageContent::Text("Hello world".to_string());
        let parts = GeminiLlmProvider::convert_content_to_parts(&content);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0]["text"], "Hello world");
    }

    #[test]
    fn test_convert_content_empty_text() {
        let content = MessageContent::Text(String::new());
        let parts = GeminiLlmProvider::convert_content_to_parts(&content);
        assert!(parts.is_empty());
    }

    #[test]
    fn test_convert_content_multimodal() {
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
        let parts = GeminiLlmProvider::convert_content_to_parts(&content);
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0]["text"], "Describe this image");
        assert_eq!(parts[1]["inlineData"]["mimeType"], "image/png");
        assert_eq!(parts[1]["inlineData"]["data"], "iVBOR...");
        assert_eq!(
            parts[2]["fileData"]["fileUri"],
            "https://example.com/img.png"
        );
    }

    // ------------------------------------------------------------------
    // Tool conversion
    // ------------------------------------------------------------------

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
        let converted = GeminiLlmProvider::convert_tools(&tools);
        let arr = converted.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        let decls = arr[0]["functionDeclarations"].as_array().unwrap();
        assert_eq!(decls.len(), 1);
        assert_eq!(decls[0]["name"], "search");
        assert_eq!(decls[0]["description"], "Search the web");
        assert_eq!(decls[0]["parameters"]["type"], "object");
    }

    #[test]
    fn test_convert_tools_multiple() {
        let tools = vec![
            ToolDefinition {
                name: "search".to_string(),
                description: "Search".to_string(),
                parameters: json!({"type": "object"}),
            },
            ToolDefinition {
                name: "calculate".to_string(),
                description: "Calculate".to_string(),
                parameters: json!({"type": "object"}),
            },
        ];
        let converted = GeminiLlmProvider::convert_tools(&tools);
        let decls = converted[0]["functionDeclarations"].as_array().unwrap();
        assert_eq!(decls.len(), 2);
        assert_eq!(decls[0]["name"], "search");
        assert_eq!(decls[1]["name"], "calculate");
    }

    // ------------------------------------------------------------------
    // Tool choice conversion
    // ------------------------------------------------------------------

    #[test]
    fn test_convert_tool_choice_auto() {
        let result = GeminiLlmProvider::convert_tool_choice(&ToolChoice::Auto);
        assert_eq!(result["functionCallingConfig"]["mode"], "AUTO");
    }

    #[test]
    fn test_convert_tool_choice_none() {
        let result = GeminiLlmProvider::convert_tool_choice(&ToolChoice::None);
        assert_eq!(result["functionCallingConfig"]["mode"], "NONE");
    }

    #[test]
    fn test_convert_tool_choice_required() {
        let result = GeminiLlmProvider::convert_tool_choice(&ToolChoice::Required);
        assert_eq!(result["functionCallingConfig"]["mode"], "ANY");
    }

    #[test]
    fn test_convert_tool_choice_named() {
        let result =
            GeminiLlmProvider::convert_tool_choice(&ToolChoice::Named("my_func".to_string()));
        assert_eq!(result["functionCallingConfig"]["mode"], "ANY");
        let allowed = result["functionCallingConfig"]["allowedFunctionNames"]
            .as_array()
            .unwrap();
        assert_eq!(allowed.len(), 1);
        assert_eq!(allowed[0], "my_func");
    }

    // ------------------------------------------------------------------
    // Safety settings
    // ------------------------------------------------------------------

    #[test]
    fn test_default_safety_settings() {
        let settings = GeminiLlmProvider::default_safety_settings();
        assert_eq!(settings.len(), 4);
        assert_eq!(settings[0]["category"], "HARM_CATEGORY_HARASSMENT");
        assert_eq!(settings[0]["threshold"], "BLOCK_ONLY_HIGH");
    }

    #[test]
    fn test_custom_safety_settings() {
        let mut extra = HashMap::new();
        extra.insert(
            "safety_settings".to_string(),
            json!([
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}
            ]),
        );
        let config = LlmConfig {
            provider: "google-gemini".to_string(),
            model: "gemini-2.0-flash".to_string(),
            extra,
            ..Default::default()
        };
        let provider = GeminiLlmProvider::new(&config).unwrap();
        let settings = provider.get_safety_settings();
        assert_eq!(settings.len(), 1);
        assert_eq!(settings[0]["threshold"], "BLOCK_NONE");
    }

    // ------------------------------------------------------------------
    // Request body building
    // ------------------------------------------------------------------

    #[test]
    fn test_build_request_body_basic() {
        let config = LlmConfig {
            provider: "google-gemini".to_string(),
            model: "gemini-2.0-flash".to_string(),
            temperature: Some(0.7),
            max_tokens: Some(2048),
            top_p: Some(0.9),
            ..Default::default()
        };
        let provider = GeminiLlmProvider::new(&config).unwrap();

        let contents = vec![json!({"role": "user", "parts": [{"text": "Hello"}]})];
        let body = provider.build_request_body(
            Some("Be helpful."),
            &contents,
            None,
            None,
        );

        assert!(body.get("systemInstruction").is_some());
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "Be helpful.");
        assert_eq!(body["contents"].as_array().unwrap().len(), 1);

        let gen_config = &body["generationConfig"];
        let temp = gen_config["temperature"].as_f64().unwrap();
        assert!((temp - 0.7).abs() < 0.001);
        assert_eq!(gen_config["maxOutputTokens"], 2048);
        let top_p = gen_config["topP"].as_f64().unwrap();
        assert!((top_p - 0.9).abs() < 0.001);
    }

    #[test]
    fn test_build_request_body_no_system() {
        let config = make_config("gemini-2.0-flash");
        let provider = GeminiLlmProvider::new(&config).unwrap();
        let contents = vec![json!({"role": "user", "parts": [{"text": "Hello"}]})];
        let body = provider.build_request_body(None, &contents, None, None);

        assert!(body.get("systemInstruction").is_none());
        assert_eq!(
            body["generationConfig"]["maxOutputTokens"],
            DEFAULT_MAX_TOKENS
        );
    }

    #[test]
    fn test_build_request_body_with_tools() {
        let config = make_config("gemini-2.0-flash");
        let provider = GeminiLlmProvider::new(&config).unwrap();
        let contents = vec![json!({"role": "user", "parts": [{"text": "Search for cats"}]})];
        let tools = vec![ToolDefinition {
            name: "search".to_string(),
            description: "Search the web".to_string(),
            parameters: json!({"type": "object", "properties": {"query": {"type": "string"}}}),
        }];

        let body = provider.build_request_body(
            None,
            &contents,
            Some(&tools),
            Some(ToolChoice::Auto),
        );

        let tools_arr = body["tools"].as_array().unwrap();
        assert_eq!(tools_arr.len(), 1);
        let decls = tools_arr[0]["functionDeclarations"].as_array().unwrap();
        assert_eq!(decls[0]["name"], "search");
        assert_eq!(
            body["toolConfig"]["functionCallingConfig"]["mode"],
            "AUTO"
        );
    }

    // ------------------------------------------------------------------
    // URL building
    // ------------------------------------------------------------------

    #[test]
    fn test_build_url_non_streaming() {
        let config = LlmConfig {
            provider: "google-gemini".to_string(),
            model: "gemini-2.0-flash".to_string(),
            api_key: Some("AIza-test".to_string()),
            ..Default::default()
        };
        let provider = GeminiLlmProvider::new(&config).unwrap();
        let url = provider.build_url(false);
        // Key must NOT be in the URL (it goes in the x-goog-api-key header).
        assert_eq!(
            url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
        );
        assert!(!url.contains("key="), "API key must not leak into the URL");
        assert_eq!(provider.api_key(), "AIza-test");
    }

    #[test]
    fn test_build_url_streaming() {
        let config = LlmConfig {
            provider: "google-gemini".to_string(),
            model: "gemini-2.0-flash".to_string(),
            api_key: Some("AIza-test".to_string()),
            ..Default::default()
        };
        let provider = GeminiLlmProvider::new(&config).unwrap();
        let url = provider.build_url(true);
        assert_eq!(
            url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:streamGenerateContent?alt=sse"
        );
        assert!(!url.contains("key="), "API key must not leak into the URL");
    }

    #[test]
    fn test_build_url_custom_base() {
        let config = LlmConfig {
            provider: "google-gemini".to_string(),
            model: "gemini-2.0-flash".to_string(),
            api_key: Some("AIza-test".to_string()),
            base_url: Some("https://proxy.example.com".to_string()),
            ..Default::default()
        };
        let provider = GeminiLlmProvider::new(&config).unwrap();
        let url = provider.build_url(false);
        assert!(url.starts_with("https://proxy.example.com/v1beta/models/"));
    }

    // ------------------------------------------------------------------
    // Response parsing
    // ------------------------------------------------------------------

    #[test]
    fn test_parse_response_text() {
        let response = json!({
            "candidates": [{
                "content": {
                    "parts": [{"text": "Hello, how can I help?"}],
                    "role": "model"
                },
                "finishReason": "STOP",
                "index": 0
            }],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 7}
        });

        let result = GeminiLlmProvider::parse_response(&response).unwrap();
        match result {
            LlmResponse::Text(text) => assert_eq!(text, "Hello, how can I help?"),
            LlmResponse::ToolCalls(_) => panic!("Expected text response"),
        }
    }

    #[test]
    fn test_parse_response_tool_call() {
        let response = json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "functionCall": {
                            "name": "get_weather",
                            "args": {"location": "San Francisco"}
                        }
                    }],
                    "role": "model"
                },
                "finishReason": "STOP"
            }]
        });

        let result = GeminiLlmProvider::parse_response(&response).unwrap();
        match result {
            LlmResponse::ToolCalls(calls) => {
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].name, "get_weather");
                assert_eq!(calls[0].arguments["location"], "San Francisco");
                assert!(calls[0].id.starts_with("call_"));
            }
            LlmResponse::Text(_) => panic!("Expected tool calls response"),
        }
    }

    #[test]
    fn test_parse_response_multiple_tool_calls() {
        let response = json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"functionCall": {"name": "search", "args": {"q": "cats"}}},
                        {"functionCall": {"name": "search", "args": {"q": "dogs"}}}
                    ],
                    "role": "model"
                },
                "finishReason": "STOP"
            }]
        });

        let result = GeminiLlmProvider::parse_response(&response).unwrap();
        match result {
            LlmResponse::ToolCalls(calls) => {
                assert_eq!(calls.len(), 2);
                assert_eq!(calls[0].name, "search");
                assert_eq!(calls[1].name, "search");
            }
            LlmResponse::Text(_) => panic!("Expected tool calls response"),
        }
    }

    #[test]
    fn test_parse_response_mixed_text_and_function_call() {
        let response = json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "Let me look that up."},
                        {"functionCall": {"name": "search", "args": {"query": "weather"}}}
                    ],
                    "role": "model"
                },
                "finishReason": "STOP"
            }]
        });

        let result = GeminiLlmProvider::parse_response(&response).unwrap();
        // Tool calls take priority
        match result {
            LlmResponse::ToolCalls(calls) => {
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].name, "search");
            }
            LlmResponse::Text(_) => panic!("Expected tool calls when functionCall present"),
        }
    }

    #[test]
    fn test_parse_response_api_error() {
        let response = json!({
            "error": {
                "code": 400,
                "message": "API key not valid",
                "status": "INVALID_ARGUMENT"
            }
        });

        let result = GeminiLlmProvider::parse_response(&response);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("INVALID_ARGUMENT"));
        assert!(err.contains("API key not valid"));
    }

    #[test]
    fn test_parse_response_safety_block_prompt() {
        let response = json!({
            "promptFeedback": {
                "blockReason": "SAFETY",
                "safetyRatings": [
                    {"category": "HARM_CATEGORY_HARASSMENT", "probability": "HIGH"}
                ]
            }
        });

        let result = GeminiLlmProvider::parse_response(&response);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("safety filter"));
        assert!(err.contains("SAFETY"));
    }

    #[test]
    fn test_parse_response_safety_block_candidate() {
        let response = json!({
            "candidates": [{
                "finishReason": "SAFETY",
                "safetyRatings": [
                    {"category": "HARM_CATEGORY_HARASSMENT", "probability": "HIGH"}
                ]
            }]
        });

        let result = GeminiLlmProvider::parse_response(&response);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("finishReason=SAFETY"));
    }

    #[test]
    fn test_parse_response_empty_candidates() {
        let response = json!({ "candidates": [] });
        let result = GeminiLlmProvider::parse_response(&response);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("no candidates"));
    }

    #[test]
    fn test_parse_response_no_candidates() {
        let response = json!({});
        let result = GeminiLlmProvider::parse_response(&response);
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_response_multiple_text_parts() {
        let response = json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "Hello "},
                        {"text": "world!"}
                    ],
                    "role": "model"
                },
                "finishReason": "STOP"
            }]
        });

        let result = GeminiLlmProvider::parse_response(&response).unwrap();
        match result {
            LlmResponse::Text(text) => assert_eq!(text, "Hello world!"),
            LlmResponse::ToolCalls(_) => panic!("Expected text response"),
        }
    }

    // ------------------------------------------------------------------
    // Capability tests
    // ------------------------------------------------------------------

    #[test]
    fn test_is_reasoning_model() {
        let config = make_config("gemini-2.0-pro-thinking");
        let provider = GeminiLlmProvider::new(&config).unwrap();
        assert!(provider.is_reasoning_model());

        let config2 = make_config("gemini-2.0-flash");
        let provider2 = GeminiLlmProvider::new(&config2).unwrap();
        assert!(!provider2.is_reasoning_model());
    }

    #[test]
    fn test_capabilities() {
        let config = make_config("gemini-2.0-flash");
        let provider = GeminiLlmProvider::new(&config).unwrap();
        assert!(provider.supports_vision());
        assert!(provider.supports_streaming());
        assert!(provider.supports_tool_calling());
    }

    // ------------------------------------------------------------------
    // Full tool use flow test
    // ------------------------------------------------------------------

    #[test]
    fn test_full_tool_use_flow() {
        // Simulate a complete tool use conversation:
        // 1. User asks a question
        // 2. Assistant responds with functionCall
        // 3. Tool sends functionResponse
        // 4. Check all messages convert correctly

        let user_msg = Message::user("What's the weather in Tokyo?");
        let assistant_msg = Message {
            role: MessageRole::Assistant,
            content: MessageContent::Text(String::new()),
            tool_call_id: None,
            tool_calls: Some(vec![ToolCall {
                id: "call_abc".to_string(),
                name: "get_weather".to_string(),
                arguments: json!({"city": "Tokyo"}),
            }]),
        };
        let tool_result = Message::tool("get_weather", r#"{"temp": 22, "condition": "sunny"}"#);

        let all_msgs = vec![user_msg, assistant_msg, tool_result];
        let (system, filtered) = GeminiLlmProvider::extract_system_instruction(&all_msgs);
        assert!(system.is_none());
        assert_eq!(filtered.len(), 3);

        let converted = GeminiLlmProvider::convert_messages(&filtered);
        assert_eq!(converted.len(), 3);

        // User message
        assert_eq!(converted[0]["role"], "user");
        assert_eq!(converted[0]["parts"][0]["text"], "What's the weather in Tokyo?");

        // Assistant with functionCall
        assert_eq!(converted[1]["role"], "model");
        let fc = &converted[1]["parts"][0]["functionCall"];
        assert_eq!(fc["name"], "get_weather");
        assert_eq!(fc["args"]["city"], "Tokyo");

        // Tool response with functionResponse
        assert_eq!(converted[2]["role"], "function");
        let fr = &converted[2]["parts"][0]["functionResponse"];
        assert_eq!(fr["name"], "get_weather");
        assert_eq!(fr["response"]["temp"], 22);
        assert_eq!(fr["response"]["condition"], "sunny");
    }

    // ------------------------------------------------------------------
    // Integration tests (require GOOGLE_API_KEY)
    // ------------------------------------------------------------------

    #[tokio::test]
    #[ignore]
    async fn test_integration_gemini_chat() {
        let config = LlmConfig {
            provider: "google-gemini".to_string(),
            model: "gemini-2.0-flash".to_string(),
            api_key: std::env::var("GOOGLE_API_KEY").ok(),
            ..Default::default()
        };
        let provider = GeminiLlmProvider::new(&config).unwrap();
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
    async fn test_integration_gemini_tool_calling() {
        let config = LlmConfig {
            provider: "google-gemini".to_string(),
            model: "gemini-2.0-flash".to_string(),
            api_key: std::env::var("GOOGLE_API_KEY").ok(),
            ..Default::default()
        };
        let provider = GeminiLlmProvider::new(&config).unwrap();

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
    async fn test_integration_gemini_system_instruction() {
        let config = LlmConfig {
            provider: "google-gemini".to_string(),
            model: "gemini-2.0-flash".to_string(),
            api_key: std::env::var("GOOGLE_API_KEY").ok(),
            ..Default::default()
        };
        let provider = GeminiLlmProvider::new(&config).unwrap();
        let messages = vec![
            Message::system("Always respond with exactly one word."),
            Message::user("What color is the sky?"),
        ];
        let result = provider.generate_response(&messages, None, None).await;
        assert!(result.is_ok(), "System instruction should work: {result:?}");
    }

    #[tokio::test]
    #[ignore]
    async fn test_integration_gemini_streaming() {
        let config = LlmConfig {
            provider: "google-gemini".to_string(),
            model: "gemini-2.0-flash".to_string(),
            api_key: std::env::var("GOOGLE_API_KEY").ok(),
            ..Default::default()
        };
        let provider = GeminiLlmProvider::new(&config).unwrap();
        let messages = vec![Message::user("Count from 1 to 5.")];
        let stream_result = provider
            .generate_response_stream(&messages, None, None)
            .await;
        assert!(stream_result.is_ok(), "Stream creation should succeed");
    }

    #[tokio::test]
    #[ignore]
    async fn test_integration_gemini_custom_safety_settings() {
        let mut extra = HashMap::new();
        extra.insert(
            "safety_settings".to_string(),
            json!([
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_ONLY_HIGH"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"}
            ]),
        );
        let config = LlmConfig {
            provider: "google-gemini".to_string(),
            model: "gemini-2.0-flash".to_string(),
            api_key: std::env::var("GOOGLE_API_KEY").ok(),
            extra,
            ..Default::default()
        };
        let provider = GeminiLlmProvider::new(&config).unwrap();
        let messages = vec![Message::user("Say hello.")];
        let result = provider.generate_response(&messages, None, None).await;
        assert!(
            result.is_ok(),
            "Custom safety settings should work: {result:?}"
        );
    }

    #[tokio::test]
    #[ignore]
    async fn test_integration_gemini_invalid_key() {
        let config = LlmConfig {
            provider: "google-gemini".to_string(),
            model: "gemini-2.0-flash".to_string(),
            api_key: Some("AIza-invalid-key".to_string()),
            ..Default::default()
        };
        let provider = GeminiLlmProvider::new(&config).unwrap();
        let messages = vec![Message::user("Hello")];
        let result = provider.generate_response(&messages, None, None).await;
        assert!(result.is_err(), "Invalid key should fail");
    }
}
