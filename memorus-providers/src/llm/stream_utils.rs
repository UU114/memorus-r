//! Shared streaming utilities: SSE line parsing, ToolCallAccumulator, and
//! timeout/retry wrappers for LLM streaming responses.

use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use futures_core::Stream;
use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{FinishReason, StreamChunk, ToolCall, Usage};
use tokio::time::{Instant, Sleep};

// ---------------------------------------------------------------------------
// ToolCallAccumulator
// ---------------------------------------------------------------------------

/// Partial tool call being accumulated from streaming deltas.
#[derive(Debug, Default)]
struct PartialToolCall {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
}

/// Accumulates `StreamChunk::ToolCallDelta` fragments and produces complete
/// `Vec<ToolCall>` once the stream is done.
#[derive(Debug, Default)]
pub struct ToolCallAccumulator {
    calls: Vec<PartialToolCall>,
}

impl ToolCallAccumulator {
    /// Create a new empty accumulator.
    pub fn new() -> Self {
        Self { calls: Vec::new() }
    }

    /// Feed a streaming chunk. Only `ToolCallDelta` variants are consumed;
    /// other chunk types are silently ignored.
    pub fn feed(&mut self, chunk: &StreamChunk) {
        if let StreamChunk::ToolCallDelta {
            index,
            id,
            name,
            arguments_delta,
        } = chunk
        {
            // Grow the vec as needed
            while self.calls.len() <= *index {
                self.calls.push(PartialToolCall::default());
            }
            let partial = &mut self.calls[*index];
            if let Some(id_val) = id {
                partial.id = Some(id_val.clone());
            }
            if let Some(name_val) = name {
                partial.name = Some(name_val.clone());
            }
            partial.arguments.push_str(arguments_delta);
        }
    }

    /// Whether any tool call deltas have been accumulated.
    pub fn has_calls(&self) -> bool {
        !self.calls.is_empty()
    }

    /// Finalize accumulated deltas into complete `ToolCall` values.
    ///
    /// Each partial call's `arguments` string is parsed as JSON. If parsing
    /// fails, the raw string is wrapped in a JSON string value.
    pub fn finalize(&self) -> Result<Vec<ToolCall>> {
        self.calls
            .iter()
            .map(|p| {
                let arguments: serde_json::Value =
                    serde_json::from_str(&p.arguments).unwrap_or_else(|_| {
                        serde_json::Value::String(p.arguments.clone())
                    });
                Ok(ToolCall {
                    id: p.id.clone().unwrap_or_default(),
                    name: p.name.clone().unwrap_or_default(),
                    arguments,
                })
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// FinishReason mapping helpers
// ---------------------------------------------------------------------------

/// Map an OpenAI finish_reason string to `FinishReason`.
pub fn map_openai_finish_reason(reason: &str) -> FinishReason {
    match reason {
        "stop" => FinishReason::Stop,
        "tool_calls" => FinishReason::ToolCalls,
        "length" => FinishReason::Length,
        "content_filter" => FinishReason::Safety,
        other => FinishReason::Other(other.to_string()),
    }
}

/// Map an Anthropic stop_reason string to `FinishReason`.
pub fn map_anthropic_finish_reason(reason: &str) -> FinishReason {
    match reason {
        "end_turn" => FinishReason::Stop,
        "tool_use" => FinishReason::ToolCalls,
        "max_tokens" => FinishReason::Length,
        other => FinishReason::Other(other.to_string()),
    }
}

/// Map a Gemini finishReason string to `FinishReason`.
pub fn map_gemini_finish_reason(reason: &str) -> FinishReason {
    match reason {
        "STOP" => FinishReason::Stop,
        "MAX_TOKENS" => FinishReason::Length,
        "SAFETY" => FinishReason::Safety,
        // Gemini doesn't have a direct "tool_calls" finish reason;
        // function calls simply appear in parts
        other => FinishReason::Other(other.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Usage extraction helpers
// ---------------------------------------------------------------------------

/// Extract `Usage` from an OpenAI-style JSON object (in `usage` field).
pub fn extract_openai_usage(json: &serde_json::Value) -> Option<Usage> {
    let u = json.get("usage")?;
    Some(Usage {
        prompt_tokens: u["prompt_tokens"].as_u64().unwrap_or(0) as u32,
        completion_tokens: u["completion_tokens"].as_u64().unwrap_or(0) as u32,
        total_tokens: u["total_tokens"].as_u64().unwrap_or(0) as u32,
    })
}

/// Extract `Usage` from an Anthropic message_start or message_delta JSON.
pub fn extract_anthropic_usage(json: &serde_json::Value) -> Option<Usage> {
    // message_start: {"type":"message_start","message":{"usage":{"input_tokens":N,"output_tokens":N}}}
    let u = json
        .get("message")
        .and_then(|m| m.get("usage"))
        .or_else(|| json.get("usage"))?;
    let input = u["input_tokens"].as_u64().unwrap_or(0) as u32;
    let output = u["output_tokens"].as_u64().unwrap_or(0) as u32;
    Some(Usage {
        prompt_tokens: input,
        completion_tokens: output,
        total_tokens: input + output,
    })
}

/// Extract `Usage` from a Gemini response JSON.
pub fn extract_gemini_usage(json: &serde_json::Value) -> Option<Usage> {
    let u = json.get("usageMetadata")?;
    Some(Usage {
        prompt_tokens: u["promptTokenCount"].as_u64().unwrap_or(0) as u32,
        completion_tokens: u["candidatesTokenCount"].as_u64().unwrap_or(0) as u32,
        total_tokens: u["totalTokenCount"].as_u64().unwrap_or(0) as u32,
    })
}

// ---------------------------------------------------------------------------
// TimeoutStream wrapper
// ---------------------------------------------------------------------------

/// Default timeout for receiving the first chunk from a stream.
const FIRST_CHUNK_TIMEOUT: Duration = Duration::from_secs(30);
/// Default timeout between consecutive chunks.
const INTER_CHUNK_TIMEOUT: Duration = Duration::from_secs(15);

pin_project_lite::pin_project! {
    /// Wraps an inner `Stream<Item = Result<StreamChunk>>` with per-chunk
    /// timeout enforcement.
    ///
    /// - The first chunk must arrive within `first_chunk_timeout`.
    /// - Each subsequent chunk must arrive within `inter_chunk_timeout`.
    ///
    /// On timeout, the stream yields a `MemoryError::LlmError` with a
    /// descriptive "Stream timeout" message and then terminates.
    pub struct TimeoutStream<S> {
        #[pin]
        inner: S,
        #[pin]
        deadline: Sleep,
        first_chunk_received: bool,
        first_chunk_timeout: Duration,
        inter_chunk_timeout: Duration,
        done: bool,
    }
}

impl<S> TimeoutStream<S>
where
    S: Stream<Item = Result<StreamChunk>>,
{
    /// Wrap `inner` with default timeout values.
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            deadline: tokio::time::sleep(FIRST_CHUNK_TIMEOUT),
            first_chunk_received: false,
            first_chunk_timeout: FIRST_CHUNK_TIMEOUT,
            inter_chunk_timeout: INTER_CHUNK_TIMEOUT,
            done: false,
        }
    }
}

impl<S> Stream for TimeoutStream<S>
where
    S: Stream<Item = Result<StreamChunk>>,
{
    type Item = Result<StreamChunk>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.project();

        if *this.done {
            return Poll::Ready(None);
        }

        // Poll the inner stream first
        match this.inner.poll_next(cx) {
            Poll::Ready(Some(item)) => {
                *this.first_chunk_received = true;
                // Reset deadline for next chunk
                this.deadline
                    .reset(Instant::now() + *this.inter_chunk_timeout);
                Poll::Ready(Some(item))
            }
            Poll::Ready(None) => {
                *this.done = true;
                Poll::Ready(None)
            }
            Poll::Pending => {
                // Check timeout
                match this.deadline.poll(cx) {
                    Poll::Ready(()) => {
                        *this.done = true;
                        let kind = if *this.first_chunk_received {
                            "inter-chunk"
                        } else {
                            "first-chunk"
                        };
                        let timeout_dur = if *this.first_chunk_received {
                            *this.inter_chunk_timeout
                        } else {
                            *this.first_chunk_timeout
                        };
                        Poll::Ready(Some(Err(MemoryError::LlmError {
                            source: None,
                            message: format!(
                                "Stream timeout ({kind}): no data received within {timeout_dur:?}"
                            ),
                        })))
                    }
                    Poll::Pending => Poll::Pending,
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Retry helper
// ---------------------------------------------------------------------------

/// Maximum number of retry attempts for stream creation.
const MAX_RETRIES: u32 = 3;

/// Execute an async function that creates a stream, retrying on transient
/// failures with exponential back-off (1s, 2s, 4s).
///
/// The closure `f` is called up to `MAX_RETRIES + 1` times (1 initial + 3
/// retries). Only errors are retried; a successful stream creation returns
/// immediately.
pub async fn with_retry<F, Fut, S>(f: F) -> Result<Pin<Box<TimeoutStream<S>>>>
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = Result<S>>,
    S: Stream<Item = Result<StreamChunk>> + Send + 'static,
{
    let mut last_err = None;
    for attempt in 0..=MAX_RETRIES {
        match f().await {
            Ok(stream) => {
                return Ok(Box::pin(TimeoutStream::new(stream)));
            }
            Err(e) => {
                last_err = Some(e);
                if attempt < MAX_RETRIES {
                    let backoff = Duration::from_secs(1 << attempt); // 1, 2, 4
                    tokio::time::sleep(backoff).await;
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| MemoryError::LlmError {
        source: None,
        message: "Stream creation failed after retries".to_string(),
    }))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_call_accumulator_empty() {
        let acc = ToolCallAccumulator::new();
        assert!(!acc.has_calls());
        let calls = acc.finalize().unwrap();
        assert!(calls.is_empty());
    }

    #[test]
    fn test_tool_call_accumulator_single_call() {
        let mut acc = ToolCallAccumulator::new();

        // First delta: id + name
        acc.feed(&StreamChunk::ToolCallDelta {
            index: 0,
            id: Some("call-123".to_string()),
            name: Some("get_weather".to_string()),
            arguments_delta: String::new(),
        });

        // Subsequent deltas: arguments fragments
        acc.feed(&StreamChunk::ToolCallDelta {
            index: 0,
            id: None,
            name: None,
            arguments_delta: r#"{"city""#.to_string(),
        });
        acc.feed(&StreamChunk::ToolCallDelta {
            index: 0,
            id: None,
            name: None,
            arguments_delta: r#":"Tokyo"}"#.to_string(),
        });

        assert!(acc.has_calls());
        let calls = acc.finalize().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call-123");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, serde_json::json!({"city": "Tokyo"}));
    }

    #[test]
    fn test_tool_call_accumulator_multiple_calls() {
        let mut acc = ToolCallAccumulator::new();

        acc.feed(&StreamChunk::ToolCallDelta {
            index: 0,
            id: Some("call-1".to_string()),
            name: Some("search".to_string()),
            arguments_delta: r#"{"query":"rust"}"#.to_string(),
        });
        acc.feed(&StreamChunk::ToolCallDelta {
            index: 1,
            id: Some("call-2".to_string()),
            name: Some("calc".to_string()),
            arguments_delta: r#"{"expr":"1+1"}"#.to_string(),
        });

        let calls = acc.finalize().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "search");
        assert_eq!(calls[1].name, "calc");
    }

    #[test]
    fn test_tool_call_accumulator_ignores_non_delta_chunks() {
        let mut acc = ToolCallAccumulator::new();
        acc.feed(&StreamChunk::Text("hello".to_string()));
        acc.feed(&StreamChunk::Done {
            finish_reason: None,
            usage: None,
        });
        assert!(!acc.has_calls());
    }

    #[test]
    fn test_tool_call_accumulator_invalid_json_fallback() {
        let mut acc = ToolCallAccumulator::new();
        acc.feed(&StreamChunk::ToolCallDelta {
            index: 0,
            id: Some("call-x".to_string()),
            name: Some("func".to_string()),
            arguments_delta: "not valid json{".to_string(),
        });

        let calls = acc.finalize().unwrap();
        assert_eq!(calls.len(), 1);
        // Falls back to wrapping in a JSON string
        assert_eq!(
            calls[0].arguments,
            serde_json::Value::String("not valid json{".to_string())
        );
    }

    #[test]
    fn test_map_openai_finish_reason() {
        assert_eq!(map_openai_finish_reason("stop"), FinishReason::Stop);
        assert_eq!(
            map_openai_finish_reason("tool_calls"),
            FinishReason::ToolCalls
        );
        assert_eq!(map_openai_finish_reason("length"), FinishReason::Length);
        assert_eq!(
            map_openai_finish_reason("content_filter"),
            FinishReason::Safety
        );
        assert_eq!(
            map_openai_finish_reason("other_reason"),
            FinishReason::Other("other_reason".to_string())
        );
    }

    #[test]
    fn test_map_anthropic_finish_reason() {
        assert_eq!(map_anthropic_finish_reason("end_turn"), FinishReason::Stop);
        assert_eq!(
            map_anthropic_finish_reason("tool_use"),
            FinishReason::ToolCalls
        );
        assert_eq!(
            map_anthropic_finish_reason("max_tokens"),
            FinishReason::Length
        );
    }

    #[test]
    fn test_map_gemini_finish_reason() {
        assert_eq!(map_gemini_finish_reason("STOP"), FinishReason::Stop);
        assert_eq!(
            map_gemini_finish_reason("MAX_TOKENS"),
            FinishReason::Length
        );
        assert_eq!(map_gemini_finish_reason("SAFETY"), FinishReason::Safety);
    }

    #[test]
    fn test_extract_openai_usage() {
        let json = serde_json::json!({
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30
            }
        });
        let u = extract_openai_usage(&json).unwrap();
        assert_eq!(u.prompt_tokens, 10);
        assert_eq!(u.completion_tokens, 20);
        assert_eq!(u.total_tokens, 30);
    }

    #[test]
    fn test_extract_openai_usage_missing() {
        let json = serde_json::json!({});
        assert!(extract_openai_usage(&json).is_none());
    }

    #[test]
    fn test_extract_anthropic_usage() {
        let json = serde_json::json!({
            "message": {
                "usage": {
                    "input_tokens": 5,
                    "output_tokens": 15
                }
            }
        });
        let u = extract_anthropic_usage(&json).unwrap();
        assert_eq!(u.prompt_tokens, 5);
        assert_eq!(u.completion_tokens, 15);
        assert_eq!(u.total_tokens, 20);
    }

    #[test]
    fn test_extract_gemini_usage() {
        let json = serde_json::json!({
            "usageMetadata": {
                "promptTokenCount": 8,
                "candidatesTokenCount": 12,
                "totalTokenCount": 20
            }
        });
        let u = extract_gemini_usage(&json).unwrap();
        assert_eq!(u.prompt_tokens, 8);
        assert_eq!(u.completion_tokens, 12);
        assert_eq!(u.total_tokens, 20);
    }

    #[test]
    fn test_extract_anthropic_usage_missing() {
        assert!(extract_anthropic_usage(&serde_json::json!({})).is_none());
    }

    #[test]
    fn test_extract_anthropic_usage_direct_usage_key() {
        // Anthropic message_delta has usage at top level
        let json = serde_json::json!({
            "usage": {
                "input_tokens": 3,
                "output_tokens": 7
            }
        });
        let u = extract_anthropic_usage(&json).unwrap();
        assert_eq!(u.prompt_tokens, 3);
        assert_eq!(u.completion_tokens, 7);
        assert_eq!(u.total_tokens, 10);
    }

    #[test]
    fn test_extract_gemini_usage_missing() {
        assert!(extract_gemini_usage(&serde_json::json!({})).is_none());
    }

    #[test]
    fn test_extract_openai_usage_partial_fields() {
        // Missing some fields should default to 0
        let json = serde_json::json!({
            "usage": {
                "prompt_tokens": 5
            }
        });
        let u = extract_openai_usage(&json).unwrap();
        assert_eq!(u.prompt_tokens, 5);
        assert_eq!(u.completion_tokens, 0);
        assert_eq!(u.total_tokens, 0);
    }

    #[test]
    fn test_map_openai_finish_reason_unknown() {
        assert_eq!(
            map_openai_finish_reason("something_new"),
            FinishReason::Other("something_new".to_string())
        );
    }

    #[test]
    fn test_map_anthropic_finish_reason_unknown() {
        assert_eq!(
            map_anthropic_finish_reason("custom_reason"),
            FinishReason::Other("custom_reason".to_string())
        );
    }

    #[test]
    fn test_map_gemini_finish_reason_unknown() {
        assert_eq!(
            map_gemini_finish_reason("BLOCKLIST"),
            FinishReason::Other("BLOCKLIST".to_string())
        );
    }

    #[test]
    fn test_tool_call_accumulator_missing_id_and_name() {
        // If no id/name deltas ever arrive, finalize uses empty defaults
        let mut acc = ToolCallAccumulator::new();
        acc.feed(&StreamChunk::ToolCallDelta {
            index: 0,
            id: None,
            name: None,
            arguments_delta: r#"{"x":1}"#.to_string(),
        });
        let calls = acc.finalize().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "");
        assert_eq!(calls[0].name, "");
        assert_eq!(calls[0].arguments, serde_json::json!({"x": 1}));
    }

    #[test]
    fn test_tool_call_accumulator_sparse_indices() {
        // Index 2 without 0 or 1 should still work (grows vec)
        let mut acc = ToolCallAccumulator::new();
        acc.feed(&StreamChunk::ToolCallDelta {
            index: 2,
            id: Some("call-sparse".to_string()),
            name: Some("func".to_string()),
            arguments_delta: r#"{}"#.to_string(),
        });
        let calls = acc.finalize().unwrap();
        assert_eq!(calls.len(), 3);
        // Index 0 and 1 are default (empty)
        assert_eq!(calls[0].id, "");
        assert_eq!(calls[0].name, "");
        // Index 2 has the actual call
        assert_eq!(calls[2].id, "call-sparse");
        assert_eq!(calls[2].name, "func");
    }
}
