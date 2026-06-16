//! MCP Server implementation using JSON-RPC 2.0 over stdio transport.
//!
//! Implements the Model Context Protocol lifecycle:
//!   initialize → initialized (notification) → tools/list | tools/call → shutdown
//!
//! Communication is newline-delimited JSON on stdin/stdout.

pub mod tools;

use std::sync::Arc;

use memorus_core::config::MemorusConfig;
use memorus_core::memory::AsyncMemory;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use tools::{all_tool_definitions, dispatch_tool};

// ---------------------------------------------------------------------------
// JSON-RPC 2.0 constants
// ---------------------------------------------------------------------------

const JSONRPC_VERSION: &str = "2.0";
const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;

// ---------------------------------------------------------------------------
// MCP Server
// ---------------------------------------------------------------------------

/// MCP Server that communicates over stdio using JSON-RPC 2.0.
pub struct McpServer {
    memory: Arc<AsyncMemory>,
    initialized: bool,
}

impl McpServer {
    /// Create a new MCP Server with default configuration.
    pub async fn new(config_path: Option<&str>) -> Result<Self, Box<dyn std::error::Error>> {
        let config = if let Some(path) = config_path {
            MemorusConfig::from_file(path)?
        } else {
            MemorusConfig::default()
        };

        // Honour config.memory.vector_store so a persistent backend (e.g.
        // sqlite with a path) is used in deployment; falls back to the
        // transient mock store when the config selects an in-memory one.
        let memory = crate::memory_factory::build_memory_from_config(config).await?;

        Ok(Self {
            memory: Arc::new(memory),
            initialized: false,
        })
    }

    /// Create a new MCP Server from an existing AsyncMemory instance.
    pub fn from_memory(memory: Arc<AsyncMemory>) -> Self {
        Self {
            memory,
            initialized: false,
        }
    }

    /// Run the stdio event loop. Reads JSON-RPC requests from stdin,
    /// dispatches them, and writes responses to stdout.
    pub async fn run_stdio(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let stdin = tokio::io::stdin();
        let mut stdout = tokio::io::stdout();
        let reader = BufReader::new(stdin);
        let mut lines = reader.lines();

        tracing::info!("MCP Server: waiting for JSON-RPC requests on stdin");

        while let Some(line) = lines.next_line().await? {
            let line = line.trim().to_string();
            if line.is_empty() {
                continue;
            }

            let response = self.handle_message(&line).await;

            // Notifications (no "id") produce no response
            if let Some(resp) = response {
                let resp_str = serde_json::to_string(&resp)?;
                stdout.write_all(resp_str.as_bytes()).await?;
                stdout.write_all(b"\n").await?;
                stdout.flush().await?;
            }
        }

        tracing::info!("MCP Server: stdin closed, shutting down");
        Ok(())
    }

    /// Process a single JSON-RPC message and return an optional response.
    /// Returns `None` for notifications (messages without an "id" field).
    pub async fn handle_message(&mut self, raw: &str) -> Option<Value> {
        let parsed: Value = match serde_json::from_str(raw) {
            Ok(v) => v,
            Err(_) => {
                return Some(make_error_response(
                    Value::Null,
                    PARSE_ERROR,
                    "Parse error: invalid JSON",
                ));
            }
        };

        let id = parsed.get("id").cloned();
        let method = parsed.get("method").and_then(|m| m.as_str());

        // Notifications have no "id" field — no response is sent.
        let is_notification = id.is_none();

        let method = match method {
            Some(m) => m.to_string(),
            None => {
                if is_notification {
                    return None;
                }
                return Some(make_error_response(
                    id.unwrap_or(Value::Null),
                    INVALID_REQUEST,
                    "Missing 'method' field",
                ));
            }
        };

        let params = parsed.get("params").cloned().unwrap_or(json!({}));

        let result = match method.as_str() {
            "initialize" => self.handle_initialize(&params),
            "notifications/initialized" | "initialized" => {
                self.handle_initialized_notification();
                return None; // notification: no response
            }
            // Tools must not be reachable until the client has completed the
            // initialize handshake (R-SERVER-9).
            "tools/list" if !self.initialized => {
                Err((INVALID_REQUEST, "Server not initialized".to_string()))
            }
            "tools/call" if !self.initialized => {
                Err((INVALID_REQUEST, "Server not initialized".to_string()))
            }
            "tools/list" => self.handle_tools_list(),
            "tools/call" => self.handle_tools_call(&params).await,
            "shutdown" => {
                tracing::info!("MCP Server: received shutdown request");
                Ok(json!({}))
            }
            "ping" => Ok(json!({})),
            _ => Err((
                METHOD_NOT_FOUND,
                format!("Method not found: {method}"),
            )),
        };

        if is_notification {
            return None;
        }

        let resp_id = id.unwrap_or(Value::Null);
        Some(match result {
            Ok(value) => make_success_response(resp_id, value),
            Err((code, msg)) => make_error_response(resp_id, code, &msg),
        })
    }

    /// Handle `initialize` — return server capabilities.
    fn handle_initialize(&mut self, _params: &Value) -> Result<Value, (i64, String)> {
        Ok(json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {
                    "listChanged": false
                }
            },
            "serverInfo": {
                "name": "memorus",
                "version": env!("CARGO_PKG_VERSION")
            }
        }))
    }

    /// Handle `notifications/initialized` — mark the server as ready.
    fn handle_initialized_notification(&mut self) {
        self.initialized = true;
        tracing::info!("MCP Server: initialized notification received, server ready");
    }

    /// Handle `tools/list` — return all tool definitions.
    fn handle_tools_list(&self) -> Result<Value, (i64, String)> {
        let tools = all_tool_definitions();
        Ok(json!({ "tools": tools }))
    }

    /// Handle `tools/call` — dispatch to the appropriate tool handler.
    async fn handle_tools_call(&self, params: &Value) -> Result<Value, (i64, String)> {
        let tool_name = params
            .get("name")
            .and_then(|n| n.as_str())
            .ok_or((INVALID_REQUEST, "Missing 'name' in tools/call".to_string()))?;

        let arguments = params
            .get("arguments")
            .cloned()
            .unwrap_or(json!({}));

        match dispatch_tool(&self.memory, tool_name, arguments).await {
            Ok(value) => {
                // MCP tools/call response wraps content in a specific format
                Ok(json!({
                    "content": [
                        {
                            "type": "text",
                            "text": serde_json::to_string_pretty(&value).unwrap_or_default()
                        }
                    ]
                }))
            }
            Err(msg) => {
                // Return MCP tool error as isError content
                Ok(json!({
                    "content": [
                        {
                            "type": "text",
                            "text": msg
                        }
                    ],
                    "isError": true
                }))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// JSON-RPC helpers
// ---------------------------------------------------------------------------

fn make_success_response(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": JSONRPC_VERSION,
        "id": id,
        "result": result,
    })
}

fn make_error_response(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": JSONRPC_VERSION,
        "id": id,
        "error": {
            "code": code,
            "message": message,
        },
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    async fn make_test_server() -> McpServer {
        let memory = AsyncMemory::default_async()
            .await
            .expect("default memory");
        McpServer::from_memory(Arc::new(memory))
    }

    #[tokio::test]
    async fn test_parse_error() {
        let mut server = make_test_server().await;
        let resp = server.handle_message("not json").await;
        assert!(resp.is_some());
        let resp = resp.unwrap();
        assert!(resp.get("error").is_some());
        assert_eq!(resp["error"]["code"], PARSE_ERROR);
    }

    #[tokio::test]
    async fn test_missing_method() {
        let mut server = make_test_server().await;
        let resp = server
            .handle_message(r#"{"jsonrpc":"2.0","id":1}"#)
            .await;
        assert!(resp.is_some());
        let resp = resp.unwrap();
        assert!(resp.get("error").is_some());
        assert_eq!(resp["error"]["code"], INVALID_REQUEST);
    }

    #[tokio::test]
    async fn test_method_not_found() {
        let mut server = make_test_server().await;
        let resp = server
            .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"nonexistent"}"#)
            .await;
        assert!(resp.is_some());
        let resp = resp.unwrap();
        assert_eq!(resp["error"]["code"], METHOD_NOT_FOUND);
    }

    #[tokio::test]
    async fn test_initialize() {
        let mut server = make_test_server().await;
        let resp = server
            .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
            .await;
        assert!(resp.is_some());
        let resp = resp.unwrap();
        assert!(resp.get("result").is_some());
        let result = &resp["result"];
        assert_eq!(result["protocolVersion"], "2024-11-05");
        assert!(result.get("capabilities").is_some());
        assert!(result.get("serverInfo").is_some());
        assert_eq!(result["serverInfo"]["name"], "memorus");
    }

    #[tokio::test]
    async fn test_initialized_notification() {
        let mut server = make_test_server().await;
        assert!(!server.initialized);

        // Notification has no "id"
        let resp = server
            .handle_message(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
            .await;
        // Notifications produce no response
        assert!(resp.is_none());
        assert!(server.initialized);
    }

    #[tokio::test]
    async fn test_tools_list() {
        let mut server = make_test_server().await;
        server.initialized = true; // tools require the initialize handshake
        let resp = server
            .handle_message(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#)
            .await;
        assert!(resp.is_some());
        let resp = resp.unwrap();
        let tools = resp["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 9);

        // Verify all tools have name, description, inputSchema
        for tool in tools {
            assert!(tool.get("name").is_some());
            assert!(tool.get("description").is_some());
            assert!(tool.get("inputSchema").is_some());
        }
    }

    #[tokio::test]
    async fn test_tools_rejected_before_initialize() {
        // R-SERVER-9: tools/list and tools/call must be refused until the
        // client has completed the initialize handshake.
        let mut server = make_test_server().await;
        assert!(!server.initialized);

        let list = server
            .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
            .await
            .unwrap();
        assert_eq!(list["error"]["code"], INVALID_REQUEST);

        let call = server
            .handle_message(
                r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"search_memory","arguments":{"query":"x"}}}"#,
            )
            .await
            .unwrap();
        assert_eq!(call["error"]["code"], INVALID_REQUEST);
    }

    #[tokio::test]
    async fn test_tools_call_search() {
        let mut server = make_test_server().await;
        server.initialized = true; // tools require the initialize handshake
        let msg = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "search_memory",
                "arguments": { "query": "test" }
            }
        });
        let resp = server
            .handle_message(&serde_json::to_string(&msg).unwrap())
            .await
            .unwrap();
        assert!(resp.get("result").is_some());
        let content = resp["result"]["content"].as_array().unwrap();
        assert!(!content.is_empty());
        assert_eq!(content[0]["type"], "text");
    }

    #[tokio::test]
    async fn test_tools_call_missing_name() {
        let mut server = make_test_server().await;
        let msg = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "arguments": { "query": "test" }
            }
        });
        let resp = server
            .handle_message(&serde_json::to_string(&msg).unwrap())
            .await
            .unwrap();
        assert!(resp.get("error").is_some());
    }

    #[tokio::test]
    async fn test_tools_call_error_is_error() {
        let mut server = make_test_server().await;
        server.initialized = true; // tools require the initialize handshake
        let msg = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "search_memory",
                "arguments": {}
            }
        });
        let resp = server
            .handle_message(&serde_json::to_string(&msg).unwrap())
            .await
            .unwrap();
        // Deserialization failure leads to isError content
        let result = &resp["result"];
        assert_eq!(result["isError"], true);
    }

    #[tokio::test]
    async fn test_shutdown() {
        let mut server = make_test_server().await;
        let resp = server
            .handle_message(r#"{"jsonrpc":"2.0","id":99,"method":"shutdown"}"#)
            .await;
        assert!(resp.is_some());
        let resp = resp.unwrap();
        assert!(resp.get("result").is_some());
    }

    #[tokio::test]
    async fn test_ping() {
        let mut server = make_test_server().await;
        let resp = server
            .handle_message(r#"{"jsonrpc":"2.0","id":10,"method":"ping"}"#)
            .await
            .unwrap();
        assert!(resp.get("result").is_some());
    }

    #[tokio::test]
    async fn test_full_lifecycle() {
        let mut server = make_test_server().await;

        // 1. initialize
        let resp = server
            .handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
            .await
            .unwrap();
        assert!(resp.get("result").is_some());

        // 2. initialized notification
        let resp = server
            .handle_message(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
            .await;
        assert!(resp.is_none());
        assert!(server.initialized);

        // 3. tools/list
        let resp = server
            .handle_message(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#)
            .await
            .unwrap();
        assert_eq!(resp["result"]["tools"].as_array().unwrap().len(), 9);

        // 4. tools/call (add_memory)
        let msg = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "add_memory",
                "arguments": { "content": "MCP lifecycle test" }
            }
        });
        let resp = server
            .handle_message(&serde_json::to_string(&msg).unwrap())
            .await
            .unwrap();
        assert!(resp.get("result").is_some());

        // 5. tools/call (search)
        let msg = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "search_memory",
                "arguments": { "query": "lifecycle" }
            }
        });
        let resp = server
            .handle_message(&serde_json::to_string(&msg).unwrap())
            .await
            .unwrap();
        assert!(resp.get("result").is_some());

        // 6. shutdown
        let resp = server
            .handle_message(r#"{"jsonrpc":"2.0","id":99,"method":"shutdown"}"#)
            .await
            .unwrap();
        assert!(resp.get("result").is_some());
    }

    #[test]
    fn test_make_success_response() {
        let resp = make_success_response(json!(1), json!({"ok": true}));
        assert_eq!(resp["jsonrpc"], "2.0");
        assert_eq!(resp["id"], 1);
        assert_eq!(resp["result"]["ok"], true);
    }

    #[test]
    fn test_make_error_response() {
        let resp = make_error_response(json!(1), -32600, "bad request");
        assert_eq!(resp["jsonrpc"], "2.0");
        assert_eq!(resp["id"], 1);
        assert_eq!(resp["error"]["code"], -32600);
        assert_eq!(resp["error"]["message"], "bad request");
    }
}
