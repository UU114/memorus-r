//! MCP Server end-to-end integration tests.
//!
//! Tests the full JSON-RPC 2.0 lifecycle: initialize, tools/list, tools/call,
//! and shutdown. Each test creates a fresh in-memory McpServer for isolation.

use std::sync::Arc;

use memorus_core::memory::AsyncMemory;
use memorus_server::mcp::McpServer;
use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Create a fresh MCP Server backed by an in-memory AsyncMemory instance,
/// with the initialize handshake already completed so tool calls are accepted.
async fn make_server() -> McpServer {
    let memory = AsyncMemory::default_async().await.expect("default memory");
    let mut server = McpServer::from_memory(Arc::new(memory));
    server
        .handle_message(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
        .await;
    server
}

/// Send a JSON-RPC request and return the parsed response.
async fn rpc_call(server: &mut McpServer, msg: Value) -> Option<Value> {
    let raw = serde_json::to_string(&msg).unwrap();
    server.handle_message(&raw).await
}

/// Helper to call a tool and return the response.
async fn call_tool(server: &mut McpServer, id: u64, name: &str, args: Value) -> Value {
    let msg = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": args
        }
    });
    rpc_call(server, msg).await.unwrap()
}

// ---------------------------------------------------------------------------
// Lifecycle tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_initialize_handshake() {
    let mut server = make_server().await;

    let resp = rpc_call(&mut server, json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "capabilities": {} }
    }))
    .await
    .unwrap();

    assert_eq!(resp["jsonrpc"], "2.0");
    assert_eq!(resp["id"], 1);
    let result = &resp["result"];
    assert_eq!(result["protocolVersion"], "2024-11-05");
    assert!(result["capabilities"].is_object());
    assert_eq!(result["serverInfo"]["name"], "memorus");
}

#[tokio::test]
async fn test_initialized_notification_no_response() {
    let mut server = make_server().await;

    // Notifications have no "id", should produce no response
    let resp = rpc_call(&mut server, json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    }))
    .await;

    assert!(resp.is_none());
}

#[tokio::test]
async fn test_list_tools_returns_9() {
    let mut server = make_server().await;

    let resp = rpc_call(&mut server, json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list"
    }))
    .await
    .unwrap();

    let tools = resp["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 9);

    // Verify each tool has required fields
    for tool in tools {
        assert!(tool["name"].is_string());
        assert!(tool["description"].is_string());
        assert!(tool["inputSchema"].is_object());
    }
}

// ---------------------------------------------------------------------------
// Tool call tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_add_memory_tool() {
    let mut server = make_server().await;

    let resp = call_tool(
        &mut server,
        1,
        "add_memory",
        json!({ "content": "Rust has zero-cost abstractions" }),
    )
    .await;

    assert!(resp["result"]["content"].is_array());
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(text).unwrap();
    assert!(parsed.get("id").is_some() || parsed.get("status").is_some());
}

#[tokio::test]
async fn test_search_memory_tool() {
    let mut server = make_server().await;

    // Add a memory first
    call_tool(
        &mut server,
        1,
        "add_memory",
        json!({ "content": "Tokio provides async I/O" }),
    )
    .await;

    // Search for it
    let resp = call_tool(
        &mut server,
        2,
        "search_memory",
        json!({ "query": "async I/O" }),
    )
    .await;

    assert!(resp["result"]["content"].is_array());
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(text).unwrap();
    assert!(parsed["results"].is_array());
}

#[tokio::test]
async fn test_list_memories_tool() {
    let mut server = make_server().await;

    call_tool(
        &mut server,
        1,
        "add_memory",
        json!({ "content": "Test list memory" }),
    )
    .await;

    let resp = call_tool(&mut server, 2, "list_memories", json!({})).await;

    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(text).unwrap();
    assert!(parsed["total"].as_u64().unwrap() >= 1);
}

#[tokio::test]
async fn test_forget_memory_tool() {
    let mut server = make_server().await;

    // Add
    let add_resp = call_tool(
        &mut server,
        1,
        "add_memory",
        json!({ "content": "Temporary memory to delete" }),
    )
    .await;

    let text = add_resp["result"]["content"][0]["text"].as_str().unwrap();
    let add_parsed: Value = serde_json::from_str(text).unwrap();
    let id = add_parsed["id"].as_str().unwrap();

    // Forget
    let resp = call_tool(
        &mut server,
        2,
        "forget_memory",
        json!({ "memory_id": id }),
    )
    .await;

    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(text).unwrap();
    assert_eq!(parsed["status"], "deleted");
}

#[tokio::test]
async fn test_memory_status_tool() {
    let mut server = make_server().await;

    let resp = call_tool(&mut server, 1, "memory_status", json!({})).await;

    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(text).unwrap();
    assert!(parsed.get("total_memories").is_some());
}

#[tokio::test]
async fn test_export_memories_tool() {
    let mut server = make_server().await;

    let resp = call_tool(
        &mut server,
        1,
        "export_memories",
        json!({ "format": "json" }),
    )
    .await;

    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(text).unwrap();
    assert!(parsed.get("total").is_some());
    assert!(parsed.get("data").is_some());
}

// ---------------------------------------------------------------------------
// Error handling tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_invalid_tool_name() {
    let mut server = make_server().await;

    let resp = call_tool(
        &mut server,
        1,
        "nonexistent_tool",
        json!({ "query": "test" }),
    )
    .await;

    // Invalid tool name returns isError content, not a JSON-RPC error
    let result = &resp["result"];
    assert_eq!(result["isError"], true);
}

#[tokio::test]
async fn test_missing_required_params() {
    let mut server = make_server().await;

    // search_memory requires "query" field
    let resp = call_tool(&mut server, 1, "search_memory", json!({})).await;

    let result = &resp["result"];
    assert_eq!(result["isError"], true);
}

#[tokio::test]
async fn test_parse_error_invalid_json() {
    let mut server = make_server().await;

    let resp = server.handle_message("this is not json {{{").await;
    assert!(resp.is_some());
    let resp = resp.unwrap();
    assert_eq!(resp["error"]["code"], -32700);
}

#[tokio::test]
async fn test_method_not_found() {
    let mut server = make_server().await;

    let resp = rpc_call(&mut server, json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "nonexistent/method"
    }))
    .await
    .unwrap();

    assert_eq!(resp["error"]["code"], -32601);
}

#[tokio::test]
async fn test_full_mcp_lifecycle() {
    let mut server = make_server().await;

    // 1. initialize
    let resp = rpc_call(&mut server, json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {}
    }))
    .await
    .unwrap();
    assert!(resp["result"].is_object());

    // 2. initialized notification
    let resp = rpc_call(&mut server, json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    }))
    .await;
    assert!(resp.is_none());

    // 3. tools/list
    let resp = rpc_call(&mut server, json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list"
    }))
    .await
    .unwrap();
    assert_eq!(resp["result"]["tools"].as_array().unwrap().len(), 9);

    // 4. add_memory
    let resp = call_tool(
        &mut server,
        3,
        "add_memory",
        json!({ "content": "MCP lifecycle integration test" }),
    )
    .await;
    assert!(resp["result"]["content"].is_array());

    // 5. search_memory
    let resp = call_tool(
        &mut server,
        4,
        "search_memory",
        json!({ "query": "lifecycle" }),
    )
    .await;
    assert!(resp["result"]["content"].is_array());

    // 6. memory_status
    let resp = call_tool(&mut server, 5, "memory_status", json!({})).await;
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(text).unwrap();
    assert!(parsed["total_memories"].as_u64().unwrap() >= 1);

    // 7. shutdown
    let resp = rpc_call(&mut server, json!({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "shutdown"
    }))
    .await
    .unwrap();
    assert!(resp["result"].is_object());
}

#[tokio::test]
async fn test_ping() {
    let mut server = make_server().await;

    let resp = rpc_call(&mut server, json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "ping"
    }))
    .await
    .unwrap();

    assert!(resp["result"].is_object());
}
