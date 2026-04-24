//! Integration tests for the daemon server.
//!
//! Starts a real daemon on a temp socket, connects via IPC, sends requests,
//! and verifies responses.

use std::time::Duration;

use memorus_server::daemon::ipc::{IpcStream, read_line, write_line};
use memorus_server::daemon::protocol::{RpcRequest, RpcResponse};
use memorus_server::daemon::{DaemonConfig, DaemonServer};

/// Helper to create a temp-dir based config for testing.
fn test_config(dir: &tempfile::TempDir) -> DaemonConfig {
    let socket_path = dir.path().join("test.sock");
    DaemonConfig {
        idle_timeout_secs: 60,
        pid_path: dir.path().join("test.pid"),
        socket_path: socket_path.to_string_lossy().to_string(),
        ..DaemonConfig::default()
    }
}

/// Send an RPC request and get a response over a fresh IPC connection.
async fn rpc_call(socket_path: &str, method: &str, params: serde_json::Value) -> RpcResponse {
    let stream = IpcStream::connect(socket_path).await.unwrap();
    let (mut reader, mut writer) = stream.into_split();

    let req = RpcRequest::new(1, method, params);
    let req_json = serde_json::to_string(&req).unwrap();
    write_line(&mut writer, &req_json).await.unwrap();

    let resp_line = read_line(&mut reader).await.unwrap();
    serde_json::from_str(resp_line.trim()).unwrap()
}

#[tokio::test]
async fn test_daemon_ping_pong() {
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(&dir);
    let socket_path = config.socket_path.clone();

    // Start daemon in background
    let daemon_handle = tokio::spawn(async move {
        let _ = DaemonServer::start(config).await;
    });

    // Wait for daemon to bind
    tokio::time::sleep(Duration::from_millis(200)).await;

    // Ping
    let resp = rpc_call(&socket_path, "ping", serde_json::Value::Null).await;
    assert!(resp.is_ok());
    assert_eq!(resp.result.unwrap(), serde_json::json!("pong"));

    // Shutdown
    let resp = rpc_call(&socket_path, "shutdown", serde_json::Value::Null).await;
    assert!(resp.is_ok());

    // Wait for daemon to exit
    let _ = tokio::time::timeout(Duration::from_secs(3), daemon_handle).await;
}

#[tokio::test]
async fn test_daemon_session_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(&dir);
    let socket_path = config.socket_path.clone();

    let daemon_handle = tokio::spawn(async move {
        let _ = DaemonServer::start(config).await;
    });

    tokio::time::sleep(Duration::from_millis(200)).await;

    // Register session
    let resp = rpc_call(
        &socket_path,
        "session_register",
        serde_json::json!({"session_id": "integration-test-1"}),
    )
    .await;
    assert!(resp.is_ok());

    // Register another session
    let resp = rpc_call(
        &socket_path,
        "session_register",
        serde_json::json!({"session_id": "integration-test-2"}),
    )
    .await;
    assert!(resp.is_ok());

    // Unregister
    let resp = rpc_call(
        &socket_path,
        "session_unregister",
        serde_json::json!({"session_id": "integration-test-1"}),
    )
    .await;
    assert!(resp.is_ok());

    // Recall stub
    let resp = rpc_call(
        &socket_path,
        "recall",
        serde_json::json!({"query": "test", "top_k": 5}),
    )
    .await;
    assert!(resp.is_ok());
    assert_eq!(
        resp.result.unwrap(),
        serde_json::json!({"results": []})
    );

    // Shutdown
    let resp = rpc_call(&socket_path, "shutdown", serde_json::Value::Null).await;
    assert!(resp.is_ok());

    let _ = tokio::time::timeout(Duration::from_secs(3), daemon_handle).await;
}

#[tokio::test]
async fn test_daemon_unknown_method() {
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(&dir);
    let socket_path = config.socket_path.clone();

    let daemon_handle = tokio::spawn(async move {
        let _ = DaemonServer::start(config).await;
    });

    tokio::time::sleep(Duration::from_millis(200)).await;

    let resp = rpc_call(&socket_path, "nonexistent", serde_json::Value::Null).await;
    assert!(!resp.is_ok());
    assert!(resp.error.unwrap().message.contains("Unknown method"));

    // Shutdown
    let _ = rpc_call(&socket_path, "shutdown", serde_json::Value::Null).await;
    let _ = tokio::time::timeout(Duration::from_secs(3), daemon_handle).await;
}

#[tokio::test]
async fn test_daemon_pid_prevents_duplicate() {
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(&dir);
    let socket_path = config.socket_path.clone();

    let config2 = DaemonConfig {
        idle_timeout_secs: 60,
        pid_path: dir.path().join("test.pid"),
        socket_path: socket_path.clone(),
        ..DaemonConfig::default()
    };

    // Start first daemon
    let daemon_handle = tokio::spawn(async move {
        let _ = DaemonServer::start(config).await;
    });

    tokio::time::sleep(Duration::from_millis(200)).await;

    // Try to start second daemon — should fail with AlreadyRunning
    let result = DaemonServer::start(config2).await;
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(
        err.to_string().contains("already running"),
        "Expected 'already running' error, got: {err}"
    );

    // Shutdown the first daemon
    let _ = rpc_call(&socket_path, "shutdown", serde_json::Value::Null).await;
    let _ = tokio::time::timeout(Duration::from_secs(3), daemon_handle).await;
}

#[tokio::test]
async fn test_daemon_client_integration() {
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(&dir);
    let socket_path = config.socket_path.clone();

    // Start daemon
    let daemon_handle = tokio::spawn(async move {
        let _ = DaemonServer::start(config).await;
    });

    tokio::time::sleep(Duration::from_millis(200)).await;

    // Use DaemonClient
    let client = memorus_server::daemon_client::DaemonClient::connect(Some(&socket_path)).await;
    assert!(client.is_daemon_mode());

    // Ping
    let pong = client.ping().await.unwrap();
    assert_eq!(pong, "pong");

    // Session lifecycle
    client.session_register("client-test").await.unwrap();
    client.session_unregister("client-test").await.unwrap();

    // Recall
    let result = client.recall("hello", 3).await.unwrap();
    assert_eq!(result, serde_json::json!({"results": []}));

    // Shutdown
    client.shutdown().await.unwrap();

    let _ = tokio::time::timeout(Duration::from_secs(3), daemon_handle).await;
}
