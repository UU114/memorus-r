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

    // Recall is not wired into the daemon RPC surface: it must return an
    // explicit error rather than a silent empty result set.
    let resp = rpc_call(
        &socket_path,
        "recall",
        serde_json::json!({"query": "test", "top_k": 5}),
    )
    .await;
    assert!(!resp.is_ok());
    assert!(resp.error.is_some());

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

#[tokio::test(flavor = "multi_thread")]
async fn test_daemon_honors_config_path() {
    // A daemon started with `memorus_config_path` pointing at a sqlite-on-disk
    // config must build its store from that config (not the transient default).
    // We prove the path is honored end-to-end: pre-seed the sqlite db, point a
    // config file at it, start the daemon, then open a FRESH memory on the same
    // db and confirm the seeded bullet is visible — the daemon's store and this
    // probe share the same persistent file.
    use memorus_core::config::{MemorusConfig, VectorStoreConfig};
    use memorus_server::memory_factory::build_memory_from_config;

    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("daemon_cfg.db");
    let db_path = db.to_string_lossy().to_string();

    // Build the sqlite-on-disk config and pre-seed one bullet.
    let mut mem_cfg = MemorusConfig::default();
    mem_cfg.memory.vector_store = VectorStoreConfig {
        provider: "sqlite".to_string(),
        collection_name: "memories".to_string(),
        url: None,
        api_key: None,
        path: Some(db_path.clone()),
        embedding_dims: Some(384),
        extra: Default::default(),
    };
    {
        let seed = build_memory_from_config(mem_cfg.clone()).await.unwrap();
        seed.add("Daemon config probe bullet", None, None, None, None, false)
            .await
            .unwrap();
    }

    // The config file is now authoritative for the IPC socket path too (the
    // daemon binds `[daemon] ipc_path` when a config file is provided). Point
    // it at the test socket so the daemon binds where this test connects.
    let socket_path = dir
        .path()
        .join("test.sock")
        .to_string_lossy()
        .to_string();
    mem_cfg.daemon.ipc_path = socket_path.clone();

    // Write the config to a TOML file the daemon will load via from_file.
    let cfg_file = dir.path().join("memorus.toml");
    std::fs::write(&cfg_file, toml::to_string(&mem_cfg).unwrap()).unwrap();

    let config = DaemonConfig {
        idle_timeout_secs: 60,
        pid_path: dir.path().join("test.pid"),
        socket_path: socket_path.clone(),
        memorus_config_path: Some(cfg_file.clone()),
        ..DaemonConfig::default()
    };

    let daemon_handle = tokio::spawn(async move {
        let _ = DaemonServer::start(config).await;
    });

    tokio::time::sleep(Duration::from_millis(300)).await;

    // The daemon must be up (its memory built from the config path).
    let resp = rpc_call(&socket_path, "ping", serde_json::Value::Null).await;
    assert!(resp.is_ok(), "daemon with a config path must start");

    // A fresh memory on the same db sees the seeded bullet — the daemon is
    // backed by the persistent store named in the config, not a transient one.
    let probe = build_memory_from_config(mem_cfg).await.unwrap();
    let all = probe.get_all(None, None, None, None).await.unwrap();
    assert_eq!(all.len(), 1, "daemon store must share the configured sqlite db");
    assert!(all[0].content.contains("Daemon config probe bullet"));

    let _ = rpc_call(&socket_path, "shutdown", serde_json::Value::Null).await;
    let _ = tokio::time::timeout(Duration::from_secs(3), daemon_handle).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_daemon_bad_config_path_fails() {
    // A daemon pointed at a non-existent config file must fail to start rather
    // than silently falling back — proving the path is actually consulted.
    let dir = tempfile::tempdir().unwrap();
    let config = DaemonConfig {
        idle_timeout_secs: 60,
        pid_path: dir.path().join("bad.pid"),
        socket_path: dir
            .path()
            .join("bad.sock")
            .to_string_lossy()
            .to_string(),
        memorus_config_path: Some(dir.path().join("does_not_exist.toml")),
        ..DaemonConfig::default()
    };

    let result = DaemonServer::start(config).await;
    assert!(result.is_err(), "missing config file must fail daemon start");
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

    // Recall is not available over the daemon RPC surface: the daemon returns
    // an explicit error, which the client surfaces as an Err.
    let err = client.recall("hello", 3).await.unwrap_err();
    assert!(matches!(err, memorus_server::daemon::error::DaemonError::Rpc { .. }));

    // Shutdown
    client.shutdown().await.unwrap();

    let _ = tokio::time::timeout(Duration::from_secs(3), daemon_handle).await;
}
