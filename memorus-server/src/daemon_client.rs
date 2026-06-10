//! Daemon client with graceful degradation to direct mode.
//!
//! When the daemon is unavailable, the client falls back to "direct mode"
//! (a placeholder for in-process model loading).

use std::sync::atomic::{AtomicU64, Ordering};

use tracing::{debug, info, warn};

use crate::daemon::error::{DaemonError, Result};
use crate::daemon::ipc::{self, IpcStream, read_line, write_line};
use crate::daemon::protocol::{RpcRequest, RpcResponse};

/// The operating mode of the daemon client.
#[derive(Debug)]
enum ClientMode {
    /// Connected to the daemon via IPC.
    Daemon,
    /// Direct mode: daemon unavailable, operations are stubs.
    Direct,
}

/// Client for communicating with the daemon process.
///
/// Falls back to direct mode when the daemon is unavailable.
pub struct DaemonClient {
    mode: ClientMode,
    socket_path: String,
    next_id: AtomicU64,
}

impl DaemonClient {
    /// Try to connect to the daemon. Falls back to direct mode if unavailable.
    pub async fn connect(socket_path: Option<&str>) -> Self {
        let path = socket_path
            .map(|s| s.to_string())
            .unwrap_or_else(ipc::default_ipc_path);

        match IpcStream::connect(&path).await {
            Ok(_stream) => {
                // We don't hold the stream; each call opens a fresh connection.
                // This is simpler and avoids lifetime issues. For high-perf scenarios
                // a persistent connection pool would be better.
                info!("Daemon available at {path}, using daemon mode");
                Self {
                    mode: ClientMode::Daemon,
                    socket_path: path,
                    next_id: AtomicU64::new(1),
                }
            }
            Err(e) => {
                warn!("Daemon not available ({e}), using direct mode");
                Self {
                    mode: ClientMode::Direct,
                    socket_path: path,
                    next_id: AtomicU64::new(1),
                }
            }
        }
    }

    /// Create a client in direct mode (no daemon connection attempt).
    pub fn direct() -> Self {
        info!("Using direct mode (no daemon)");
        Self {
            mode: ClientMode::Direct,
            socket_path: ipc::default_ipc_path(),
            next_id: AtomicU64::new(1),
        }
    }

    /// Check if running in daemon mode.
    pub fn is_daemon_mode(&self) -> bool {
        matches!(self.mode, ClientMode::Daemon)
    }

    /// Send a ping to the daemon.
    pub async fn ping(&self) -> Result<String> {
        match self.mode {
            ClientMode::Daemon => {
                let resp = self
                    .call("ping", serde_json::Value::Null)
                    .await?;
                resp.result
                    .and_then(|v| v.as_str().map(|s| s.to_string()))
                    .ok_or_else(|| DaemonError::Rpc {
                        code: -1,
                        message: "Invalid ping response".to_string(),
                    })
            }
            ClientMode::Direct => Ok("pong (direct)".to_string()),
        }
    }

    /// Recall memories (stub in both modes for now).
    pub async fn recall(
        &self,
        query: &str,
        top_k: usize,
    ) -> Result<serde_json::Value> {
        match self.mode {
            ClientMode::Daemon => {
                let resp = self
                    .call(
                        "recall",
                        serde_json::json!({"query": query, "top_k": top_k}),
                    )
                    .await?;
                resp.result
                    .ok_or_else(|| DaemonError::Rpc {
                        code: -1,
                        message: "No result in recall response".to_string(),
                    })
            }
            ClientMode::Direct => {
                // Direct mode has no in-process recall engine wired, so it
                // cannot run a real search. Returning an empty result set would
                // be a silent no-op that hides the missing capability; surface
                // an explicit error instead.
                debug!("recall (direct mode): query={query}, top_k={top_k} — unavailable");
                Err(DaemonError::NotAvailable(
                    "recall is unavailable in direct mode (daemon not running)".to_string(),
                ))
            }
        }
    }

    /// Register a session with the daemon.
    pub async fn session_register(&self, session_id: &str) -> Result<()> {
        match self.mode {
            ClientMode::Daemon => {
                let resp = self
                    .call(
                        "session_register",
                        serde_json::json!({"session_id": session_id}),
                    )
                    .await?;
                if resp.is_ok() {
                    Ok(())
                } else {
                    Err(DaemonError::Rpc {
                        code: resp.error.as_ref().map(|e| e.code).unwrap_or(-1),
                        message: resp
                            .error
                            .map(|e| e.message)
                            .unwrap_or_else(|| "Unknown error".to_string()),
                    })
                }
            }
            ClientMode::Direct => {
                debug!("session_register (direct mode): {session_id}");
                Ok(())
            }
        }
    }

    /// Unregister a session from the daemon.
    pub async fn session_unregister(&self, session_id: &str) -> Result<()> {
        match self.mode {
            ClientMode::Daemon => {
                let resp = self
                    .call(
                        "session_unregister",
                        serde_json::json!({"session_id": session_id}),
                    )
                    .await?;
                if resp.is_ok() {
                    Ok(())
                } else {
                    Err(DaemonError::Rpc {
                        code: resp.error.as_ref().map(|e| e.code).unwrap_or(-1),
                        message: resp
                            .error
                            .map(|e| e.message)
                            .unwrap_or_else(|| "Unknown error".to_string()),
                    })
                }
            }
            ClientMode::Direct => {
                debug!("session_unregister (direct mode): {session_id}");
                Ok(())
            }
        }
    }

    /// Request daemon shutdown.
    pub async fn shutdown(&self) -> Result<()> {
        match self.mode {
            ClientMode::Daemon => {
                let resp = self
                    .call("shutdown", serde_json::Value::Null)
                    .await?;
                if resp.is_ok() {
                    Ok(())
                } else {
                    Err(DaemonError::Rpc {
                        code: resp.error.as_ref().map(|e| e.code).unwrap_or(-1),
                        message: resp
                            .error
                            .map(|e| e.message)
                            .unwrap_or_else(|| "Unknown error".to_string()),
                    })
                }
            }
            ClientMode::Direct => {
                debug!("shutdown (direct mode): no-op");
                Ok(())
            }
        }
    }

    /// Low-level RPC call: open a connection, send request, read response.
    async fn call(
        &self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<RpcResponse> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let req = RpcRequest::new(id, method, params);
        let req_json = serde_json::to_string(&req)?;

        // Open a fresh connection for each call
        let stream = IpcStream::connect(&self.socket_path).await?;
        let (mut reader, mut writer) = stream.into_split();

        write_line(&mut writer, &req_json).await?;
        let resp_line = read_line(&mut reader).await?;
        let resp: RpcResponse = serde_json::from_str(resp_line.trim())?;

        Ok(resp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_direct_client() {
        let client = DaemonClient::direct();
        assert!(!client.is_daemon_mode());
    }

    #[tokio::test]
    async fn test_direct_mode_ping() {
        let client = DaemonClient::direct();
        let result = client.ping().await.unwrap();
        assert_eq!(result, "pong (direct)");
    }

    #[tokio::test]
    async fn test_direct_mode_recall_is_explicit_error() {
        // Direct mode cannot run a real recall; it must fail explicitly rather
        // than silently returning an empty result set.
        let client = DaemonClient::direct();
        let err = client.recall("test query", 5).await.unwrap_err();
        assert!(matches!(err, DaemonError::NotAvailable(_)));
    }

    #[tokio::test]
    async fn test_direct_mode_session_lifecycle() {
        let client = DaemonClient::direct();
        client.session_register("test-session").await.unwrap();
        client.session_unregister("test-session").await.unwrap();
    }

    #[tokio::test]
    async fn test_direct_mode_shutdown() {
        let client = DaemonClient::direct();
        client.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn test_connect_fallback_to_direct() {
        // Connect to a non-existent socket — should fall back to direct mode
        let client = DaemonClient::connect(Some("/tmp/nonexistent-memorus-test.sock")).await;
        assert!(!client.is_daemon_mode());
    }

    #[test]
    fn test_direct_client_is_not_daemon_mode() {
        let client = DaemonClient::direct();
        assert!(!client.is_daemon_mode());
    }

    #[tokio::test]
    async fn test_direct_mode_recall_empty_query_is_error() {
        let client = DaemonClient::direct();
        let err = client.recall("", 0).await.unwrap_err();
        assert!(matches!(err, DaemonError::NotAvailable(_)));
    }

    #[tokio::test]
    async fn test_direct_mode_session_register_unregister_idempotent() {
        let client = DaemonClient::direct();
        // Registering and unregistering the same session multiple times should succeed
        client.session_register("sess-1").await.unwrap();
        client.session_register("sess-1").await.unwrap();
        client.session_unregister("sess-1").await.unwrap();
        client.session_unregister("sess-1").await.unwrap();
    }

    #[tokio::test]
    async fn test_direct_mode_shutdown_idempotent() {
        let client = DaemonClient::direct();
        client.shutdown().await.unwrap();
        client.shutdown().await.unwrap();
    }
}
