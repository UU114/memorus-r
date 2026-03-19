//! Error types for the daemon subsystem.

use thiserror::Error;

/// Errors specific to daemon operations.
#[derive(Error, Debug)]
pub enum DaemonError {
    #[error("Daemon already running (PID {pid})")]
    AlreadyRunning { pid: u32 },

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("IPC error: {0}")]
    Ipc(String),

    #[error("Connection closed")]
    ConnectionClosed,

    #[error("RPC error ({code}): {message}")]
    Rpc { code: i32, message: String },

    #[error("Daemon not available: {0}")]
    NotAvailable(String),

    #[error("Shutdown requested")]
    ShutdownRequested,
}

/// Convenience result alias for daemon operations.
pub type Result<T> = std::result::Result<T, DaemonError>;
