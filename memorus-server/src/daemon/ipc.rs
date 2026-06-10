//! Platform-abstracted IPC transport for daemon communication.
//!
//! - Unix: uses Unix domain sockets (`~/.memorus-r/daemon.sock`)
//! - Windows: uses TCP on localhost with a port file (`~/.memorus-r/daemon.port`)

use std::path::PathBuf;

use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tracing::{debug, info};

use crate::daemon::error::{DaemonError, Result};

// ─── Unix implementation ────────────────────────────────────────────────────

#[cfg(unix)]
mod platform {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use tokio::net::{UnixListener, UnixStream};

    /// IPC listener wrapping a Unix domain socket.
    pub struct IpcListener {
        inner: UnixListener,
        socket_path: PathBuf,
    }

    /// IPC stream wrapping a Unix domain socket connection.
    pub struct IpcStream {
        inner: UnixStream,
    }

    impl IpcListener {
        /// Bind to a Unix socket path. Removes stale socket files.
        pub async fn bind(path: &str) -> Result<Self> {
            let socket_path = PathBuf::from(path);

            // Remove stale socket file if it exists
            if socket_path.exists() {
                debug!("Removing stale socket file: {}", socket_path.display());
                std::fs::remove_file(&socket_path)?;
            }

            // Ensure parent directory exists
            if let Some(parent) = socket_path.parent() {
                std::fs::create_dir_all(parent)?;
            }

            let listener = UnixListener::bind(&socket_path)?;

            // Set socket permissions to 0600 (owner only)
            std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600))?;

            info!("IPC listener bound to Unix socket: {}", socket_path.display());
            Ok(Self {
                inner: listener,
                socket_path,
            })
        }

        /// Accept a new incoming IPC connection.
        pub async fn accept(&self) -> Result<IpcStream> {
            let (stream, _addr) = self.inner.accept().await?;
            debug!("Accepted Unix socket connection");
            Ok(IpcStream { inner: stream })
        }

        /// Return the socket path.
        pub fn address(&self) -> String {
            self.socket_path.display().to_string()
        }
    }

    impl Drop for IpcListener {
        fn drop(&mut self) {
            // Clean up socket file on drop
            let _ = std::fs::remove_file(&self.socket_path);
        }
    }

    impl IpcStream {
        /// Connect to a daemon via Unix socket.
        pub async fn connect(path: &str) -> Result<Self> {
            let stream = UnixStream::connect(path).await?;
            Ok(Self { inner: stream })
        }

        /// Split into reader/writer for line-based JSON-RPC.
        pub fn into_split(
            self,
        ) -> (
            BufReader<tokio::net::unix::OwnedReadHalf>,
            tokio::net::unix::OwnedWriteHalf,
        ) {
            let (read, write) = self.inner.into_split();
            (BufReader::new(read), write)
        }
    }
}

// ─── Windows implementation (TCP on localhost) ──────────────────────────────

#[cfg(windows)]
mod platform {
    use super::*;
    use tokio::net::{TcpListener, TcpStream};

    /// IPC listener wrapping a TCP listener on localhost (Windows fallback).
    pub struct IpcListener {
        inner: TcpListener,
        port: u16,
        port_file: PathBuf,
    }

    /// IPC stream wrapping a TCP connection.
    pub struct IpcStream {
        inner: TcpStream,
    }

    impl IpcListener {
        /// Bind to a TCP port on localhost. Writes port to a port file next to
        /// the (conceptual) socket path.
        ///
        /// The `path` argument is used as the base path for the port file:
        /// e.g. `~/.memorus-r/daemon.sock` becomes `~/.memorus-r/daemon.port`.
        pub async fn bind(path: &str) -> Result<Self> {
            let base = PathBuf::from(path);

            // Ensure parent directory exists
            if let Some(parent) = base.parent() {
                std::fs::create_dir_all(parent)?;
            }

            // Bind to port 0 → OS assigns a free port
            let listener = TcpListener::bind("127.0.0.1:0").await?;
            let port = listener.local_addr()?.port();

            // Write port file so clients know where to connect
            let port_file = base.with_extension("port");
            std::fs::write(&port_file, port.to_string())?;

            info!("IPC listener bound to TCP 127.0.0.1:{port} (port file: {})", port_file.display());
            Ok(Self {
                inner: listener,
                port,
                port_file,
            })
        }

        /// Accept a new incoming IPC connection.
        pub async fn accept(&self) -> Result<IpcStream> {
            let (stream, addr) = self.inner.accept().await?;
            // Only accept connections from localhost
            if !addr.ip().is_loopback() {
                return Err(DaemonError::Ipc(format!(
                    "Rejected non-loopback connection from {addr}"
                )));
            }
            debug!("Accepted TCP connection from {addr}");
            Ok(IpcStream { inner: stream })
        }

        /// Return the address string.
        pub fn address(&self) -> String {
            format!("127.0.0.1:{}", self.port)
        }
    }

    impl Drop for IpcListener {
        fn drop(&mut self) {
            // Clean up port file on drop
            let _ = std::fs::remove_file(&self.port_file);
        }
    }

    impl IpcStream {
        /// Connect to a daemon via TCP (reads port from port file).
        pub async fn connect(path: &str) -> Result<Self> {
            let port_file = PathBuf::from(path).with_extension("port");
            let port_str = std::fs::read_to_string(&port_file).map_err(|e| {
                DaemonError::Ipc(format!(
                    "Cannot read port file {}: {e}",
                    port_file.display()
                ))
            })?;
            let port: u16 = port_str.trim().parse().map_err(|e| {
                DaemonError::Ipc(format!("Invalid port in {}: {e}", port_file.display()))
            })?;
            let stream = TcpStream::connect(format!("127.0.0.1:{port}")).await?;
            Ok(Self { inner: stream })
        }

        /// Split into reader/writer for line-based JSON-RPC.
        pub fn into_split(
            self,
        ) -> (
            BufReader<tokio::net::tcp::OwnedReadHalf>,
            tokio::net::tcp::OwnedWriteHalf,
        ) {
            let (read, write) = self.inner.into_split();
            (BufReader::new(read), write)
        }
    }
}

// Re-export platform types
pub use platform::{IpcListener, IpcStream};

/// Maximum number of bytes accepted for a single JSON-RPC line.
///
/// A local client could otherwise send an arbitrarily long line with no
/// trailing newline, forcing `read_line` to grow its buffer without bound
/// (a local denial-of-service). 1 MiB is far larger than any legitimate
/// request and caps heap growth per connection.
pub const MAX_LINE_BYTES: usize = 1024 * 1024;

/// Read a single JSON-RPC line (up to and including the trailing `\n`) from a
/// buffered reader, bounded by [`MAX_LINE_BYTES`].
///
/// Unlike [`tokio::io::AsyncBufReadExt::read_line`], this preserves the
/// line-based protocol (stops at the first `\n`) while refusing to let the
/// in-memory buffer grow past the cap. A client sending a multi-megabyte line
/// with no newline is rejected with an IPC error instead of growing the heap
/// without bound. The remaining buffered bytes stay in the reader so
/// subsequent requests on the same connection are unaffected.
pub async fn read_line<R: tokio::io::AsyncBufRead + Unpin>(reader: &mut R) -> Result<String> {
    // Limit the reader to MAX_LINE_BYTES + 1: `read_until` will never buffer
    // more than this many bytes, so the heap cannot grow without bound even if
    // the client never sends a newline. The +1 lets us detect overflow: if we
    // consume MAX_LINE_BYTES bytes without a terminating '\n', the request is
    // oversized and rejected.
    let mut limited = reader.take(MAX_LINE_BYTES as u64 + 1);
    let mut buf: Vec<u8> = Vec::new();
    let n = limited.read_until(b'\n', &mut buf).await?;

    if n == 0 {
        return Err(DaemonError::ConnectionClosed);
    }
    // Either we exceeded the cap, or we hit the limited-EOF without a newline:
    // both indicate an oversized / unterminated line.
    if buf.len() > MAX_LINE_BYTES {
        return Err(DaemonError::Ipc(format!(
            "request line exceeded {MAX_LINE_BYTES} bytes"
        )));
    }

    String::from_utf8(buf)
        .map_err(|_| DaemonError::Ipc("non-UTF8 data on connection".to_string()))
}

/// Write a single JSON-RPC line to a writer.
pub async fn write_line<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    data: &str,
) -> Result<()> {
    writer.write_all(data.as_bytes()).await?;
    writer.write_all(b"\n").await?;
    writer.flush().await?;
    Ok(())
}

/// Return the default IPC socket/pipe path for the current platform.
pub fn default_ipc_path() -> String {
    let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    let base = home.join(".memorus-r").join("daemon.sock");
    base.to_string_lossy().to_string()
}

/// Return the default PID file path.
pub fn default_pid_path() -> PathBuf {
    let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    home.join(".memorus-r").join("daemon.pid")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_ipc_path_not_empty() {
        let path = default_ipc_path();
        assert!(!path.is_empty());
        assert!(path.contains("memorus-r"));
        assert!(path.contains("daemon.sock"));
    }

    #[test]
    fn test_default_pid_path_not_empty() {
        let path = default_pid_path();
        assert!(path.to_string_lossy().contains("memorus-r"));
        assert!(path.to_string_lossy().contains("daemon.pid"));
    }

    #[tokio::test]
    async fn test_read_line_normal() {
        let data = b"{\"id\":1}\n".to_vec();
        let mut reader = BufReader::new(&data[..]);
        let line = read_line(&mut reader).await.unwrap();
        assert_eq!(line, "{\"id\":1}\n");
    }

    #[tokio::test]
    async fn test_read_line_multiple_on_same_reader() {
        // Two requests on one connection must both be readable line-by-line.
        let data = b"first\nsecond\n".to_vec();
        let mut reader = BufReader::new(&data[..]);
        assert_eq!(read_line(&mut reader).await.unwrap(), "first\n");
        assert_eq!(read_line(&mut reader).await.unwrap(), "second\n");
    }

    #[tokio::test]
    async fn test_read_line_eof_is_connection_closed() {
        let data: Vec<u8> = Vec::new();
        let mut reader = BufReader::new(&data[..]);
        let err = read_line(&mut reader).await.unwrap_err();
        assert!(matches!(err, DaemonError::ConnectionClosed));
    }

    #[tokio::test]
    async fn test_read_line_rejects_oversized_unterminated() {
        // A line longer than the cap with no newline must be rejected, not
        // silently grow the buffer.
        let data = vec![b'a'; MAX_LINE_BYTES + 10];
        let mut reader = BufReader::new(&data[..]);
        let err = read_line(&mut reader).await.unwrap_err();
        match err {
            DaemonError::Ipc(msg) => assert!(msg.contains("exceeded")),
            other => panic!("expected Ipc overflow error, got {other:?}"),
        }
    }
}
