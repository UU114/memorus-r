//! Cross-platform shutdown signal handling for session-end hooks.

use std::sync::Arc;

use crate::hooks::session_end::SessionEndHook;

/// Register a shutdown hook that runs `session_end` when the process receives
/// a termination signal.
///
/// - On all platforms: handles Ctrl+C (`SIGINT`).
/// - On Unix: additionally handles `SIGTERM`.
///
/// This function awaits the signal and then invokes `session_end`. It is
/// designed to be spawned as a background task via `tokio::spawn`.
pub async fn register_shutdown_hook(session_end: Arc<dyn SessionEndHook>) {
    let result = wait_for_signal().await;

    match result {
        Ok(signal_name) => {
            tracing::info!("Received {} signal, running session_end hook...", signal_name);
        }
        Err(e) => {
            tracing::error!("Failed to listen for shutdown signal: {}", e);
            return;
        }
    }

    match session_end.session_end().await {
        Ok(report) => {
            tracing::info!(
                "Session ended: {} distilled, {} swept in {}ms",
                report.bullets_distilled,
                report.bullets_swept,
                report.duration_ms,
            );
        }
        Err(e) => {
            tracing::error!("Session end hook failed: {}", e);
        }
    }
}

/// Wait for a shutdown signal. Returns the signal name on success.
#[cfg(unix)]
async fn wait_for_signal() -> std::result::Result<&'static str, std::io::Error> {
    use tokio::signal::unix::{signal, SignalKind};

    let mut sigterm = signal(SignalKind::terminate())?;

    tokio::select! {
        result = tokio::signal::ctrl_c() => {
            result?;
            Ok("SIGINT")
        }
        _ = sigterm.recv() => {
            Ok("SIGTERM")
        }
    }
}

/// Wait for a shutdown signal. Returns the signal name on success.
/// Windows only supports Ctrl+C (SIGINT).
#[cfg(not(unix))]
async fn wait_for_signal() -> std::result::Result<&'static str, std::io::Error> {
    tokio::signal::ctrl_c().await?;
    Ok("SIGINT")
}

#[cfg(test)]
mod tests {
    // Signal handling is inherently side-effectful and difficult to unit test.
    // These tests verify that the module compiles and the public API is correct.

    use super::*;
    use crate::hooks::SessionEndReport;

    struct MockSessionEnd;

    #[async_trait::async_trait]
    impl SessionEndHook for MockSessionEnd {
        async fn session_end(&self) -> crate::error::Result<SessionEndReport> {
            Ok(SessionEndReport {
                bullets_distilled: 0,
                bullets_swept: 0,
                duration_ms: 0,
            })
        }
    }

    #[test]
    fn test_register_shutdown_hook_compiles() {
        // Verify the function signature compiles with a concrete type
        let _hook: Arc<dyn SessionEndHook> = Arc::new(MockSessionEnd);
        // We don't actually call register_shutdown_hook as it blocks on signal
    }

    #[test]
    fn test_session_end_hook_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<Arc<dyn SessionEndHook>>();
        assert_sync::<Arc<dyn SessionEndHook>>();
    }
}
