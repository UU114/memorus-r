//! `memorus-r consolidate` subcommand — force-run a corpus consolidation
//! pass (STORY-R094).
//!
//! When the daemon is running this is expected to be routed to the daemon
//! via the `consolidate_now` RPC. In the CLI-only direct path we honor the
//! `--now` flag but emit a diagnostic message because there is no in-proc
//! store to consolidate against in the current CLI binary.

use crate::output;

/// Execute `memorus-r consolidate [--now]`.
pub async fn run(now: bool) -> anyhow::Result<()> {
    println!("{}", output::format_header("Consolidate"));
    output::print_separator();

    if !now {
        println!(
            "Usage: memorus-r consolidate --now\n\
             (The daemon runs consolidate automatically during idle.)"
        );
        return Ok(());
    }

    // In this workspace the CLI does not directly hold a storage adapter.
    // Routing to the daemon via RPC is handled in the server-facing CLI; here
    // we print a warning so the command behaves deterministically when run
    // standalone (e.g. during tests or in a dev environment).
    output::print_warning(
        "consolidate --now requires an active storage adapter. \
         Start the daemon or run from the daemon-aware CLI to execute a pass.",
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_without_now_flag_prints_usage() {
        // Should return Ok without error
        assert!(run(false).await.is_ok());
    }

    #[tokio::test]
    async fn test_with_now_flag_returns_ok() {
        // Without a storage backend, it should still return Ok
        assert!(run(true).await.is_ok());
    }
}
