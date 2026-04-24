//! `memorus-r inbox` subcommand — inspect and drive the deferred-distillation
//! inbox (STORY-R095).

use anyhow::Context;
use clap::Subcommand;

use memorus_ace::reflector::inbox::Inbox;
use memorus_core::config::MemorusConfig;

use crate::output;

/// Subcommands for the inbox group.
#[derive(Subcommand, Debug)]
pub enum InboxCommand {
    /// Show counts of pending / in_progress / recently consumed entries.
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Force-flush the inbox via a BatchAnalyzer pass (requires no active daemon).
    ///
    /// The CLI path currently emits a warning because it has no storage
    /// adapter to persist produced bullets; the daemon performs real flushes.
    Flush {
        #[arg(long)]
        json: bool,
    },
}

pub async fn run(cmd: &InboxCommand) -> anyhow::Result<()> {
    match cmd {
        InboxCommand::Status { json } => status(*json).await,
        InboxCommand::Flush { json } => flush(*json).await,
    }
}

fn load_inbox() -> anyhow::Result<(Inbox, String)> {
    let cfg = MemorusConfig::default();
    let path = cfg.ace.reflector.batch.inbox_path.clone();
    let retention = cfg.ace.reflector.batch.consumed_retention_seconds;
    let inbox = Inbox::new(path.clone(), retention).context("open inbox")?;
    Ok((inbox, path))
}

async fn status(as_json: bool) -> anyhow::Result<()> {
    println!("{}", output::format_header("Inbox status"));
    output::print_separator();

    let (inbox, path) = load_inbox()?;
    let counts = inbox.counts().context("read inbox counts")?;
    if as_json {
        let payload = serde_json::json!({
            "path": path,
            "pending": counts.pending,
            "in_progress": counts.in_progress,
            "consumed_last_hour": counts.consumed_last_hour,
            "skipped": counts.skipped,
            "total": counts.total,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!("Inbox: {path}");
    println!("  pending:            {}", counts.pending);
    println!("  in_progress:        {}", counts.in_progress);
    println!("  consumed last hour: {}", counts.consumed_last_hour);
    println!("  skipped:            {}", counts.skipped);
    println!("  total entries:      {}", counts.total);
    Ok(())
}

async fn flush(as_json: bool) -> anyhow::Result<()> {
    println!("{}", output::format_header("Inbox flush"));
    output::print_separator();

    // Roll back any in_progress entries; this is cheap and always safe.
    let (inbox, path) = load_inbox()?;
    let recovered = inbox.recover_crashed().context("recover crashed")?;

    if as_json {
        let payload = serde_json::json!({
            "path": path,
            "recovered_in_progress": recovered,
            "message": "Flush via CLI is a no-op without an active daemon; start the daemon to run BatchAnalyzer.",
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    if recovered > 0 {
        println!("Recovered {recovered} in_progress entries back to pending.");
    }
    output::print_warning(
        "inbox flush requires an active daemon. \
         Start the daemon or use the in-process API to execute a BatchAnalyzer pass.",
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn status_runs_without_error() {
        let _ = status(true).await;
    }

    #[tokio::test]
    async fn flush_runs_without_error() {
        let _ = flush(true).await;
    }
}
