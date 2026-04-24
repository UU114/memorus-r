//! `memorus-r review` subcommand — inspect the consolidate review queue
//! (STORY-R094).
//!
//! `memorus-r review list` prints every entry in `.ace/review_queue.jsonl`
//! (or the path passed via `--path`). Entries queued by the
//! [`ConsolidateExecutor`] include a `hint` field formatted as
//! `memorus review <id>`, which will eventually become the drill-down
//! command.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use memorus_core::config::ConsolidateConfig;

use crate::output;

/// Subcommands under `memorus-r review`.
#[derive(Debug, clap::Subcommand)]
pub enum ReviewCommand {
    /// List entries in `.ace/review_queue.jsonl`.
    List {
        /// Path to the review queue (overrides config).
        #[arg(long)]
        path: Option<PathBuf>,
        /// Output as JSON.
        #[arg(long)]
        json: bool,
    },
}

/// Dispatch a `memorus-r review` subcommand.
pub async fn run(cmd: &ReviewCommand) -> Result<()> {
    match cmd {
        ReviewCommand::List { path, json } => run_list(path.as_deref(), *json).await,
    }
}

async fn run_list(path: Option<&Path>, as_json: bool) -> Result<()> {
    let queue_path: PathBuf = match path {
        Some(p) => p.to_path_buf(),
        None => PathBuf::from(ConsolidateConfig::default().review_queue_path),
    };

    if !queue_path.exists() {
        if as_json {
            println!("[]");
        } else {
            println!("Review queue is empty. ({})", queue_path.display());
        }
        return Ok(());
    }

    let content = fs::read_to_string(&queue_path)
        .with_context(|| format!("reading {}", queue_path.display()))?;
    let mut rows: Vec<serde_json::Value> = Vec::new();
    for (i, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match serde_json::from_str::<serde_json::Value>(line) {
            Ok(v) => rows.push(v),
            Err(e) => {
                output::print_warning(&format!(
                    "skipping malformed row at line {}: {e}",
                    i + 1,
                ));
            }
        }
    }

    if as_json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }

    if rows.is_empty() {
        println!("Review queue is empty. ({})", queue_path.display());
        return Ok(());
    }

    println!(
        "Review queue ({} entries) — {}",
        rows.len(),
        queue_path.display()
    );
    for (i, row) in rows.iter().enumerate() {
        let a_id = row.get("a_id").and_then(|v| v.as_str()).unwrap_or("-");
        let b_id = row.get("b_id").and_then(|v| v.as_str()).unwrap_or("-");
        let ctype = row.get("conflict_type").and_then(|v| v.as_str()).unwrap_or("-");
        let conf = row.get("confidence").and_then(|v| v.as_f64()).unwrap_or(0.0);
        println!(
            "[{}] a_id={} b_id={} type={} confidence={:.2}",
            i + 1,
            a_id,
            b_id,
            ctype,
            conf,
        );
        if let Some(reason) = row.get("reason").and_then(|v| v.as_str()) {
            println!("    reason: {reason}");
        }
        if let Some(hint) = row.get("hint").and_then(|v| v.as_str()) {
            println!("    hint: {hint}");
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[tokio::test]
    async fn test_list_missing_file_is_ok() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("missing.jsonl");
        assert!(run_list(Some(&p), false).await.is_ok());
        assert!(run_list(Some(&p), true).await.is_ok());
    }

    #[tokio::test]
    async fn test_list_reads_entries() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("q.jsonl");
        let row = serde_json::json!({
            "a_id": "id-a",
            "b_id": "id-b",
            "similarity": 0.6,
            "conflict_type": "negation",
            "reason": "r",
            "confidence": 0.6,
            "hint": "memorus review id-b",
        });
        let mut fp = std::fs::File::create(&p).unwrap();
        writeln!(fp, "{}", serde_json::to_string(&row).unwrap()).unwrap();
        drop(fp);
        assert!(run_list(Some(&p), false).await.is_ok());
        assert!(run_list(Some(&p), true).await.is_ok());
    }
}
