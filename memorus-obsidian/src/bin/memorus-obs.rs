//! `memorus-obs` CLI — Obsidian vault adapter (Rust).
//!
//! Subcommands mirror the Python adapter: export / watch / status. Personal
//! memories are not exposed here yet — the Rust personal Memory API is being
//! consolidated; team flows cover the governance-sensitive path.

use std::path::PathBuf;
use std::time::Duration;

use clap::{Parser, Subcommand};
use memorus_obsidian::{InboxWatcher, VaultExporter};
use memorus_team::cache_storage::TeamCacheStorage;
use memorus_team::config::TeamConfig;
use memorus_team::redactor::{Redactor, RedactorConfig};
use memorus_team::sync_client::AceSyncClient;
use tokio::fs;

#[derive(Parser, Debug)]
#[command(name = "memorus-obs", version, about = "memorus ↔ Obsidian vault adapter")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Render cached team bullets into <vault>/memorus/team/
    Export(ExportArgs),
    /// Poll <vault>/memorus/inbox/ and submit drafts via AceSyncClient
    Watch(WatchArgs),
    /// Print every <file>.status.md sidecar under <vault>/memorus/inbox/
    Status(StatusArgs),
}

#[derive(Parser, Debug)]
struct ExportArgs {
    #[arg(long)]
    vault: PathBuf,
    #[arg(long, default_value = "")]
    team_id: String,
    #[arg(long, default_value_t = 2000)]
    cache_limit: usize,
}

#[derive(Parser, Debug)]
struct WatchArgs {
    #[arg(long)]
    vault: PathBuf,
    #[arg(long)]
    server_url: String,
    #[arg(long)]
    team_id: String,
    #[arg(long, default_value = "")]
    token: String,
    #[arg(long, default_value = "")]
    author_id: String,
    #[arg(long, default_value_t = 2.0)]
    interval: f32,
    #[arg(long)]
    once: bool,
}

#[derive(Parser, Debug)]
struct StatusArgs {
    #[arg(long)]
    vault: PathBuf,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber_init();
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Export(a) => run_export(a).await,
        Cmd::Watch(a) => run_watch(a).await,
        Cmd::Status(a) => run_status(a).await,
    }
}

async fn run_export(args: ExportArgs) -> Result<(), Box<dyn std::error::Error>> {
    let cfg = TeamConfig {
        team_id: args.team_id,
        cache_limit: args.cache_limit,
        ..TeamConfig::default()
    };
    let cache = TeamCacheStorage::new(cfg);
    let exporter = VaultExporter::new(&args.vault).with_team_cache(&cache);
    let summary = exporter.export().await?;
    println!("team={}", summary.team_written);
    Ok(())
}

async fn run_watch(args: WatchArgs) -> Result<(), Box<dyn std::error::Error>> {
    let token = if args.token.is_empty() {
        None
    } else {
        Some(args.token)
    };
    let sync = AceSyncClient::new(args.server_url, token);
    let redactor = Redactor::new(RedactorConfig::default());
    let mut watcher = InboxWatcher::new(&args.vault)
        .with_sync_client(&sync, args.team_id)
        .with_redactor(&redactor)
        .with_author(args.author_id);
    if args.once {
        for r in watcher.run_once().await {
            println!(
                "{}: {} {}",
                r.file
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("?"),
                match r.state {
                    memorus_obsidian::SubmitState::Submitted => "submitted",
                    memorus_obsidian::SubmitState::RejectedPii => "rejected_pii",
                    memorus_obsidian::SubmitState::Error => "error",
                    memorus_obsidian::SubmitState::Skipped => "skipped",
                },
                r.detail
            );
        }
        return Ok(());
    }
    let interval = Duration::from_millis((args.interval * 1000.0) as u64);
    watcher.run_forever(interval).await;
    Ok(())
}

async fn run_status(args: StatusArgs) -> Result<(), Box<dyn std::error::Error>> {
    let inbox = args.vault.join("memorus").join("inbox");
    if !inbox.exists() {
        println!("no inbox");
        return Ok(());
    }
    let mut rd = fs::read_dir(&inbox).await?;
    let mut entries = Vec::new();
    while let Some(entry) = rd.next_entry().await? {
        let p = entry.path();
        if p.file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.ends_with(".status.md"))
            .unwrap_or(false)
        {
            entries.push(p);
        }
    }
    entries.sort();
    for p in entries {
        println!("--- {} ---", p.file_name().and_then(|s| s.to_str()).unwrap_or(""));
        if let Ok(text) = fs::read_to_string(&p).await {
            println!("{}", text.trim());
        }
    }
    Ok(())
}

fn tracing_subscriber_init() {
    // Minimal init — full subscriber config is left to embedders.
    let _ = tracing_subscriber_try_init();
}

fn tracing_subscriber_try_init() -> Result<(), Box<dyn std::error::Error>> {
    Ok(())
}
