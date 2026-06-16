//! `memorus-r export` subcommand — export knowledge base to file.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

use clap::Args;

use crate::memory_factory::build_memory_from_config;
use crate::output;
use memorus_core::config::MemorusConfig;
use memorus_core::import_export::{ExportFilter, ExportFormat};

/// Arguments for the `export` subcommand.
#[derive(Args, Debug)]
pub struct ExportArgs {
    /// Export format: json, jsonl, or markdown
    #[arg(long, default_value = "json")]
    pub format: String,

    /// Output file path (writes to stdout if omitted)
    #[arg(long, short)]
    pub output: Option<PathBuf>,

    /// Filter by tags (comma-separated)
    #[arg(long)]
    pub tags: Option<String>,
}

/// Parse user-supplied format string into ExportFormat.
fn parse_format(s: &str) -> anyhow::Result<ExportFormat> {
    match s.to_lowercase().as_str() {
        "json" => Ok(ExportFormat::Json),
        "jsonl" => Ok(ExportFormat::Jsonl),
        "markdown" | "md" => Ok(ExportFormat::Markdown),
        other => anyhow::bail!("Unsupported export format: {other}. Use json, jsonl, or markdown."),
    }
}

/// Run the export command.
pub async fn run(config: &MemorusConfig, args: &ExportArgs) -> anyhow::Result<()> {
    let format = parse_format(&args.format)?;

    let filter = ExportFilter {
        tags: args
            .tags
            .as_ref()
            .map(|t| t.split(',').map(|s| s.trim().to_string()).collect()),
        section: None,
    };

    // Load the live bullet set from the configured store (export_to_writer
    // applies `filter` itself).
    let memory = build_memory_from_config(config.clone())
        .await
        .map_err(|e| anyhow::anyhow!("failed to open memory store: {e}"))?;
    let bullets: Vec<memorus_core::models::BulletMetadata> = memory
        .get_all(None, None, None, None)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let count = if let Some(ref path) = args.output {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        let c = memorus_core::import_export::export_to_writer(
            &bullets, format, &mut writer, &filter,
        )?;
        writer.flush()?;
        c
    } else {
        let stdout = io::stdout();
        let mut writer = BufWriter::new(stdout.lock());
        let c = memorus_core::import_export::export_to_writer(
            &bullets, format, &mut writer, &filter,
        )?;
        writer.flush()?;
        c
    };

    if let Some(ref path) = args.output {
        output::print_success(&format!(
            "Exported {count} memories to {}",
            path.display()
        ));
    } else {
        eprintln!();
        output::print_success(&format!("Exported {count} memories to stdout"));
    }

    Ok(())
}
