//! `memorus-r import` subcommand — import knowledge from file.

use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::PathBuf;

use std::collections::HashMap;

use clap::Args;

use crate::memory_factory::build_memory_from_config;
use crate::output;
use memorus_core::config::MemorusConfig;
use memorus_core::import_export::{ImportFormat, ImportOptions};

/// Arguments for the `import` subcommand.
#[derive(Args, Debug)]
pub struct ImportArgs {
    /// Import format: json or jsonl
    #[arg(long, default_value = "json")]
    pub format: String,

    /// Input file path (reads from stdin if omitted)
    #[arg(long, short)]
    pub input: Option<PathBuf>,

    /// Skip deduplication and force import all records
    #[arg(long)]
    pub force: bool,
}

/// Parse user-supplied format string into ImportFormat.
fn parse_format(s: &str) -> anyhow::Result<ImportFormat> {
    match s.to_lowercase().as_str() {
        "json" => Ok(ImportFormat::Json),
        "jsonl" => Ok(ImportFormat::Jsonl),
        other => anyhow::bail!("Unsupported import format: {other}. Use json or jsonl."),
    }
}

/// Run the import command.
pub async fn run(config: &MemorusConfig, args: &ImportArgs) -> anyhow::Result<()> {
    let format = parse_format(&args.format)?;
    let options = ImportOptions { force: args.force };

    let reader: Box<dyn BufRead> = if let Some(ref path) = args.input {
        let file = File::open(path)?;
        Box::new(BufReader::new(file))
    } else {
        Box::new(BufReader::new(io::stdin().lock()))
    };

    let (bullets, result) =
        memorus_core::import_export::import_from_reader(reader, format, &options)?;

    // Persist each parsed bullet through the normal add() path. We report the
    // count actually written, and fail loudly if persistence errors out rather
    // than reporting a false-positive success (R-CLI-3).
    let memory = build_memory_from_config(config.clone())
        .await
        .map_err(|e| anyhow::anyhow!("failed to open memory store: {e}"))?;

    let mut persisted = 0usize;
    for bullet in &bullets {
        let mut metadata: HashMap<String, serde_json::Value> = HashMap::new();
        if !bullet.tags.is_empty() {
            metadata.insert("tags".to_string(), serde_json::json!(bullet.tags));
        }
        let meta = if metadata.is_empty() { None } else { Some(metadata) };
        memory
            .add(&bullet.content, None, None, None, meta, false)
            .await
            .map_err(|e| {
                anyhow::anyhow!(
                    "persisted {persisted}/{} before failing on bullet {}: {e}",
                    bullets.len(),
                    bullet.id
                )
            })?;
        persisted += 1;
    }

    output::print_success(&format!("Imported and persisted {persisted} memories"));
    if result.skipped > 0 {
        output::print_warning(&format!("Skipped {} duplicates during parse", result.skipped));
    }
    if !result.errors.is_empty() {
        output::print_warning(&format!("{} lines had errors:", result.errors.len()));
        for err in &result.errors {
            eprintln!("  {err}");
        }
    }

    Ok(())
}
