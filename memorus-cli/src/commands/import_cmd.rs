//! `memorus-r import` subcommand — import knowledge from file.

use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::PathBuf;

use clap::Args;

use crate::output;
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
pub async fn run(args: &ImportArgs) -> anyhow::Result<()> {
    let format = parse_format(&args.format)?;
    let options = ImportOptions { force: args.force };

    let reader: Box<dyn BufRead> = if let Some(ref path) = args.input {
        let file = File::open(path)?;
        Box::new(BufReader::new(file))
    } else {
        Box::new(BufReader::new(io::stdin().lock()))
    };

    let (_bullets, result) =
        memorus_core::import_export::import_from_reader(reader, format, &options)?;

    // TODO: persist imported bullets into the actual storage backend

    output::print_success(&format!("Imported {} memories", result.imported));
    if result.skipped > 0 {
        output::print_warning(&format!("Skipped {} duplicates", result.skipped));
    }
    if !result.errors.is_empty() {
        output::print_warning(&format!("{} lines had errors:", result.errors.len()));
        for err in &result.errors {
            eprintln!("  {err}");
        }
    }

    Ok(())
}
