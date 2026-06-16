//! `memorus-r forget` subcommand — remove a memory by ID.

use std::io::{self, Write};

use memorus_core::config::MemorusConfig;

use crate::memory_factory::build_memory_from_config;
use crate::output;

/// Run the forget command to delete a memory entry.
pub async fn run(config: &MemorusConfig, id: &str, force: bool) -> anyhow::Result<()> {
    println!("{}", output::format_header("Forget Memory"));
    output::print_separator();

    println!("  Target ID: {}", output::format_id(id));

    let memory = build_memory_from_config(config.clone())
        .await
        .map_err(|e| anyhow::anyhow!("failed to open memory store: {e}"))?;

    // Confirm the target exists before doing anything destructive.
    let existing = memory
        .get(id)
        .await
        .map_err(|_| anyhow::anyhow!("no memory found with id {id}"))?;
    println!("  Content:   {}", existing.content);
    output::print_separator();

    if !force && !confirm("Delete this memory? [y/N] ")? {
        output::print_warning("Aborted. Nothing was deleted.");
        return Ok(());
    }

    memory
        .delete(id)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    output::print_success(&format!("Deleted memory {}", output::format_id(id)));

    Ok(())
}

/// Prompt the user on stdin for a yes/no confirmation. Defaults to "no" on an
/// empty line or any non-affirmative answer.
fn confirm(prompt: &str) -> anyhow::Result<bool> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut answer = String::new();
    io::stdin().read_line(&mut answer)?;
    let a = answer.trim().to_lowercase();
    Ok(a == "y" || a == "yes")
}
