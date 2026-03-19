//! `memorus-r status` subcommand — display knowledge base statistics.

use crate::output;

/// Run the status command, displaying a summary of the knowledge base.
pub async fn run() -> anyhow::Result<()> {
    println!("{}", output::format_header("Memorus Knowledge Base Status"));
    output::print_separator();

    // TODO: Connect to actual storage backend to retrieve real statistics.
    // For now, display a placeholder framework showing the intended output format.

    output::print_kv("Total memories", "0");
    output::print_kv("Active", "0");
    output::print_kv("Archived", "0");
    output::print_kv("Conflicts", "0");
    output::print_separator();
    output::print_kv("Storage backend", "sqlite (default)");
    output::print_kv("Database path", "(not configured)");
    output::print_separator();

    output::print_warning("No active storage connection. Run with a valid config to see live stats.");

    Ok(())
}
