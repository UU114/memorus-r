//! `memorus-r forget` subcommand — remove a memory by ID.

use crate::output;

/// Run the forget command to delete a memory entry.
pub async fn run(id: &str, force: bool) -> anyhow::Result<()> {
    println!("{}", output::format_header("Forget Memory"));
    output::print_separator();

    println!("  Target ID: {}", output::format_id(id));
    println!("  Force:     {force}");

    if !force {
        // TODO: In a real implementation, prompt the user for confirmation
        // via stdin. For now, print a notice.
        output::print_warning("Use --force to skip confirmation prompt.");
    }

    output::print_separator();

    // TODO: Look up the memory by ID in the storage backend, optionally
    // confirm with the user, then delete it.

    output::print_warning("Forget requires an active storage connection. Nothing was deleted.");

    Ok(())
}
