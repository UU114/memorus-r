//! `memorus-r conflicts` subcommand — display conflicting memory entries.

use crate::output;

/// Run the conflicts command to list memory pairs with incompatible content.
pub async fn run() -> anyhow::Result<()> {
    println!("{}", output::format_header("Conflict Report"));
    output::print_separator();

    // TODO: Query the storage backend for memories that have overlapping
    // incompatible_tags or have been flagged as contradictory by the curator.

    output::print_warning("Conflicts requires an active storage connection. No conflicts to display.");

    Ok(())
}
