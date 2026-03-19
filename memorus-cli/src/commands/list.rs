//! `memorus-r list` subcommand — list memories in the knowledge base.

use crate::output;

/// Run the list command to display stored memories.
pub async fn run(limit: usize, offset: usize, sort: &str) -> anyhow::Result<()> {
    println!("{}", output::format_header("Memory List"));
    output::print_separator();

    println!("  Limit:   {limit}");
    println!("  Offset:  {offset}");
    println!("  Sort by: {sort}");

    output::print_separator();

    // TODO: Query the storage backend with pagination (limit/offset) and
    // sorting, then render each BulletMetadata entry in a formatted table.

    output::print_warning("List requires an active storage connection. No memories to display.");

    Ok(())
}
