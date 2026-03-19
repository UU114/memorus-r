//! `memorus-r search` subcommand — search the knowledge base.

use crate::output;

/// Run the search command with the given parameters.
pub async fn run(
    query: &str,
    limit: usize,
    threshold: f32,
    tags: Option<&str>,
) -> anyhow::Result<()> {
    println!("{}", output::format_header("Search Results"));
    output::print_separator();

    println!("  Query:     {query}");
    println!("  Limit:     {limit}");
    println!("  Threshold: {}", output::format_score(threshold));

    if let Some(tags) = tags {
        let formatted: Vec<String> = tags.split(',').map(|t| output::format_tag(t.trim())).collect();
        println!("  Tags:      {}", formatted.join(" "));
    }

    output::print_separator();

    // TODO: Initialize embedding provider and vector store to perform actual
    // semantic search. For now, display the placeholder message below.

    output::print_warning("Search requires an active storage connection. No results to display.");

    Ok(())
}
