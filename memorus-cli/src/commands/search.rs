//! `memorus-r search` subcommand — search the knowledge base.

use memorus_core::config::MemorusConfig;

use crate::memory_factory::build_memory_from_config;
use crate::output;

/// Run the search command with the given parameters.
pub async fn run(
    config: &MemorusConfig,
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

    let tag_filter: Option<Vec<String>> = tags.map(|t| {
        let list: Vec<String> = t
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let formatted: Vec<String> = list.iter().map(|s| output::format_tag(s)).collect();
        println!("  Tags:      {}", formatted.join(" "));
        list
    });

    output::print_separator();

    let memory = build_memory_from_config(config.clone())
        .await
        .map_err(|e| anyhow::anyhow!("failed to open memory store: {e}"))?;

    let mut results = memory
        .search(query, Some(limit), None, Some(threshold as f64), None)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    // Tag filtering is applied in-process on the result metadata, since the
    // vector search itself is purely semantic. Done here (not silently
    // dropped) so the --tags flag has real effect.
    if let Some(ref wanted) = tag_filter {
        results.retain(|r| {
            r.metadata
                .get("tags")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str())
                        .any(|t| wanted.iter().any(|w| w == t))
                })
                .unwrap_or(false)
        });
    }

    if results.is_empty() {
        output::print_warning("No matching memories found.");
        return Ok(());
    }

    for r in &results {
        println!(
            "  [{}] {}  {}",
            output::format_score(r.score as f32),
            r.memory,
            output::format_id(&r.id),
        );
    }
    output::print_separator();
    output::print_success(&format!("{} result(s)", results.len()));

    Ok(())
}
