//! `memorus-r list` subcommand — list memories in the knowledge base.

use memorus_core::config::MemorusConfig;

use crate::memory_factory::build_memory_from_config;
use crate::output;

/// Run the list command to display stored memories.
pub async fn run(
    config: &MemorusConfig,
    limit: usize,
    offset: usize,
    sort: &str,
) -> anyhow::Result<()> {
    println!("{}", output::format_header("Memory List"));
    output::print_separator();

    let memory = build_memory_from_config(config.clone())
        .await
        .map_err(|e| anyhow::anyhow!("failed to open memory store: {e}"))?;

    let mut bullets = memory
        .get_all(None, None, None, None)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    // Sort in-process; the store facade does not expose sort/offset params.
    match sort {
        "updated" => bullets.sort_by(|a, b| b.updated_at.cmp(&a.updated_at)),
        "recall_count" => bullets.sort_by(|a, b| b.recall_count.cmp(&a.recall_count)),
        "decay_weight" => bullets.sort_by(|a, b| {
            b.decay_weight
                .partial_cmp(&a.decay_weight)
                .unwrap_or(std::cmp::Ordering::Equal)
        }),
        // "created" (default) and any unknown value fall back to newest-first.
        _ => bullets.sort_by(|a, b| b.created_at.cmp(&a.created_at)),
    }

    let total = bullets.len();
    let page: Vec<_> = bullets.into_iter().skip(offset).take(limit).collect();

    if page.is_empty() {
        output::print_warning("No memories to display.");
        return Ok(());
    }

    for b in &page {
        let tags = if b.tags.is_empty() {
            String::new()
        } else {
            let formatted: Vec<String> = b.tags.iter().map(|t| output::format_tag(t)).collect();
            format!("  {}", formatted.join(" "))
        };
        println!(
            "  {}  w={:.3} r={}  {}{}",
            output::format_id(&b.id.to_string()),
            b.decay_weight,
            b.recall_count,
            b.content,
            tags,
        );
    }
    output::print_separator();
    output::print_success(&format!(
        "Showing {}-{} of {} (sort: {})",
        offset + 1,
        offset + page.len(),
        total,
        sort,
    ));

    Ok(())
}
