//! `memorus-r status` subcommand — display knowledge base statistics.

use memorus_core::config::MemorusConfig;

use crate::memory_factory::build_memory_from_config;
use crate::output;

/// Run the status command, displaying a summary of the knowledge base.
pub async fn run(config: &MemorusConfig) -> anyhow::Result<()> {
    println!("{}", output::format_header("Memorus Knowledge Base Status"));
    output::print_separator();

    let memory = build_memory_from_config(config.clone())
        .await
        .map_err(|e| anyhow::anyhow!("failed to open memory store: {e}"))?;

    let bullets = memory
        .get_all(None, None, None, None)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let total = bullets.len();

    output::print_kv("Total memories", &total.to_string());
    output::print_separator();
    output::print_kv("Storage backend", &config.memory.vector_store.provider);
    output::print_kv(
        "Database path",
        config
            .memory
            .vector_store
            .path
            .as_deref()
            .unwrap_or("(in-memory)"),
    );
    output::print_kv(
        "ACE pipeline",
        if config.ace.enabled { "enabled" } else { "disabled" },
    );
    output::print_separator();

    Ok(())
}
