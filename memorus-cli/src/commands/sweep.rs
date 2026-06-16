//! `memorus-r sweep` subcommand — trigger a decay sweep over all memories.

use memorus_ace::decay::DecayEngine;
use memorus_core::config::MemorusConfig;

use crate::memory_factory::build_memory_from_config;
use crate::output;

/// Run the sweep command to apply time-based decay and archive low-weight memories.
pub async fn run(config: &MemorusConfig) -> anyhow::Result<()> {
    println!("{}", output::format_header("Decay Sweep"));
    output::print_separator();

    let memory = build_memory_from_config(config.clone())
        .await
        .map_err(|e| anyhow::anyhow!("failed to open memory store: {e}"))?;

    let bullets = memory
        .get_all(None, None, None, None)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    if bullets.is_empty() {
        output::print_warning("No memories to sweep.");
        return Ok(());
    }

    // Build the decay engine from the configured Ebbinghaus parameters so the
    // sweep matches the rest of the system (config_bridge is the single source
    // of truth for the core -> ace DecayConfig mapping).
    let engine = DecayEngine::new((&config.ace.decay).into());
    let sweep = engine
        .sweep(&bullets)
        .map_err(|e| anyhow::anyhow!("decay sweep failed: {e}"))?;

    let weight_updates: Vec<(uuid::Uuid, f64)> =
        sweep.updated.iter().map(|u| (u.id, u.new_weight)).collect();
    let archive_ids: Vec<uuid::Uuid> = sweep.archived.iter().map(|a| a.id).collect();

    let (updated, archived) = memory
        .persist_decay_sweep(&weight_updates, &archive_ids)
        .await
        .map_err(|e| anyhow::anyhow!("failed to persist sweep: {e}"))?;

    output::print_kv("Scanned", &bullets.len().to_string());
    output::print_kv("Weights updated", &updated.to_string());
    output::print_kv("Archived", &archived.to_string());
    output::print_kv("Promoted permanent", &sweep.permanent.len().to_string());
    output::print_separator();
    output::print_success("Decay sweep complete.");

    Ok(())
}
