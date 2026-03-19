//! `memorus-r sweep` subcommand — trigger a decay sweep over all memories.

use crate::output;

/// Run the sweep command to apply time-based decay and archive low-weight memories.
pub async fn run() -> anyhow::Result<()> {
    println!("{}", output::format_header("Decay Sweep"));
    output::print_separator();

    // TODO: Initialize the decay engine, iterate over all memories, apply
    // decay_weight adjustments, and archive entries below the threshold.

    output::print_warning("Sweep requires an active storage connection. No sweep was performed.");

    Ok(())
}
