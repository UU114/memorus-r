//! `memorus-r completions` subcommand — generate shell completion scripts.

use clap::CommandFactory;
use clap_complete::Shell;

use crate::Cli;

/// Generate and print shell completion scripts to stdout.
pub fn run(shell: Shell) -> anyhow::Result<()> {
    let mut cmd = Cli::command();
    clap_complete::generate(shell, &mut cmd, "memorus-r", &mut std::io::stdout());
    crate::output::print_success(&format!("Generated {shell:?} completions"));
    Ok(())
}
