//! Subcommand implementations for the memorus-r CLI.

pub mod completions;
pub mod conflicts;
pub mod consolidate;
pub mod export;
pub mod forget;
pub mod import_cmd;
pub mod inbox;
pub mod learn;
pub mod list;
pub mod purpose;
pub mod review;
pub mod search;
pub mod status;
pub mod sweep;
pub mod topics;
pub mod verify;
#[cfg(feature = "team")]
pub mod team;

use crate::Commands;
#[cfg(feature = "team")]
use crate::TeamCommand;
use memorus_core::config::MemorusConfig;

/// Route a parsed CLI command to its handler.
pub async fn dispatch(cmd: &Commands, config: &MemorusConfig) -> anyhow::Result<()> {
    match cmd {
        Commands::Status => status::run(config).await,
        Commands::Search {
            query,
            limit,
            threshold,
            tags,
        } => search::run(config, query, *limit, *threshold, tags.as_deref()).await,
        Commands::Learn {
            content,
            tags,
            user_id,
        } => learn::run(config, content, tags.as_deref(), user_id.as_deref()).await,
        Commands::List {
            limit,
            offset,
            sort,
        } => list::run(config, *limit, *offset, sort).await,
        Commands::Forget { id, force } => forget::run(config, id, *force).await,
        Commands::Sweep => sweep::run(config).await,
        Commands::Conflicts { r#type, json } => {
            conflicts::run(r#type.as_deref(), *json).await
        }
        Commands::Verify {
            rehydrate_anchors,
            stale_only,
            scope,
            user_id,
            dry_run,
            json,
        } => {
            verify::run(
                *rehydrate_anchors,
                *stale_only,
                scope.as_deref(),
                user_id.as_deref(),
                *dry_run,
                *json,
            )
            .await
        }
        Commands::Completions { shell } => completions::run(*shell),
        Commands::Export(args) => export::run(config, args).await,
        Commands::Import(args) => import_cmd::run(config, args).await,
        #[cfg(feature = "team")]
        Commands::Team { command } => match command {
            TeamCommand::Status { json } => team::run_status(*json).await,
            TeamCommand::Sync { json } => team::run_sync(*json).await,
            TeamCommand::Nominate {
                hash,
                query,
                top,
                json,
            } => team::run_nominate(hash.as_deref(), query.as_deref(), *top, *json).await,
            TeamCommand::Export { scope, out } => {
                team::run_export(scope.as_deref(), out.as_deref()).await
            }
            TeamCommand::List { json, limit } => team::run_list(*json, *limit).await,
        },
        Commands::Purpose { command } => purpose::run(command).await,
        Commands::Consolidate { now } => consolidate::run(*now).await,
        Commands::Review { command } => review::run(command).await,
        Commands::Inbox { command } => inbox::run(command).await,
        Commands::Topics { command } => topics::run(command).await,
    }
}
