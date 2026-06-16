#![forbid(unsafe_code)]

//! memorus-r: Intelligent memory management CLI for AI agents.

mod commands;
mod config;
mod memory_factory;
mod output;

use std::path::PathBuf;

use clap::{Parser, Subcommand};

/// Intelligent memory management for AI.
#[derive(Parser)]
#[command(name = "memorus-r", version, about = "Intelligent memory management for AI")]
pub struct Cli {
    /// Subcommand to execute
    #[command(subcommand)]
    pub command: Commands,

    /// Path to configuration file (TOML or YAML)
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,

    /// Path to database file
    #[arg(long, global = true)]
    pub db: Option<PathBuf>,

    /// Enable verbose logging output
    #[arg(short, long, global = true)]
    pub verbose: bool,

    /// Suppress all non-essential output
    #[arg(short, long, global = true)]
    pub quiet: bool,

    /// Disable colored output
    #[arg(long, global = true)]
    pub no_color: bool,
}

/// Available subcommands.
#[derive(Subcommand)]
pub enum Commands {
    /// Show knowledge base status and statistics
    Status,

    /// Search the knowledge base
    Search {
        /// Search query string
        query: String,

        /// Maximum number of results to return
        #[arg(short, long, default_value = "10")]
        limit: usize,

        /// Minimum relevance score threshold
        #[arg(short, long, default_value = "0.3")]
        threshold: f32,

        /// Filter by tags (comma-separated)
        #[arg(long)]
        tags: Option<String>,
    },

    /// Learn new knowledge from input
    Learn {
        /// Content to learn
        content: String,

        /// Tags for the new memory (comma-separated)
        #[arg(long)]
        tags: Option<String>,

        /// Associate memory with a specific user
        #[arg(long)]
        user_id: Option<String>,
    },

    /// List stored memories
    List {
        /// Maximum number of entries to display
        #[arg(short, long, default_value = "20")]
        limit: usize,

        /// Number of entries to skip
        #[arg(long, default_value = "0")]
        offset: usize,

        /// Sort field (created, updated, recall_count, decay_weight)
        #[arg(long, default_value = "created")]
        sort: String,
    },

    /// Forget (delete) a memory by ID
    Forget {
        /// UUID of the memory to forget
        id: String,

        /// Skip confirmation prompt
        #[arg(short, long)]
        force: bool,
    },

    /// Run a decay sweep over all memories
    Sweep,

    /// Show conflicting memory entries
    Conflicts {
        /// Filter conflicts by wire-form type (anchor_mismatch, opposing_pair, ...)
        #[arg(long)]
        r#type: Option<String>,

        /// Output as JSON
        #[arg(long)]
        json: bool,
    },

    /// Verify bullets against the live filesystem (STORY-R105)
    Verify {
        /// Backfill anchors on bullets where `anchors == []`
        #[arg(long = "rehydrate-anchors")]
        rehydrate_anchors: bool,

        /// Only verify bullets whose stored verified_status is null or "stale"
        #[arg(long = "stale-only")]
        stale_only: bool,

        /// Filter to a single scope (e.g. project:myapp)
        #[arg(long)]
        scope: Option<String>,

        /// Filter loaded bullets by user ID (omitted = all users)
        #[arg(long = "user-id")]
        user_id: Option<String>,

        /// Compute the report without writing anything to the store
        #[arg(long = "dry-run")]
        dry_run: bool,

        /// Output as JSON (shape mirrors `memorus verify --json`)
        #[arg(long)]
        json: bool,
    },

    /// Generate shell completion scripts
    Completions {
        /// Target shell
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },

    /// Export knowledge base to file
    Export(commands::export::ExportArgs),

    /// Import knowledge from file
    Import(commands::import_cmd::ImportArgs),

    /// Team memory management
    #[cfg(feature = "team")]
    Team {
        #[command(subcommand)]
        command: TeamCommand,
    },

    /// Manage pool Purpose (.ace/purpose.md)
    Purpose {
        #[command(subcommand)]
        command: commands::purpose::PurposeCommand,
    },

    /// Run corpus consolidation (merge duplicates, triage conflicts)
    Consolidate {
        /// Force-run a consolidate pass immediately.
        #[arg(long)]
        now: bool,
    },

    /// Inspect and process the consolidate review queue
    Review {
        #[command(subcommand)]
        command: commands::review::ReviewCommand,
    },

    /// Manage the deferred-distillation inbox (STORY-R095)
    Inbox {
        #[command(subcommand)]
        command: commands::inbox::InboxCommand,
    },

    /// Manage TopicPage aggregation (STORY-R097)
    Topics {
        #[command(subcommand)]
        command: commands::topics::TopicsCommand,
    },
}

/// Team subcommands for team memory management.
#[cfg(feature = "team")]
#[derive(Subcommand)]
pub enum TeamCommand {
    /// Show team sync status
    Status {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Trigger manual sync with team server
    Sync {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Nominate a bullet to team
    Nominate {
        /// Bullet hash to nominate
        #[arg(long)]
        hash: Option<String>,
        /// Search query to find candidates
        #[arg(long)]
        query: Option<String>,
        /// Number of candidates to show
        #[arg(long, default_value = "5")]
        top: usize,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Export team playbook to `.ace/playbook.jsonl` + `.ace/index.md`
    Export {
        /// Playbook scope (e.g. `team:backend`)
        #[arg(long)]
        scope: Option<String>,
        /// Output directory (defaults to `.ace`)
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// List team bullets with status + last-verified column (STORY-R104)
    List {
        /// Output as JSON
        #[arg(long)]
        json: bool,
        /// Max rows to show
        #[arg(long, default_value = "50")]
        limit: usize,
    },
}

fn init_logging(verbose: bool, quiet: bool) {
    use tracing_subscriber::EnvFilter;

    let filter = if quiet {
        EnvFilter::new("error")
    } else if verbose {
        EnvFilter::new("debug")
    } else {
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"))
    };

    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();

    // Disable color if requested
    if cli.no_color {
        colored::control::set_override(false);
    }

    init_logging(cli.verbose, cli.quiet);

    if let Err(e) = run(cli).await {
        output::print_error(&format!("{e:#}"));
        std::process::exit(1);
    }
}

async fn run(cli: Cli) -> anyhow::Result<()> {
    let cfg = config::load_config(&cli)?;
    commands::dispatch(&cli.command, &cfg).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn test_cli_status() {
        let cli = Cli::parse_from(["memorus-r", "status"]);
        assert!(matches!(cli.command, Commands::Status));
        assert!(!cli.verbose);
        assert!(!cli.quiet);
        assert!(!cli.no_color);
        assert!(cli.config.is_none());
        assert!(cli.db.is_none());
    }

    #[test]
    fn test_cli_search_defaults() {
        let cli = Cli::parse_from(["memorus-r", "search", "rust async"]);
        match &cli.command {
            Commands::Search {
                query,
                limit,
                threshold,
                tags,
            } => {
                assert_eq!(query, "rust async");
                assert_eq!(*limit, 10);
                assert!((*threshold - 0.3).abs() < f32::EPSILON);
                assert!(tags.is_none());
            }
            _ => panic!("Expected Search command"),
        }
    }

    #[test]
    fn test_cli_search_all_args() {
        let cli = Cli::parse_from([
            "memorus-r",
            "search",
            "query text",
            "--limit",
            "5",
            "--threshold",
            "0.7",
            "--tags",
            "rust,cargo",
        ]);
        match &cli.command {
            Commands::Search {
                query,
                limit,
                threshold,
                tags,
            } => {
                assert_eq!(query, "query text");
                assert_eq!(*limit, 5);
                assert!((*threshold - 0.7).abs() < f32::EPSILON);
                assert_eq!(tags.as_deref(), Some("rust,cargo"));
            }
            _ => panic!("Expected Search command"),
        }
    }

    #[test]
    fn test_cli_learn_defaults() {
        let cli = Cli::parse_from(["memorus-r", "learn", "cargo build is fast"]);
        match &cli.command {
            Commands::Learn {
                content,
                tags,
                user_id,
            } => {
                assert_eq!(content, "cargo build is fast");
                assert!(tags.is_none());
                assert!(user_id.is_none());
            }
            _ => panic!("Expected Learn command"),
        }
    }

    #[test]
    fn test_cli_learn_all_args() {
        let cli = Cli::parse_from([
            "memorus-r",
            "learn",
            "use --release for prod",
            "--tags",
            "cargo,perf",
            "--user-id",
            "dev-42",
        ]);
        match &cli.command {
            Commands::Learn {
                content,
                tags,
                user_id,
            } => {
                assert_eq!(content, "use --release for prod");
                assert_eq!(tags.as_deref(), Some("cargo,perf"));
                assert_eq!(user_id.as_deref(), Some("dev-42"));
            }
            _ => panic!("Expected Learn command"),
        }
    }

    #[test]
    fn test_cli_list_defaults() {
        let cli = Cli::parse_from(["memorus-r", "list"]);
        match &cli.command {
            Commands::List {
                limit,
                offset,
                sort,
            } => {
                assert_eq!(*limit, 20);
                assert_eq!(*offset, 0);
                assert_eq!(sort, "created");
            }
            _ => panic!("Expected List command"),
        }
    }

    #[test]
    fn test_cli_list_all_args() {
        let cli = Cli::parse_from([
            "memorus-r",
            "list",
            "--limit",
            "50",
            "--offset",
            "10",
            "--sort",
            "decay_weight",
        ]);
        match &cli.command {
            Commands::List {
                limit,
                offset,
                sort,
            } => {
                assert_eq!(*limit, 50);
                assert_eq!(*offset, 10);
                assert_eq!(sort, "decay_weight");
            }
            _ => panic!("Expected List command"),
        }
    }

    #[test]
    fn test_cli_forget_defaults() {
        let cli = Cli::parse_from(["memorus-r", "forget", "550e8400-e29b-41d4-a716-446655440000"]);
        match &cli.command {
            Commands::Forget { id, force } => {
                assert_eq!(id, "550e8400-e29b-41d4-a716-446655440000");
                assert!(!*force);
            }
            _ => panic!("Expected Forget command"),
        }
    }

    #[test]
    fn test_cli_forget_force() {
        let cli = Cli::parse_from([
            "memorus-r",
            "forget",
            "some-uuid",
            "--force",
        ]);
        match &cli.command {
            Commands::Forget { id, force } => {
                assert_eq!(id, "some-uuid");
                assert!(*force);
            }
            _ => panic!("Expected Forget command"),
        }
    }

    #[test]
    fn test_cli_sweep() {
        let cli = Cli::parse_from(["memorus-r", "sweep"]);
        assert!(matches!(cli.command, Commands::Sweep));
    }

    #[test]
    fn test_cli_conflicts() {
        let cli = Cli::parse_from(["memorus-r", "conflicts"]);
        match cli.command {
            Commands::Conflicts { r#type, json } => {
                assert!(r#type.is_none());
                assert!(!json);
            }
            _ => panic!("Expected Conflicts command"),
        }
    }

    #[test]
    fn test_cli_conflicts_with_type() {
        let cli = Cli::parse_from([
            "memorus-r", "conflicts", "--type", "anchor_mismatch", "--json",
        ]);
        match cli.command {
            Commands::Conflicts { r#type, json } => {
                assert_eq!(r#type.as_deref(), Some("anchor_mismatch"));
                assert!(json);
            }
            _ => panic!("Expected Conflicts command"),
        }
    }

    #[test]
    fn test_cli_verify_defaults() {
        let cli = Cli::parse_from(["memorus-r", "verify"]);
        match cli.command {
            Commands::Verify {
                rehydrate_anchors,
                stale_only,
                scope,
                user_id,
                dry_run,
                json,
            } => {
                assert!(!rehydrate_anchors);
                assert!(!stale_only);
                assert!(scope.is_none());
                assert!(user_id.is_none());
                assert!(!dry_run);
                assert!(!json);
            }
            _ => panic!("Expected Verify command"),
        }
    }

    #[test]
    fn test_cli_verify_all_flags() {
        let cli = Cli::parse_from([
            "memorus-r",
            "verify",
            "--rehydrate-anchors",
            "--stale-only",
            "--scope",
            "project:foo",
            "--user-id",
            "alice",
            "--dry-run",
            "--json",
        ]);
        match cli.command {
            Commands::Verify {
                rehydrate_anchors,
                stale_only,
                scope,
                user_id,
                dry_run,
                json,
            } => {
                assert!(rehydrate_anchors);
                assert!(stale_only);
                assert_eq!(scope.as_deref(), Some("project:foo"));
                assert_eq!(user_id.as_deref(), Some("alice"));
                assert!(dry_run);
                assert!(json);
            }
            _ => panic!("Expected Verify command"),
        }
    }

    #[test]
    fn test_cli_completions_bash() {
        let cli = Cli::parse_from(["memorus-r", "completions", "bash"]);
        match &cli.command {
            Commands::Completions { shell } => {
                assert_eq!(*shell, clap_complete::Shell::Bash);
            }
            _ => panic!("Expected Completions command"),
        }
    }

    #[test]
    fn test_cli_completions_zsh() {
        let cli = Cli::parse_from(["memorus-r", "completions", "zsh"]);
        match &cli.command {
            Commands::Completions { shell } => {
                assert_eq!(*shell, clap_complete::Shell::Zsh);
            }
            _ => panic!("Expected Completions command"),
        }
    }

    #[test]
    fn test_cli_completions_powershell() {
        let cli = Cli::parse_from(["memorus-r", "completions", "powershell"]);
        match &cli.command {
            Commands::Completions { shell } => {
                assert_eq!(*shell, clap_complete::Shell::PowerShell);
            }
            _ => panic!("Expected Completions command"),
        }
    }

    #[test]
    fn test_cli_completions_fish() {
        let cli = Cli::parse_from(["memorus-r", "completions", "fish"]);
        match &cli.command {
            Commands::Completions { shell } => {
                assert_eq!(*shell, clap_complete::Shell::Fish);
            }
            _ => panic!("Expected Completions command"),
        }
    }

    #[test]
    fn test_cli_global_flags() {
        let cli = Cli::parse_from([
            "memorus-r",
            "--verbose",
            "--no-color",
            "--config",
            "/tmp/test.toml",
            "--db",
            "/tmp/test.db",
            "status",
        ]);
        assert!(cli.verbose);
        assert!(!cli.quiet);
        assert!(cli.no_color);
        assert_eq!(cli.config.as_deref(), Some(std::path::Path::new("/tmp/test.toml")));
        assert_eq!(cli.db.as_deref(), Some(std::path::Path::new("/tmp/test.db")));
        assert!(matches!(cli.command, Commands::Status));
    }

    #[test]
    fn test_cli_quiet_flag() {
        let cli = Cli::parse_from(["memorus-r", "--quiet", "status"]);
        assert!(cli.quiet);
        assert!(!cli.verbose);
    }

    #[test]
    fn test_cli_short_flags() {
        let cli = Cli::parse_from(["memorus-r", "-v", "status"]);
        assert!(cli.verbose);

        let cli = Cli::parse_from(["memorus-r", "-q", "status"]);
        assert!(cli.quiet);
    }

    #[test]
    fn test_cli_search_short_flags() {
        let cli = Cli::parse_from([
            "memorus-r", "search", "test", "-l", "5", "-t", "0.8",
        ]);
        match &cli.command {
            Commands::Search {
                query,
                limit,
                threshold,
                ..
            } => {
                assert_eq!(query, "test");
                assert_eq!(*limit, 5);
                assert!((*threshold - 0.8).abs() < f32::EPSILON);
            }
            _ => panic!("Expected Search command"),
        }
    }

    #[test]
    fn test_cli_forget_short_force() {
        let cli = Cli::parse_from(["memorus-r", "forget", "id-123", "-f"]);
        match &cli.command {
            Commands::Forget { id, force } => {
                assert_eq!(id, "id-123");
                assert!(*force);
            }
            _ => panic!("Expected Forget command"),
        }
    }

    #[test]
    fn test_cli_list_short_limit() {
        let cli = Cli::parse_from(["memorus-r", "list", "-l", "3"]);
        match &cli.command {
            Commands::List { limit, .. } => {
                assert_eq!(*limit, 3);
            }
            _ => panic!("Expected List command"),
        }
    }

    #[cfg(feature = "team")]
    #[test]
    fn test_cli_team_status() {
        let cli = Cli::parse_from(["memorus-r", "team", "status"]);
        match &cli.command {
            Commands::Team { command } => {
                assert!(matches!(command, TeamCommand::Status { json: false }));
            }
            _ => panic!("Expected Team command"),
        }
    }

    #[cfg(feature = "team")]
    #[test]
    fn test_cli_team_status_json() {
        let cli = Cli::parse_from(["memorus-r", "team", "status", "--json"]);
        match &cli.command {
            Commands::Team { command } => {
                assert!(matches!(command, TeamCommand::Status { json: true }));
            }
            _ => panic!("Expected Team command"),
        }
    }

    #[cfg(feature = "team")]
    #[test]
    fn test_cli_team_sync() {
        let cli = Cli::parse_from(["memorus-r", "team", "sync"]);
        match &cli.command {
            Commands::Team { command } => {
                assert!(matches!(command, TeamCommand::Sync { json: false }));
            }
            _ => panic!("Expected Team command"),
        }
    }

    #[cfg(feature = "team")]
    #[test]
    fn test_cli_team_nominate_hash() {
        let cli = Cli::parse_from(["memorus-r", "team", "nominate", "--hash", "abc123"]);
        match &cli.command {
            Commands::Team { command } => match command {
                TeamCommand::Nominate {
                    hash,
                    query,
                    top,
                    json,
                } => {
                    assert_eq!(hash.as_deref(), Some("abc123"));
                    assert!(query.is_none());
                    assert_eq!(*top, 5);
                    assert!(!*json);
                }
                _ => panic!("Expected Nominate"),
            },
            _ => panic!("Expected Team command"),
        }
    }

    #[cfg(feature = "team")]
    #[test]
    fn test_cli_team_export_defaults() {
        let cli = Cli::parse_from(["memorus-r", "team", "export"]);
        match &cli.command {
            Commands::Team { command } => match command {
                TeamCommand::Export { scope, out } => {
                    assert!(scope.is_none());
                    assert!(out.is_none());
                }
                _ => panic!("Expected Export"),
            },
            _ => panic!("Expected Team command"),
        }
    }

    #[cfg(feature = "team")]
    #[test]
    fn test_cli_team_export_args() {
        let cli = Cli::parse_from([
            "memorus-r",
            "team",
            "export",
            "--scope",
            "team:backend",
            "--out",
            "/tmp/ace",
        ]);
        match &cli.command {
            Commands::Team { command } => match command {
                TeamCommand::Export { scope, out } => {
                    assert_eq!(scope.as_deref(), Some("team:backend"));
                    assert_eq!(out.as_deref(), Some(std::path::Path::new("/tmp/ace")));
                }
                _ => panic!("Expected Export"),
            },
            _ => panic!("Expected Team command"),
        }
    }

    #[cfg(feature = "team")]
    #[test]
    fn test_cli_team_list_defaults() {
        let cli = Cli::parse_from(["memorus-r", "team", "list"]);
        match &cli.command {
            Commands::Team { command } => match command {
                TeamCommand::List { json, limit } => {
                    assert!(!*json);
                    assert_eq!(*limit, 50);
                }
                _ => panic!("Expected List"),
            },
            _ => panic!("Expected Team command"),
        }
    }

    #[cfg(feature = "team")]
    #[test]
    fn test_cli_team_list_json_and_limit() {
        let cli = Cli::parse_from([
            "memorus-r", "team", "list", "--json", "--limit", "10",
        ]);
        match &cli.command {
            Commands::Team { command } => match command {
                TeamCommand::List { json, limit } => {
                    assert!(*json);
                    assert_eq!(*limit, 10);
                }
                _ => panic!("Expected List"),
            },
            _ => panic!("Expected Team command"),
        }
    }

    #[cfg(feature = "team")]
    #[test]
    fn test_cli_team_nominate_query() {
        let cli = Cli::parse_from([
            "memorus-r",
            "team",
            "nominate",
            "--query",
            "database pool",
            "--top",
            "3",
            "--json",
        ]);
        match &cli.command {
            Commands::Team { command } => match command {
                TeamCommand::Nominate {
                    hash,
                    query,
                    top,
                    json,
                } => {
                    assert!(hash.is_none());
                    assert_eq!(query.as_deref(), Some("database pool"));
                    assert_eq!(*top, 3);
                    assert!(*json);
                }
                _ => panic!("Expected Nominate"),
            },
            _ => panic!("Expected Team command"),
        }
    }
}
