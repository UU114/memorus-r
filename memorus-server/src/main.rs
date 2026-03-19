//! memorus-server: Daemon process, REST API, and MCP Server for Memorus.

use clap::{Parser, Subcommand};
use memorus_server::daemon::{DaemonConfig, DaemonServer};
use memorus_server::daemon_client;
use memorus_server::mcp::McpServer;

/// Memorus Server — Daemon, REST API, and MCP Server.
#[derive(Parser)]
#[command(name = "memorus-server", about = "Memorus Server")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Manage the daemon process.
    Daemon {
        #[command(subcommand)]
        action: DaemonAction,
    },

    /// Start the REST API server.
    Serve {
        /// Port to listen on.
        #[arg(long, default_value = "8080")]
        port: u16,

        /// Bind address. Defaults to 127.0.0.1 for security.
        #[arg(long, default_value = "127.0.0.1")]
        bind: String,

        /// API key for authentication. Can also be set via MEMORUS_API_KEY env var.
        #[arg(long, env = "MEMORUS_API_KEY")]
        api_key: Option<String>,

        /// Disable authentication (development mode).
        #[arg(long, default_value = "false")]
        no_auth: bool,

        /// Allowed CORS origins (comma-separated). Defaults to permissive.
        #[arg(long)]
        cors_origins: Option<String>,
    },

    /// Start the MCP Server (stdio transport for IDE integration).
    Mcp {
        /// Path to memorus config file (TOML or YAML).
        #[arg(long)]
        config: Option<String>,
    },
}

#[derive(Subcommand)]
enum DaemonAction {
    /// Start the daemon process.
    Start,
    /// Stop the daemon process.
    Stop,
    /// Check daemon status.
    Status,
}

fn main() {
    // Initialize tracing
    tracing_subscriber_init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Daemon { action } => handle_daemon(action),
        Commands::Serve {
            port,
            bind,
            api_key,
            no_auth,
            cors_origins: _cors_origins,
        } => {
            let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
            rt.block_on(handle_serve(port, bind, api_key, no_auth));
        }
        Commands::Mcp { config } => {
            let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
            rt.block_on(handle_mcp(config));
        }
    }
}

/// Handle the `serve` subcommand — start the REST API server.
async fn handle_serve(port: u16, bind: String, api_key: Option<String>, no_auth: bool) {
    // Resolve api_key: --no-auth overrides any provided key
    let effective_key = if no_auth { None } else { api_key };

    if effective_key.is_none() {
        tracing::warn!("REST API server starting in NO-AUTH mode — all requests accepted without authentication");
    }

    // Initialize the memory engine
    let config = memorus_core::config::MemorusConfig::default();
    let memory = match memorus_core::memory::AsyncMemory::new(config).await {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Failed to initialize memory engine: {e}");
            std::process::exit(1);
        }
    };

    let rest_config = memorus_server::rest::RestServerConfig {
        bind_addr: bind,
        port,
        api_key: effective_key,
    };

    if let Err(e) = memorus_server::rest::serve(memory, rest_config).await {
        eprintln!("REST API server error: {e}");
        std::process::exit(1);
    }
}

/// Handle the `mcp` subcommand — start the MCP Server with stdio transport.
async fn handle_mcp(config: Option<String>) {
    let mut server = match McpServer::new(config.as_deref()).await {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Failed to initialize MCP Server: {e}");
            std::process::exit(1);
        }
    };

    if let Err(e) = server.run_stdio().await {
        eprintln!("MCP Server error: {e}");
        std::process::exit(1);
    }
}

/// Handle the `daemon` subcommand.
fn handle_daemon(action: DaemonAction) {
    match action {
        DaemonAction::Start => {
            let config = DaemonConfig::default();
            let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
            if let Err(e) = rt.block_on(DaemonServer::start(config)) {
                eprintln!("Daemon error: {e}");
                std::process::exit(1);
            }
        }
        DaemonAction::Stop => {
            let config = DaemonConfig::default();
            let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
            let client = rt.block_on(daemon_client::DaemonClient::connect(Some(
                &config.socket_path,
            )));
            if client.is_daemon_mode() {
                match rt.block_on(client.shutdown()) {
                    Ok(()) => println!("Daemon shutdown requested"),
                    Err(e) => eprintln!("Failed to stop daemon: {e}"),
                }
            } else {
                println!("Daemon is not running");
            }
        }
        DaemonAction::Status => {
            let config = DaemonConfig::default();
            match DaemonServer::is_running(&config.pid_path) {
                Ok(true) => {
                    let pid = std::fs::read_to_string(&config.pid_path)
                        .unwrap_or_else(|_| "?".to_string());
                    println!("Daemon is running (PID: {})", pid.trim());
                }
                Ok(false) => println!("Daemon is not running"),
                Err(e) => eprintln!("Error checking daemon status: {e}"),
            }
        }
    }
}

/// Initialize a basic tracing subscriber.
fn tracing_subscriber_init() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init();
}
