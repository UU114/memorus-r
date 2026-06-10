//! memorus-server: Daemon process, REST API, and MCP Server for Memorus.

use std::path::PathBuf;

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

        /// Path to memorus config file (TOML or YAML). When set, the REST
        /// server uses the configured vector store (e.g. persistent sqlite).
        #[arg(long)]
        config: Option<String>,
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
    Start {
        /// Path to memorus config file (TOML or YAML). When set, the daemon
        /// builds its shared memory engine from the configured (possibly
        /// persistent sqlite) vector store so consolidate effects survive a
        /// daemon restart. Without it, the default in-memory engine is used.
        #[arg(long)]
        config: Option<String>,
    },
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
            cors_origins,
            config,
        } => {
            let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
            rt.block_on(handle_serve(port, bind, api_key, no_auth, cors_origins, config));
        }
        Commands::Mcp { config } => {
            let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
            rt.block_on(handle_mcp(config));
        }
    }
}

/// Handle the `serve` subcommand — start the REST API server.
async fn handle_serve(
    port: u16,
    bind: String,
    api_key: Option<String>,
    no_auth: bool,
    cors_origins: Option<String>,
    config_path: Option<String>,
) {
    // Resolve api_key: --no-auth overrides any provided key
    let effective_key = if no_auth { None } else { api_key };

    // Fail-closed auth defaults: running unauthenticated must be an explicit,
    // deliberate choice — never the silent fallback of "no key configured".
    if effective_key.is_none() && !no_auth {
        eprintln!(
            "Refusing to start without authentication. Provide --api-key, or pass \
             --no-auth to explicitly run an unauthenticated server (loopback only)."
        );
        std::process::exit(2);
    }

    // Even when --no-auth is explicit, never expose an unauthenticated server
    // beyond loopback: there is no TLS/auth to protect remote clients.
    if effective_key.is_none() && !is_loopback_bind(&bind) {
        eprintln!(
            "Refusing to bind an unauthenticated server to non-loopback address '{bind}'. \
             Configure --api-key to expose the server remotely."
        );
        std::process::exit(2);
    }

    if effective_key.is_none() {
        tracing::warn!("REST API server starting in NO-AUTH mode (loopback only) — all requests accepted without authentication");
    }

    // Parse the comma-separated CORS origins into a Vec. An explicit "*" (or an
    // empty/whitespace-only list) keeps the permissive default; any concrete
    // list restricts CORS to those origins.
    let cors_origins: Option<Vec<String>> = cors_origins.and_then(|raw| {
        let origins: Vec<String> = raw
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if origins.is_empty() || origins.iter().any(|o| o == "*") {
            // Permissive: caller passed "*" or nothing usable.
            None
        } else {
            Some(origins)
        }
    });

    // Initialize the memory engine. Load the config file when provided so the
    // configured (possibly persistent) vector store is used; otherwise fall
    // back to the default in-memory engine.
    let config = match config_path {
        Some(path) => match memorus_core::config::MemorusConfig::from_file(&path) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Failed to load config '{path}': {e}");
                std::process::exit(1);
            }
        },
        None => memorus_core::config::MemorusConfig::default(),
    };
    let memory = match memorus_server::memory_factory::build_memory_from_config(config).await {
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
        cors_origins,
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
        DaemonAction::Start { config: config_path } => {
            // Thread the optional config path into DaemonConfig so the daemon
            // builds a persistent store when one is configured. None keeps the
            // default in-memory behavior (backward safe).
            let config = DaemonConfig {
                memorus_config_path: config_path.map(PathBuf::from),
                ..DaemonConfig::default()
            };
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

/// Return true if `bind` is a loopback host (safe to serve unauthenticated).
///
/// Wildcard addresses (`0.0.0.0`, `::`) and unknown/unresolvable hosts are
/// treated as non-loopback so the unauthenticated guard fails closed.
fn is_loopback_bind(bind: &str) -> bool {
    let host = bind.trim();
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match host.parse::<std::net::IpAddr>() {
        Ok(ip) => ip.is_loopback(),
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::is_loopback_bind;

    #[test]
    fn loopback_addresses_are_recognized() {
        assert!(is_loopback_bind("127.0.0.1"));
        assert!(is_loopback_bind("::1"));
        assert!(is_loopback_bind("localhost"));
        assert!(is_loopback_bind("LOCALHOST"));
        assert!(is_loopback_bind(" 127.0.0.1 "));
    }

    #[test]
    fn exposed_and_unknown_addresses_are_not_loopback() {
        // Wildcard binds expose the server — must fail closed.
        assert!(!is_loopback_bind("0.0.0.0"));
        assert!(!is_loopback_bind("::"));
        // Concrete LAN/public addresses.
        assert!(!is_loopback_bind("192.168.1.10"));
        assert!(!is_loopback_bind("10.0.0.5"));
        // Unresolvable / unexpected hosts default to non-loopback.
        assert!(!is_loopback_bind("example.com"));
        assert!(!is_loopback_bind(""));
    }
}
