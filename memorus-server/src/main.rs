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
    Stop {
        /// Path to memorus config file (TOML or YAML). When set, the daemon's
        /// configured `[daemon] ipc_path` is resolved so `stop` targets the
        /// same socket `start --config` bound — mirroring `start`.
        #[arg(long)]
        config: Option<String>,
    },
    /// Check daemon status.
    Status {
        /// Path to memorus config file (TOML or YAML). When set, the daemon's
        /// configured `[daemon] ipc_path` is resolved so `status` probes the
        /// same socket `start --config` bound — mirroring `start`.
        #[arg(long)]
        config: Option<String>,
    },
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
    // list restricts CORS to those origins. Fail-closed: a malformed origin
    // entry refuses to start (exit 2) rather than silently degrading the
    // allow-list to permissive — mirroring the auth-hardening guards above.
    let cors_origins: Option<Vec<String>> = match cors_origins {
        Some(raw) => match parse_cors_origins(&raw) {
            Ok(origins) => origins,
            Err(bad) => {
                eprintln!(
                    "Refusing to start: malformed CORS origin {bad:?} in --cors-origins. \
                     Each entry must be a valid HTTP Origin header value (e.g. \
                     'https://app.example.com'), or pass '*' for permissive CORS."
                );
                std::process::exit(2);
            }
        },
        None => None,
    };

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
        DaemonAction::Stop { config: config_path } => {
            // Resolve the configured ipc_path so `stop` targets the same socket
            // `start --config` bound. Without a config the default socket path
            // applies (unchanged behavior).
            let config = resolve_server_daemon_config(config_path);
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
        DaemonAction::Status { config: config_path } => {
            // Resolve the configured ipc_path so `status` probes the same socket
            // `start --config` bound. When a config selects a custom ipc_path,
            // liveness is determined by whether the daemon answers on that
            // socket; otherwise the default PID-file check applies.
            let has_config = config_path.is_some();
            let config = resolve_server_daemon_config(config_path);
            if has_config {
                let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
                let client = rt.block_on(daemon_client::DaemonClient::connect(Some(
                    &config.socket_path,
                )));
                if client.is_daemon_mode() {
                    println!("Daemon is running (socket: {})", config.socket_path);
                } else {
                    println!("Daemon is not running");
                }
            } else {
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
}

/// Resolve a server [`DaemonConfig`] from an optional memorus config path,
/// folding the configured `[daemon] ipc_path` into `socket_path` exactly as
/// `start` does. On a config load failure the process exits 1 (a malformed
/// config must not silently fall back to the default socket).
fn resolve_server_daemon_config(config_path: Option<String>) -> DaemonConfig {
    let base = DaemonConfig {
        memorus_config_path: config_path.map(PathBuf::from),
        ..DaemonConfig::default()
    };
    match DaemonServer::resolve_daemon_config(base) {
        Ok((resolved, _)) => resolved,
        Err(e) => {
            eprintln!("Failed to resolve daemon config: {e}");
            std::process::exit(1);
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

/// Parse and validate a comma-separated `--cors-origins` value, fail-closed.
///
/// Returns:
/// * `Ok(None)` — the caller passed `"*"` or nothing usable, keeping the
///   permissive default.
/// * `Ok(Some(list))` — a concrete, fully validated allow-list. Every entry is
///   guaranteed to parse as an HTTP Origin header value, so the REST layer
///   never has to silently drop a bad entry.
/// * `Err(bad)` — at least one non-empty entry is not a valid header value;
///   `bad` is the offending entry so the caller can refuse to start.
fn parse_cors_origins(raw: &str) -> Result<Option<Vec<String>>, String> {
    use memorus_server::rest::http::HeaderValue;

    let entries: Vec<&str> = raw
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();

    // Explicit "*" or an empty/whitespace-only list → permissive default.
    if entries.is_empty() || entries.contains(&"*") {
        return Ok(None);
    }

    let mut origins = Vec::with_capacity(entries.len());
    for entry in entries {
        // Fail-closed: a value the REST CORS layer could not turn into a header
        // is a misconfiguration, not something to drop silently.
        if HeaderValue::from_str(entry).is_err() {
            return Err(entry.to_string());
        }
        origins.push(entry.to_string());
    }
    Ok(Some(origins))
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
    use super::{is_loopback_bind, parse_cors_origins, resolve_server_daemon_config};

    #[test]
    fn cors_star_or_empty_is_permissive() {
        // Explicit "*" keeps the permissive default.
        assert_eq!(parse_cors_origins("*").unwrap(), None);
        // Whitespace-only / empty list is permissive too.
        assert_eq!(parse_cors_origins("").unwrap(), None);
        assert_eq!(parse_cors_origins("  ,  ").unwrap(), None);
        // "*" mixed into a list still collapses to permissive.
        assert_eq!(
            parse_cors_origins("https://app.example.com, *").unwrap(),
            None
        );
    }

    #[test]
    fn cors_valid_list_is_restricted() {
        let parsed = parse_cors_origins("https://a.example.com, https://b.example.com")
            .unwrap()
            .expect("a concrete allow-list");
        assert_eq!(
            parsed,
            vec![
                "https://a.example.com".to_string(),
                "https://b.example.com".to_string()
            ]
        );
    }

    #[test]
    fn cors_malformed_origin_is_rejected() {
        // A control character cannot appear in an HTTP header value, so this
        // entry must fail-closed (returned as the offending value) rather than
        // being silently dropped.
        let bad = "http://evil\u{0007}.com";
        let raw = format!("https://ok.example.com, {bad}");
        let err = parse_cors_origins(&raw).unwrap_err();
        assert_eq!(err, bad);
    }

    #[test]
    fn stop_status_resolve_configured_ipc_path() {
        use std::io::Write;

        // A config file that sets a custom [daemon] ipc_path must be honored by
        // the stop/status path resolver, exactly as `start` does.
        let toml = r#"
[daemon]
ipc_path = "/tmp/memorus-custom-stopstatus.sock"

[ace.retrieval]
semantic_weight = 0.25
recency_weight = 0.25
frequency_weight = 0.25
decay_weight = 0.25
"#;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("daemon.toml");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(toml.as_bytes()).unwrap();

        let resolved = resolve_server_daemon_config(Some(path.to_string_lossy().to_string()));
        assert_eq!(resolved.socket_path, "/tmp/memorus-custom-stopstatus.sock");
    }

    #[test]
    fn stop_status_no_config_keeps_default_ipc_path() {
        // Without a config the default socket path applies (unchanged behavior).
        let default_socket = super::DaemonConfig::default().socket_path;
        let resolved = resolve_server_daemon_config(None);
        assert_eq!(resolved.socket_path, default_socket);
    }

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
