//! CLI configuration loading with fallback chain.

use std::path::{Path, PathBuf};

use memorus_core::config::MemorusConfig;

use crate::Cli;

/// Default config file name in current directory.
const LOCAL_CONFIG: &str = "memorus.toml";

/// Default config directory name in user home.
const HOME_CONFIG_DIR: &str = ".memorus-r";

/// Default config file name in home config directory.
const HOME_CONFIG_FILE: &str = "config.toml";

/// Load configuration with fallback chain:
/// 1. CLI `--config` flag (explicit path)
/// 2. `./memorus.toml` (current directory)
/// 3. `~/.memorus-r/config.toml` (user home)
/// 4. Default configuration
pub fn load_config(cli: &Cli) -> anyhow::Result<MemorusConfig> {
    let mut config = load_base_config(cli)?;

    // Honour the global `--db` flag: it overrides the configured vector-store
    // path so users can point any command at an explicit database file. The
    // flag implies an on-disk sqlite store, so we also normalise the provider
    // when it would otherwise be transient (mock / unset).
    if let Some(ref db) = cli.db {
        let db_str = db.to_string_lossy().to_string();
        if config.memory.vector_store.provider == "mock"
            || config.memory.vector_store.provider.is_empty()
        {
            config.memory.vector_store.provider = "sqlite".to_string();
        }
        config.memory.vector_store.path = Some(db_str);
    }

    Ok(config)
}

/// Load the base configuration via the file fallback chain (without applying
/// CLI overrides such as `--db`).
fn load_base_config(cli: &Cli) -> anyhow::Result<MemorusConfig> {
    // 1. Explicit --config flag
    if let Some(ref path) = cli.config {
        return MemorusConfig::from_file(path).map_err(|e| anyhow::anyhow!("{e}"));
    }

    // 2. Local memorus.toml
    let local_path = Path::new(LOCAL_CONFIG);
    if local_path.exists() {
        return MemorusConfig::from_file(local_path).map_err(|e| anyhow::anyhow!("{e}"));
    }

    // 3. Home directory config
    if let Some(home) = home_dir() {
        let home_config = home.join(HOME_CONFIG_DIR).join(HOME_CONFIG_FILE);
        if home_config.exists() {
            return MemorusConfig::from_file(&home_config).map_err(|e| anyhow::anyhow!("{e}"));
        }
    }

    // 4. Default
    Ok(MemorusConfig::default())
}

/// Get the user's home directory in a cross-platform way.
fn home_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::var("USERPROFILE").ok().map(PathBuf::from)
    }
    #[cfg(not(target_os = "windows"))]
    {
        std::env::var("HOME").ok().map(PathBuf::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_config_default() {
        let cli = Cli {
            command: crate::Commands::Status,
            config: None,
            db: None,
            verbose: false,
            quiet: false,
            no_color: false,
        };
        // Should fall through to default without error
        let config = load_config(&cli).unwrap();
        assert_eq!(config.memory.vector_store.provider, "sqlite");
    }

    #[test]
    fn test_load_config_explicit_missing() {
        let cli = Cli {
            command: crate::Commands::Status,
            config: Some(PathBuf::from("/nonexistent/path/config.toml")),
            db: None,
            verbose: false,
            quiet: false,
            no_color: false,
        };
        // Should fail because the file does not exist
        assert!(load_config(&cli).is_err());
    }

    #[test]
    fn test_home_dir_returns_some() {
        // On any normal system, home_dir should return Some
        let home = home_dir();
        assert!(home.is_some());
    }
}
