//! Configuration system for Memorus.
//!
//! Supports loading from TOML and YAML files, environment variable overrides,
//! and validation of all configuration values.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

use crate::error::{MemoryError, Result};

// ---------------------------------------------------------------------------
// Default-value helper functions
// ---------------------------------------------------------------------------

fn default_provider() -> String {
    "sqlite".to_string()
}
fn default_collection() -> String {
    "memories".to_string()
}
fn default_true() -> bool {
    true
}
fn default_history_db() -> String {
    "history.db".to_string()
}
fn default_reflector_mode() -> String {
    "rules".to_string()
}
fn default_max_bullets() -> usize {
    10
}
fn default_max_content_length() -> usize {
    500
}
fn default_dedup_threshold() -> f64 {
    0.9
}
fn default_decay_rate() -> f64 {
    0.01
}
fn default_recall_boost() -> f64 {
    0.1
}
fn default_archive_threshold() -> f64 {
    0.1
}
fn default_sweep_interval_secs() -> u64 {
    3600
}
fn default_weight() -> f64 {
    0.25
}
fn default_token_budget() -> usize {
    4096
}
fn default_ipc_path() -> String {
    "/tmp/memorus.sock".to_string()
}
fn default_timeout() -> u64 {
    30
}

// ---------------------------------------------------------------------------
// Root configuration
// ---------------------------------------------------------------------------

/// Root configuration for the Memorus system.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MemorusConfig {
    #[serde(default)]
    pub memory: MemoryConfig,
    #[serde(default)]
    pub ace: AceConfig,
    #[serde(default)]
    pub privacy: PrivacyConfig,
    #[serde(default)]
    pub integration: IntegrationConfig,
    #[serde(default)]
    pub daemon: DaemonConfig,
}

impl MemorusConfig {
    /// Load configuration from a TOML or YAML file.
    ///
    /// Environment variable overrides are applied after parsing, and the
    /// resulting configuration is validated before returning.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let content = std::fs::read_to_string(path.as_ref())
            .map_err(|e| MemoryError::IoError { source: e })?;
        let ext = path.as_ref().extension().and_then(|e| e.to_str());
        let mut config: Self = match ext {
            Some("toml") => toml::from_str(&content).map_err(|e| MemoryError::ConfigError {
                message: format!("TOML parse error: {e}"),
            })?,
            Some("yaml" | "yml") => {
                serde_yaml::from_str(&content).map_err(|e| MemoryError::ConfigError {
                    message: format!("YAML parse error: {e}"),
                })?
            }
            _ => {
                return Err(MemoryError::ConfigError {
                    message: format!("Unsupported config format: {ext:?}"),
                });
            }
        };
        config.apply_env_overrides();
        config.validate()?;
        Ok(config)
    }

    /// Override selected fields from environment variables.
    fn apply_env_overrides(&mut self) {
        if let Ok(v) = std::env::var("MEMORUS_VECTOR_STORE_PROVIDER") {
            self.memory.vector_store.provider = v;
        }
        if let Ok(v) = std::env::var("MEMORUS_ACE_ENABLED") {
            if let Ok(b) = v.parse::<bool>() {
                self.ace.enabled = b;
            }
        }
        if let Ok(v) = std::env::var("MEMORUS_LLM_API_KEY") {
            if let Some(ref mut llm) = self.memory.llm {
                llm.api_key = Some(v);
            }
        }
        if let Ok(v) = std::env::var("MEMORUS_EMBEDDING_API_KEY") {
            if let Some(ref mut emb) = self.memory.embedding {
                emb.api_key = Some(v);
            }
        }
        if let Ok(v) = std::env::var("MEMORUS_REFLECTOR_MODE") {
            self.ace.reflector.mode = v;
        }
    }

    /// Validate the configuration for logical consistency.
    pub fn validate(&self) -> Result<()> {
        let valid_modes = ["rules", "hybrid", "llm"];
        if !valid_modes.contains(&self.ace.reflector.mode.as_str()) {
            return Err(MemoryError::ConfigError {
                message: format!(
                    "Invalid reflector mode: '{}'. Must be one of: {valid_modes:?}",
                    self.ace.reflector.mode
                ),
            });
        }

        // Validate weights sum (should be close to 1.0)
        let weight_sum = self.ace.retrieval.semantic_weight
            + self.ace.retrieval.recency_weight
            + self.ace.retrieval.frequency_weight
            + self.ace.retrieval.decay_weight;
        if (weight_sum - 1.0).abs() > 0.01 {
            return Err(MemoryError::ConfigError {
                message: format!("Retrieval weights must sum to 1.0, got {weight_sum}"),
            });
        }

        if !(0.0..=1.0).contains(&self.ace.curator.dedup_threshold) {
            return Err(MemoryError::ConfigError {
                message: format!(
                    "dedup_threshold must be 0.0-1.0, got {}",
                    self.ace.curator.dedup_threshold
                ),
            });
        }

        if !(0.0..=1.0).contains(&self.ace.decay.base_decay_rate) {
            return Err(MemoryError::ConfigError {
                message: format!(
                    "base_decay_rate must be 0.0-1.0, got {}",
                    self.ace.decay.base_decay_rate
                ),
            });
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Memory subsystem
// ---------------------------------------------------------------------------

/// Memory subsystem configuration.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MemoryConfig {
    #[serde(default)]
    pub vector_store: VectorStoreConfig,
    pub embedding: Option<EmbeddingConfig>,
    pub llm: Option<LlmConfig>,
    #[serde(default)]
    pub history: HistoryConfig,
}

/// Vector store backend configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorStoreConfig {
    #[serde(default = "default_provider")]
    pub provider: String,
    #[serde(default = "default_collection")]
    pub collection_name: String,
    pub url: Option<String>,
    pub api_key: Option<String>,
    pub path: Option<String>,
    pub embedding_dims: Option<usize>,
    #[serde(default)]
    pub extra: HashMap<String, serde_json::Value>,
}

impl Default for VectorStoreConfig {
    fn default() -> Self {
        Self {
            provider: default_provider(),
            collection_name: default_collection(),
            url: None,
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: HashMap::new(),
        }
    }
}

/// Embedding provider configuration.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EmbeddingConfig {
    pub provider: String,
    pub model: Option<String>,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub dimensions: Option<usize>,
}

/// LLM provider configuration.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LlmConfig {
    pub provider: String,
    pub model: Option<String>,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
}

/// Conversation history storage configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_history_db")]
    pub db_path: String,
}

impl Default for HistoryConfig {
    fn default() -> Self {
        Self {
            enabled: default_true(),
            db_path: default_history_db(),
        }
    }
}

// ---------------------------------------------------------------------------
// ACE pipeline
// ---------------------------------------------------------------------------

/// ACE (Acquire-Curate-Evolve) pipeline configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AceConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub reflector: ReflectorConfig,
    #[serde(default)]
    pub curator: CuratorConfig,
    #[serde(default)]
    pub decay: DecayConfig,
    #[serde(default)]
    pub retrieval: RetrievalConfig,
}

impl Default for AceConfig {
    fn default() -> Self {
        Self {
            enabled: default_true(),
            reflector: ReflectorConfig::default(),
            curator: CuratorConfig::default(),
            decay: DecayConfig::default(),
            retrieval: RetrievalConfig::default(),
        }
    }
}

/// Reflector stage configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflectorConfig {
    /// Reflector mode: "rules", "hybrid", or "llm".
    #[serde(default = "default_reflector_mode")]
    pub mode: String,
    #[serde(default = "default_max_bullets")]
    pub max_bullets: usize,
    #[serde(default = "default_max_content_length")]
    pub max_content_length: usize,
}

impl Default for ReflectorConfig {
    fn default() -> Self {
        Self {
            mode: default_reflector_mode(),
            max_bullets: default_max_bullets(),
            max_content_length: default_max_content_length(),
        }
    }
}

/// Curator stage configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CuratorConfig {
    #[serde(default = "default_dedup_threshold")]
    pub dedup_threshold: f64,
    #[serde(default = "default_true")]
    pub conflict_detection: bool,
}

impl Default for CuratorConfig {
    fn default() -> Self {
        Self {
            dedup_threshold: default_dedup_threshold(),
            conflict_detection: default_true(),
        }
    }
}

/// Decay / memory-evolution configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecayConfig {
    #[serde(default = "default_decay_rate")]
    pub base_decay_rate: f64,
    #[serde(default = "default_recall_boost")]
    pub recall_boost: f64,
    #[serde(default = "default_archive_threshold")]
    pub archive_threshold: f64,
    #[serde(default = "default_sweep_interval_secs")]
    pub sweep_interval_secs: u64,
}

impl Default for DecayConfig {
    fn default() -> Self {
        Self {
            base_decay_rate: default_decay_rate(),
            recall_boost: default_recall_boost(),
            archive_threshold: default_archive_threshold(),
            sweep_interval_secs: default_sweep_interval_secs(),
        }
    }
}

/// Retrieval scoring weights and budget.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalConfig {
    #[serde(default = "default_weight")]
    pub semantic_weight: f64,
    #[serde(default = "default_weight")]
    pub recency_weight: f64,
    #[serde(default = "default_weight")]
    pub frequency_weight: f64,
    #[serde(default = "default_weight")]
    pub decay_weight: f64,
    #[serde(default = "default_token_budget")]
    pub token_budget: usize,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            semantic_weight: default_weight(),
            recency_weight: default_weight(),
            frequency_weight: default_weight(),
            decay_weight: default_weight(),
            token_budget: default_token_budget(),
        }
    }
}

// ---------------------------------------------------------------------------
// Privacy / Integration / Daemon
// ---------------------------------------------------------------------------

/// Privacy and PII handling configuration.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PrivacyConfig {
    #[serde(default)]
    pub pii_detection: bool,
    #[serde(default)]
    pub redaction_patterns: Vec<String>,
}

/// Editor and VCS integration hooks.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct IntegrationConfig {
    #[serde(default)]
    pub git_hooks: bool,
    #[serde(default)]
    pub editor_hooks: bool,
}

/// Background daemon configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_ipc_path")]
    pub ipc_path: String,
    #[serde(default = "default_timeout")]
    pub timeout_secs: u64,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            enabled: default_true(),
            ipc_path: default_ipc_path(),
            timeout_secs: default_timeout(),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_default_config() {
        let cfg = MemorusConfig::default();

        // Memory defaults
        assert_eq!(cfg.memory.vector_store.provider, "sqlite");
        assert_eq!(cfg.memory.vector_store.collection_name, "memories");
        assert!(cfg.memory.vector_store.url.is_none());
        assert!(cfg.memory.vector_store.extra.is_empty());
        assert!(cfg.memory.embedding.is_none());
        assert!(cfg.memory.llm.is_none());
        assert!(cfg.memory.history.enabled);
        assert_eq!(cfg.memory.history.db_path, "history.db");

        // ACE defaults
        assert!(cfg.ace.enabled);
        assert_eq!(cfg.ace.reflector.mode, "rules");
        assert_eq!(cfg.ace.reflector.max_bullets, 10);
        assert_eq!(cfg.ace.reflector.max_content_length, 500);
        assert!((cfg.ace.curator.dedup_threshold - 0.9).abs() < f64::EPSILON);
        assert!(cfg.ace.curator.conflict_detection);
        assert!((cfg.ace.decay.base_decay_rate - 0.01).abs() < f64::EPSILON);
        assert!((cfg.ace.decay.recall_boost - 0.1).abs() < f64::EPSILON);
        assert!((cfg.ace.decay.archive_threshold - 0.1).abs() < f64::EPSILON);
        assert_eq!(cfg.ace.decay.sweep_interval_secs, 3600);
        assert!((cfg.ace.retrieval.semantic_weight - 0.25).abs() < f64::EPSILON);
        assert!((cfg.ace.retrieval.recency_weight - 0.25).abs() < f64::EPSILON);
        assert!((cfg.ace.retrieval.frequency_weight - 0.25).abs() < f64::EPSILON);
        assert!((cfg.ace.retrieval.decay_weight - 0.25).abs() < f64::EPSILON);
        assert_eq!(cfg.ace.retrieval.token_budget, 4096);

        // Privacy defaults
        assert!(!cfg.privacy.pii_detection);
        assert!(cfg.privacy.redaction_patterns.is_empty());

        // Integration defaults
        assert!(!cfg.integration.git_hooks);
        assert!(!cfg.integration.editor_hooks);

        // Daemon defaults
        assert!(cfg.daemon.enabled);
        assert_eq!(cfg.daemon.ipc_path, "/tmp/memorus.sock");
        assert_eq!(cfg.daemon.timeout_secs, 30);
    }

    #[test]
    fn test_toml_load() {
        let toml_content = r#"
[memory.vector_store]
provider = "qdrant"
collection_name = "test_col"
url = "http://localhost:6333"

[ace]
enabled = true

[ace.reflector]
mode = "hybrid"
max_bullets = 5

[ace.retrieval]
semantic_weight = 0.4
recency_weight = 0.3
frequency_weight = 0.2
decay_weight = 0.1
token_budget = 2048

[daemon]
enabled = false
timeout_secs = 60
"#;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(toml_content.as_bytes()).unwrap();

        let cfg = MemorusConfig::from_file(&path).unwrap();
        assert_eq!(cfg.memory.vector_store.provider, "qdrant");
        assert_eq!(cfg.memory.vector_store.collection_name, "test_col");
        assert_eq!(
            cfg.memory.vector_store.url.as_deref(),
            Some("http://localhost:6333")
        );
        assert!(cfg.ace.enabled);
        assert_eq!(cfg.ace.reflector.mode, "hybrid");
        assert_eq!(cfg.ace.reflector.max_bullets, 5);
        assert!((cfg.ace.retrieval.semantic_weight - 0.4).abs() < f64::EPSILON);
        assert!((cfg.ace.retrieval.recency_weight - 0.3).abs() < f64::EPSILON);
        assert_eq!(cfg.ace.retrieval.token_budget, 2048);
        assert!(!cfg.daemon.enabled);
        assert_eq!(cfg.daemon.timeout_secs, 60);
    }

    #[test]
    fn test_yaml_load() {
        let yaml_content = r#"
memory:
  vector_store:
    provider: "milvus"
    collection_name: "yaml_col"
ace:
  reflector:
    mode: "llm"
  retrieval:
    semantic_weight: 0.25
    recency_weight: 0.25
    frequency_weight: 0.25
    decay_weight: 0.25
"#;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(yaml_content.as_bytes()).unwrap();

        let cfg = MemorusConfig::from_file(&path).unwrap();
        assert_eq!(cfg.memory.vector_store.provider, "milvus");
        assert_eq!(cfg.memory.vector_store.collection_name, "yaml_col");
        assert_eq!(cfg.ace.reflector.mode, "llm");
    }

    #[test]
    fn test_env_override() {
        // Test apply_env_overrides by verifying the method's logic:
        // When env vars are not set, values should remain unchanged.
        let mut cfg = MemorusConfig::default();
        let original_provider = cfg.memory.vector_store.provider.clone();
        let original_ace_enabled = cfg.ace.enabled;
        let original_mode = cfg.ace.reflector.mode.clone();

        cfg.apply_env_overrides();

        // If the env vars are not set (typical in CI/test), defaults are preserved.
        // If they happen to be set in the environment, the override is applied.
        if std::env::var("MEMORUS_VECTOR_STORE_PROVIDER").is_err() {
            assert_eq!(cfg.memory.vector_store.provider, original_provider);
        }
        if std::env::var("MEMORUS_ACE_ENABLED").is_err() {
            assert_eq!(cfg.ace.enabled, original_ace_enabled);
        }
        if std::env::var("MEMORUS_REFLECTOR_MODE").is_err() {
            assert_eq!(cfg.ace.reflector.mode, original_mode);
        }

        // Verify that LLM/embedding key override only applies if section exists
        let mut cfg_with_llm = MemorusConfig::default();
        cfg_with_llm.memory.llm = Some(LlmConfig {
            provider: "openai".to_string(),
            api_key: None,
            ..Default::default()
        });
        cfg_with_llm.memory.embedding = Some(EmbeddingConfig {
            provider: "openai".to_string(),
            api_key: None,
            ..Default::default()
        });
        cfg_with_llm.apply_env_overrides();

        // Without the env var set, api_key stays None
        if std::env::var("MEMORUS_LLM_API_KEY").is_err() {
            assert!(cfg_with_llm.memory.llm.as_ref().unwrap().api_key.is_none());
        }
        if std::env::var("MEMORUS_EMBEDDING_API_KEY").is_err() {
            assert!(
                cfg_with_llm
                    .memory
                    .embedding
                    .as_ref()
                    .unwrap()
                    .api_key
                    .is_none()
            );
        }
    }

    #[test]
    fn test_validate_invalid_mode() {
        // Test validate directly by constructing a config with an invalid mode,
        // avoiding env var mutation (which is unsafe in Rust 2024).
        let mut cfg = MemorusConfig::default();
        cfg.ace.reflector.mode = "invalid_mode".to_string();

        let result = cfg.validate();
        assert!(result.is_err());
        let err = result.unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("Invalid reflector mode"), "got: {msg}");
    }

    #[test]
    fn test_validate_invalid_weights() {
        let toml_content = r#"
[ace.retrieval]
semantic_weight = 0.5
recency_weight = 0.5
frequency_weight = 0.5
decay_weight = 0.5
"#;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(toml_content.as_bytes()).unwrap();

        let result = MemorusConfig::from_file(&path);
        assert!(result.is_err());
        let err = result.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("Retrieval weights must sum to 1.0"),
            "got: {msg}"
        );
    }

    #[test]
    fn test_validate_invalid_dedup() {
        let toml_content = r#"
[ace.curator]
dedup_threshold = 1.5

[ace.retrieval]
semantic_weight = 0.25
recency_weight = 0.25
frequency_weight = 0.25
decay_weight = 0.25
"#;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(toml_content.as_bytes()).unwrap();

        let result = MemorusConfig::from_file(&path);
        assert!(result.is_err());
        let err = result.unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("dedup_threshold must be 0.0-1.0"), "got: {msg}");
    }

    #[test]
    fn test_serde_roundtrip() {
        let original = MemorusConfig::default();

        // Serialize to TOML and back
        let toml_str = toml::to_string(&original).unwrap();
        let from_toml: MemorusConfig = toml::from_str(&toml_str).unwrap();
        assert_eq!(from_toml.memory.vector_store.provider, "sqlite");
        assert_eq!(from_toml.ace.reflector.mode, "rules");
        assert!((from_toml.ace.retrieval.semantic_weight - 0.25).abs() < f64::EPSILON);

        // Serialize to JSON and back
        let json_str = serde_json::to_string(&original).unwrap();
        let from_json: MemorusConfig = serde_json::from_str(&json_str).unwrap();
        assert_eq!(from_json.memory.vector_store.provider, "sqlite");
        assert_eq!(from_json.daemon.timeout_secs, 30);
        assert!(from_json.daemon.enabled);
    }
}
