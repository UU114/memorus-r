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
    /// IdleOrchestrator / Consolidate pipeline (STORY-R094).
    #[serde(default)]
    pub consolidate: ConsolidateConfig,
    /// TopicPage aggregation layer (STORY-R097).
    #[serde(default)]
    pub topics: TopicsConfig,
    /// Memory Trust / Verification Layer (STORY-R099).
    #[serde(default)]
    pub verification: VerificationConfig,
}

impl Default for AceConfig {
    fn default() -> Self {
        Self {
            enabled: default_true(),
            reflector: ReflectorConfig::default(),
            curator: CuratorConfig::default(),
            decay: DecayConfig::default(),
            retrieval: RetrievalConfig::default(),
            consolidate: ConsolidateConfig::default(),
            topics: TopicsConfig::default(),
            verification: VerificationConfig::default(),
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
    /// Delayed batch-distillation settings (STORY-R095).
    #[serde(default)]
    pub batch: ReflectorBatchConfig,
}

impl Default for ReflectorConfig {
    fn default() -> Self {
        Self {
            mode: default_reflector_mode(),
            max_bullets: default_max_bullets(),
            max_content_length: default_max_content_length(),
            batch: ReflectorBatchConfig::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Reflector batch config (STORY-R095)
// ---------------------------------------------------------------------------

fn default_batch_inbox_path() -> String {
    ".ace/inbox.jsonl".to_string()
}
fn default_batch_min_turns() -> usize {
    10
}
fn default_batch_max_age_seconds() -> u64 {
    4 * 3600
}
fn default_min_batch_size() -> usize {
    10
}
fn default_max_batch_size() -> usize {
    50
}
fn default_prompt_token_budget() -> usize {
    8000
}
fn default_consumed_retention_seconds() -> u64 {
    7 * 24 * 3600
}
fn default_max_batch_retries() -> u32 {
    3
}
fn default_provisional_score_factor() -> f64 {
    0.5
}

/// Configuration for delayed batch distillation.
///
/// Mirrors the Python `ReflectorBatchConfig`. Defaults keep the batching
/// feature disabled so that existing callers remain byte-identical.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflectorBatchConfig {
    #[serde(default)]
    pub batch_enabled: bool,
    #[serde(default = "default_batch_inbox_path")]
    pub inbox_path: String,
    #[serde(default = "default_batch_min_turns")]
    pub batch_min_turns: usize,
    #[serde(default = "default_batch_max_age_seconds")]
    pub batch_max_age_seconds: u64,
    #[serde(default = "default_min_batch_size")]
    pub min_batch_size: usize,
    #[serde(default = "default_max_batch_size")]
    pub max_batch_size: usize,
    #[serde(default = "default_prompt_token_budget")]
    pub prompt_token_budget: usize,
    #[serde(default = "default_consumed_retention_seconds")]
    pub consumed_retention_seconds: u64,
    #[serde(default = "default_max_batch_retries")]
    pub max_batch_retries: u32,
    #[serde(default = "default_provisional_score_factor")]
    pub provisional_score_factor: f64,
}

impl Default for ReflectorBatchConfig {
    fn default() -> Self {
        Self {
            batch_enabled: false,
            inbox_path: default_batch_inbox_path(),
            batch_min_turns: default_batch_min_turns(),
            batch_max_age_seconds: default_batch_max_age_seconds(),
            min_batch_size: default_min_batch_size(),
            max_batch_size: default_max_batch_size(),
            prompt_token_budget: default_prompt_token_budget(),
            consumed_retention_seconds: default_consumed_retention_seconds(),
            max_batch_retries: default_max_batch_retries(),
            provisional_score_factor: default_provisional_score_factor(),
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

// ---------------------------------------------------------------------------
// Consolidate configuration (STORY-R094)
// ---------------------------------------------------------------------------

fn default_consolidate_check_interval() -> u64 {
    600
}
fn default_consolidate_min_idle() -> u64 {
    180
}
fn default_consolidate_min_gap() -> u64 {
    1800
}
fn default_consolidate_max_per_pass() -> usize {
    5000
}
fn default_consolidate_log_path() -> String {
    ".ace/log.md".to_string()
}
fn default_consolidate_review_queue_path() -> String {
    ".ace/review_queue.jsonl".to_string()
}
fn default_auto_supersede_min_confidence() -> f64 {
    0.85
}
fn default_review_queue_min_confidence() -> f64 {
    0.50
}

/// Three-tier conflict triage thresholds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidateConflictConfig {
    #[serde(default = "default_auto_supersede_min_confidence")]
    pub auto_supersede_min_confidence: f64,
    #[serde(default = "default_review_queue_min_confidence")]
    pub review_queue_min_confidence: f64,
}

impl Default for ConsolidateConflictConfig {
    fn default() -> Self {
        Self {
            auto_supersede_min_confidence: default_auto_supersede_min_confidence(),
            review_queue_min_confidence: default_review_queue_min_confidence(),
        }
    }
}

/// IdleOrchestrator + Consolidate Executor configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidateConfig {
    #[serde(default = "default_consolidate_check_interval")]
    pub check_interval_secs: u64,
    #[serde(default = "default_consolidate_min_idle")]
    pub min_idle_secs: u64,
    #[serde(default = "default_consolidate_min_gap")]
    pub min_gap_secs: u64,
    #[serde(default = "default_consolidate_max_per_pass")]
    pub max_per_pass: usize,
    #[serde(default = "default_consolidate_log_path")]
    pub log_path: String,
    #[serde(default = "default_consolidate_review_queue_path")]
    pub review_queue_path: String,
    #[serde(default)]
    pub conflict: ConsolidateConflictConfig,
}

impl Default for ConsolidateConfig {
    fn default() -> Self {
        Self {
            check_interval_secs: default_consolidate_check_interval(),
            min_idle_secs: default_consolidate_min_idle(),
            min_gap_secs: default_consolidate_min_gap(),
            max_per_pass: default_consolidate_max_per_pass(),
            log_path: default_consolidate_log_path(),
            review_queue_path: default_consolidate_review_queue_path(),
            conflict: ConsolidateConflictConfig::default(),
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
    /// Generator graph-aware expansion (STORY-R096).
    #[serde(default)]
    pub graph_expansion: GraphExpansionConfig,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            semantic_weight: default_weight(),
            recency_weight: default_weight(),
            frequency_weight: default_weight(),
            decay_weight: default_weight(),
            token_budget: default_token_budget(),
            graph_expansion: GraphExpansionConfig::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Graph expansion configuration (STORY-R096)
// ---------------------------------------------------------------------------

fn default_graph_expansion_enabled() -> bool {
    true
}
fn default_graph_expand_hops() -> u8 {
    1
}
fn default_graph_k_expand() -> usize {
    5
}
fn default_graph_score_weight() -> f64 {
    0.3
}
fn default_graph_co_recall_delta() -> f64 {
    0.1
}
fn default_graph_co_recall_max() -> f64 {
    1.0
}
fn default_graph_monthly_decay() -> f64 {
    0.95
}

/// Generator graph-aware retrieval expansion (R096).
///
/// When `enabled` is `false`, the Generator is byte-identical to its
/// pre-R096 behavior.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphExpansionConfig {
    #[serde(default = "default_graph_expansion_enabled")]
    pub enabled: bool,
    #[serde(default = "default_graph_expand_hops")]
    pub expand_hops: u8,
    #[serde(default = "default_graph_k_expand")]
    pub k_expand: usize,
    #[serde(default = "default_graph_score_weight")]
    pub graph_score_weight: f64,
    #[serde(default = "default_graph_co_recall_delta")]
    pub co_recall_delta: f64,
    #[serde(default = "default_graph_co_recall_max")]
    pub co_recall_max_weight: f64,
    /// Consumed by R094's IdleOrchestrator; Generator never schedules decay.
    #[serde(default = "default_graph_monthly_decay")]
    pub monthly_decay_factor: f64,
}

impl Default for GraphExpansionConfig {
    fn default() -> Self {
        Self {
            enabled: default_graph_expansion_enabled(),
            expand_hops: default_graph_expand_hops(),
            k_expand: default_graph_k_expand(),
            graph_score_weight: default_graph_score_weight(),
            co_recall_delta: default_graph_co_recall_delta(),
            co_recall_max_weight: default_graph_co_recall_max(),
            monthly_decay_factor: default_graph_monthly_decay(),
        }
    }
}

// ---------------------------------------------------------------------------
// TopicsConfig (STORY-R097)
// ---------------------------------------------------------------------------

fn default_topics_enabled() -> bool {
    false
}
fn default_topics_min_cluster_size() -> usize {
    3
}
fn default_topics_similarity_threshold() -> f64 {
    0.6
}
fn default_topics_summary_tokens() -> usize {
    800
}
fn default_topics_drift_threshold() -> f64 {
    0.20
}
fn default_topics_match_threshold() -> f64 {
    0.65
}
fn default_topics_llm_model() -> String {
    "gpt-4o-mini".into()
}
fn default_topics_sqlite_path() -> String {
    ".ace/topics.db".into()
}
fn default_topics_pages_dir() -> String {
    ".ace/pages".into()
}
fn default_topics_page_score_weight() -> f64 {
    0.7
}
fn default_topics_backing_score_weight() -> f64 {
    0.3
}

/// TopicPage aggregation layer configuration.
///
/// Opt-in — defaults keep the Generator byte-identical to its pre-R097
/// behaviour. Mirrors `memorus.core.config.TopicsConfig`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopicsConfig {
    #[serde(default = "default_topics_enabled")]
    pub enabled: bool,
    #[serde(default = "default_topics_min_cluster_size")]
    pub min_cluster_size: usize,
    #[serde(default = "default_topics_similarity_threshold")]
    pub similarity_edge_threshold: f64,
    #[serde(default = "default_topics_summary_tokens")]
    pub page_summary_max_tokens: usize,
    #[serde(default = "default_topics_drift_threshold")]
    pub page_regen_drift_threshold: f64,
    #[serde(default = "default_topics_match_threshold")]
    pub topic_match_threshold: f64,
    #[serde(default = "default_topics_llm_model")]
    pub llm_model: String,
    #[serde(default = "default_topics_sqlite_path")]
    pub sqlite_path: String,
    #[serde(default = "default_topics_pages_dir")]
    pub pages_dir: String,
    #[serde(default = "default_topics_page_score_weight")]
    pub page_score_weight: f64,
    #[serde(default = "default_topics_backing_score_weight")]
    pub backing_score_weight: f64,
}

impl Default for TopicsConfig {
    fn default() -> Self {
        Self {
            enabled: default_topics_enabled(),
            min_cluster_size: default_topics_min_cluster_size(),
            similarity_edge_threshold: default_topics_similarity_threshold(),
            page_summary_max_tokens: default_topics_summary_tokens(),
            page_regen_drift_threshold: default_topics_drift_threshold(),
            topic_match_threshold: default_topics_match_threshold(),
            llm_model: default_topics_llm_model(),
            sqlite_path: default_topics_sqlite_path(),
            pages_dir: default_topics_pages_dir(),
            page_score_weight: default_topics_page_score_weight(),
            backing_score_weight: default_topics_backing_score_weight(),
        }
    }
}

// ---------------------------------------------------------------------------
// VerificationConfig (STORY-R099)
// ---------------------------------------------------------------------------

fn default_verification_enabled() -> bool {
    true
}
fn default_verification_ttl_seconds() -> u64 {
    60
}
fn default_verified_trust_score() -> f32 {
    1.0
}
fn default_stale_trust_score() -> f32 {
    0.3
}
fn default_unverifiable_trust_score() -> f32 {
    0.7
}

/// How a Bullet flagged ``stale`` should be treated by the retrieval pipeline.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum VerificationPolicy {
    /// Keep the Bullet but attach a staleness warning (default).
    #[default]
    Flag,
    /// Lower the Bullet's effective rank.
    Demote,
    /// Drop the Bullet from the result set entirely.
    Drop,
}

/// Memory Trust / Verification Layer configuration.
///
/// Governs the FileSystemVerifier (STORY-R101) and the retrieval-time
/// verification policy (STORY-R102/R103). This Story ships only the data
/// shape — engines plug in later.
///
/// Mirrors `memorus.core.config.VerificationConfig` on the Python side.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VerificationConfig {
    /// Master switch; when `false` the verifier never runs.
    #[serde(default = "default_verification_enabled")]
    pub enabled: bool,
    /// Cache lifetime for a single bullet's verification result before
    /// re-checking against the filesystem.
    #[serde(default = "default_verification_ttl_seconds")]
    pub ttl_seconds: u64,
    /// Root directory that `Anchor.file_path` is relative to. `None` lets
    /// the engine resolve from the workspace.
    #[serde(default)]
    pub project_root: Option<String>,
    /// Trust multiplier for ``VerifiedStatus::Verified``.
    #[serde(default = "default_verified_trust_score")]
    pub verified_trust_score: f32,
    /// Trust multiplier for ``VerifiedStatus::Stale``.
    #[serde(default = "default_stale_trust_score")]
    pub stale_trust_score: f32,
    /// Trust multiplier for ``VerifiedStatus::Unverifiable``.
    #[serde(default = "default_unverifiable_trust_score")]
    pub unverifiable_trust_score: f32,
    /// How to handle a ``stale`` Bullet during retrieval.
    #[serde(default)]
    pub policy: VerificationPolicy,
}

impl Default for VerificationConfig {
    fn default() -> Self {
        Self {
            enabled: default_verification_enabled(),
            ttl_seconds: default_verification_ttl_seconds(),
            project_root: None,
            verified_trust_score: default_verified_trust_score(),
            stale_trust_score: default_stale_trust_score(),
            unverifiable_trust_score: default_unverifiable_trust_score(),
            policy: VerificationPolicy::Flag,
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

    // -- VerificationConfig (STORY-R099) ------------------------------------

    #[test]
    fn test_verification_config_defaults() {
        let v = VerificationConfig::default();
        assert!(v.enabled);
        assert_eq!(v.ttl_seconds, 60);
        assert!(v.project_root.is_none());
        assert!((v.verified_trust_score - 1.0).abs() < f32::EPSILON);
        assert!((v.stale_trust_score - 0.3).abs() < f32::EPSILON);
        assert!((v.unverifiable_trust_score - 0.7).abs() < f32::EPSILON);
        assert_eq!(v.policy, VerificationPolicy::Flag);
    }

    #[test]
    fn test_ace_config_attaches_default_verification() {
        let ace = AceConfig::default();
        assert!(ace.verification.enabled);
        assert_eq!(ace.verification.ttl_seconds, 60);
    }

    #[test]
    fn test_verification_policy_serde_form() {
        // Wire form must stay aligned with Python's Literal["flag","demote","drop"].
        assert_eq!(
            serde_json::to_string(&VerificationPolicy::Flag).unwrap(),
            r#""flag""#
        );
        assert_eq!(
            serde_json::to_string(&VerificationPolicy::Demote).unwrap(),
            r#""demote""#
        );
        assert_eq!(
            serde_json::to_string(&VerificationPolicy::Drop).unwrap(),
            r#""drop""#
        );
    }

    #[test]
    fn test_legacy_toml_without_verification_key_loads_with_defaults() {
        // Pre-R099 TOML had no [ace.verification] table. The serde default
        // on AceConfig.verification keeps it loadable.
        let toml_content = r#"
[ace.retrieval]
semantic_weight = 0.25
recency_weight = 0.25
frequency_weight = 0.25
decay_weight = 0.25
"#;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy.toml");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(toml_content.as_bytes()).unwrap();

        let cfg = MemorusConfig::from_file(&path).expect("legacy load");
        assert!(cfg.ace.verification.enabled);
        assert_eq!(cfg.ace.verification.ttl_seconds, 60);
        assert_eq!(cfg.ace.verification.policy, VerificationPolicy::Flag);
    }

    #[test]
    fn test_verification_config_round_trip() {
        let original = VerificationConfig {
            enabled: false,
            ttl_seconds: 120,
            project_root: Some("src".into()),
            verified_trust_score: 0.95,
            stale_trust_score: 0.2,
            unverifiable_trust_score: 0.5,
            policy: VerificationPolicy::Drop,
        };
        let json = serde_json::to_string(&original).unwrap();
        let restored: VerificationConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(original, restored);
    }
}
