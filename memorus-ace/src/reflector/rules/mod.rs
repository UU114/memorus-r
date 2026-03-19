//! Pattern detection rules for Stage 1 of the reflector pipeline.
//!
//! Defines the [`PatternRule`] trait, [`InteractionEvent`] input, and
//! [`DetectedPattern`] output, plus five built-in rule implementations.

mod config_change;
mod error_fix;
mod new_tool;
mod repetitive_op;
mod retry_success;

pub use config_change::ConfigChangeRule;
pub use error_fix::ErrorFixRule;
pub use new_tool::NewToolRule;
pub use repetitive_op::RepetitiveOpRule;
pub use retry_success::RetrySuccessRule;

use memorus_core::models::KnowledgeType;

// ---------------------------------------------------------------------------
// Core data types
// ---------------------------------------------------------------------------

/// A single interaction turn between user and assistant.
#[derive(Debug, Clone)]
pub struct InteractionEvent {
    pub user_message: String,
    pub assistant_response: String,
    pub tool_calls: Vec<String>,
    pub timestamp: chrono::DateTime<chrono::Utc>,
}

/// The output produced when a [`PatternRule`] matches an event.
#[derive(Debug, Clone)]
pub struct DetectedPattern {
    pub rule_name: String,
    pub knowledge_type: KnowledgeType,
    pub base_score: u8,
    pub content_hint: String,
    pub code_ratio: f64,
    pub related_tools: Vec<String>,
    pub key_entities: Vec<String>,
}

// ---------------------------------------------------------------------------
// Trait
// ---------------------------------------------------------------------------

/// A rule that inspects an interaction event (with optional history) and
/// optionally produces a [`DetectedPattern`].
pub trait PatternRule: Send + Sync {
    /// Human-readable name for this rule (e.g. `"error_fix"`).
    fn name(&self) -> &str;

    /// Evaluate the rule against `event`. `history` contains preceding events
    /// in chronological order (oldest first).
    fn check(
        &self,
        event: &InteractionEvent,
        history: &[InteractionEvent],
    ) -> Option<DetectedPattern>;
}
