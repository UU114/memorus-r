//! Integration hook traits and default implementations for AI framework integration.
//!
//! This module defines three hook points that allow AI frameworks to plug into
//! memorus-r's automated memory management:
//!
//! - [`PreInferenceHook`]: Recall relevant memories before LLM inference.
//! - [`PostActionHook`]: Capture new memories after each LLM action.
//! - [`SessionEndHook`]: Flush buffers and run maintenance at session teardown.
//!
//! Default implementations are provided that use callback-based dependency injection
//! to avoid coupling with higher-level crates (memorus-ace, memorus-providers).

pub mod context_format;
pub mod post_action;
pub mod pre_inference;
pub mod session_end;
pub mod signal;

// Re-export core types for convenience
pub use context_format::ContextFormat;
pub use post_action::{BatchProcessFn, BufferedItem, DefaultPostAction, PostActionHook};
pub use pre_inference::{DefaultPreInference, PreInferenceHook, SearchFn};
pub use session_end::{
    DecaySweepFn, DefaultSessionEnd, DistillFn, SessionEndHook,
};
pub use signal::register_shutdown_hook;

use crate::models::bullet::BulletMetadata;

/// Configuration for pre-inference memory recall.
#[derive(Debug, Clone)]
pub struct PreInferenceConfig {
    /// Maximum number of bullets to retrieve.
    pub max_results: Option<usize>,
    /// Minimum relevance score threshold (0.0 - 1.0).
    pub min_score: Option<f64>,
    /// Maximum token budget for the formatted output.
    pub max_tokens: Option<usize>,
    /// Output format for the recalled context.
    pub format: ContextFormat,
}

impl Default for PreInferenceConfig {
    fn default() -> Self {
        Self {
            max_results: Some(10),
            min_score: None,
            max_tokens: None,
            format: ContextFormat::default(),
        }
    }
}

/// The result of a pre-inference memory recall.
#[derive(Debug, Clone)]
pub struct RecallContext {
    /// The formatted string ready for injection into LLM prompts.
    pub formatted: String,
    /// The raw bullet metadata that was recalled.
    pub bullets: Vec<BulletMetadata>,
    /// Estimated token count of the formatted output.
    pub token_count: usize,
    /// The format used to render the output.
    pub format: ContextFormat,
}

/// Summary report produced at session end.
#[derive(Debug, Clone)]
pub struct SessionEndReport {
    /// Number of bullets that were distilled from the flush buffer.
    pub bullets_distilled: usize,
    /// Number of low-decay bullets that were swept (removed or archived).
    pub bullets_swept: usize,
    /// Total duration of the session-end processing in milliseconds.
    pub duration_ms: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pre_inference_config_default() {
        let config = PreInferenceConfig::default();
        assert_eq!(config.max_results, Some(10));
        assert!(config.min_score.is_none());
        assert!(config.max_tokens.is_none());
        assert_eq!(config.format, ContextFormat::Markdown);
    }

    #[test]
    fn test_session_end_report() {
        let report = SessionEndReport {
            bullets_distilled: 5,
            bullets_swept: 3,
            duration_ms: 150,
        };
        assert_eq!(report.bullets_distilled, 5);
        assert_eq!(report.bullets_swept, 3);
        assert_eq!(report.duration_ms, 150);
    }

    #[test]
    fn test_recall_context() {
        let ctx = RecallContext {
            formatted: "test".to_string(),
            bullets: vec![],
            token_count: 1,
            format: ContextFormat::Plain,
        };
        assert_eq!(ctx.formatted, "test");
        assert!(ctx.bullets.is_empty());
        assert_eq!(ctx.token_count, 1);
        assert_eq!(ctx.format, ContextFormat::Plain);
    }
}
