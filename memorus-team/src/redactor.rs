//! Redactor: Three-layer sanitization pipeline for Team Memory.
//!
//! Ensures nominated knowledge is sanitized before sharing to the team pool.
//!
//! ## Pipeline
//!
//! 1. **L1 – Deterministic PII redaction**: Reuses [`PrivacyEngine`] from
//!    `memorus-ace` with 12 built-in PII detection layers.
//! 2. **L2 – User review callback**: Cannot be skipped. The reviewer may
//!    approve, edit, or reject the redacted content.
//! 3. **L3 – LLM generalization** (optional, configurable): Uses an
//!    [`LlmProvider`] to convert specific implementation notes into general,
//!    reusable knowledge. Gracefully degrades on failure.

use async_trait::async_trait;
use memorus_ace::privacy::PrivacyEngine;
use memorus_core::error::MemoryError;
use memorus_core::traits::llm_provider::{LlmProvider, LlmResponse, Message};

/// Configuration for the [`Redactor`] pipeline.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct RedactorConfig {
    /// Enable L3 LLM generalization (default: `false`).
    pub llm_generalize: bool,
    /// Auto-approve in silent mode. L2 still runs, but uses
    /// [`AutoApproveCallback`] to approve automatically (default: `false`).
    pub silent_auto_approve: bool,
}

/// Result of user review in L2.
#[derive(Debug)]
pub enum ReviewResult {
    /// Accept the redacted content as-is.
    Approve,
    /// Accept with user edits. The `String` is the final content.
    Edit(String),
    /// Reject the nomination entirely; pipeline aborts.
    Reject,
}

/// User review callback trait for L2.
///
/// Implementors receive the original content and the L1-redacted content,
/// then return a [`ReviewResult`].
#[async_trait]
pub trait ReviewCallback: Send + Sync {
    /// Review the redacted content.
    ///
    /// * `original` – the raw, unsanitized content.
    /// * `redacted` – the L1-sanitized content.
    async fn review(
        &self,
        original: &str,
        redacted: &str,
    ) -> Result<ReviewResult, MemoryError>;
}

/// Default [`ReviewCallback`] that auto-approves without user interaction.
///
/// Used when `RedactorConfig::silent_auto_approve` is `true`.
pub struct AutoApproveCallback;

#[async_trait]
impl ReviewCallback for AutoApproveCallback {
    async fn review(
        &self,
        _original: &str,
        _redacted: &str,
    ) -> Result<ReviewResult, MemoryError> {
        Ok(ReviewResult::Approve)
    }
}

/// Three-layer redaction pipeline.
///
/// See module-level documentation for details on each layer.
pub struct Redactor {
    privacy_engine: PrivacyEngine,
    config: RedactorConfig,
}

impl Redactor {
    /// Create a new Redactor with the given configuration.
    pub fn new(config: RedactorConfig) -> Self {
        Self {
            privacy_engine: PrivacyEngine::new(),
            config,
        }
    }

    /// Execute the three-layer sanitization pipeline.
    ///
    /// Returns `Ok(Some(content))` on success, `Ok(None)` if the reviewer
    /// rejects the content, or `Err` on unrecoverable errors.
    ///
    /// * `content`  – the raw text to sanitize.
    /// * `reviewer` – L2 callback (cannot be skipped).
    /// * `llm`      – optional LLM provider for L3 generalization.
    pub async fn redact(
        &self,
        content: &str,
        reviewer: &dyn ReviewCallback,
        llm: Option<&dyn LlmProvider>,
    ) -> Result<Option<String>, MemoryError> {
        // ----- L1: Deterministic PII redaction -----
        let l1_result = self.privacy_engine.sanitize(content);
        let l1_clean = l1_result.clean;

        tracing::debug!(
            filtered_count = l1_result.filtered.len(),
            "L1: deterministic PII redaction complete"
        );

        // ----- L2: User review (cannot be skipped) -----
        let l2_result = reviewer.review(content, &l1_clean).await?;
        let reviewed = match l2_result {
            ReviewResult::Approve => l1_clean,
            ReviewResult::Edit(edited) => edited,
            ReviewResult::Reject => {
                tracing::info!("L2: reviewer rejected content; pipeline aborted");
                return Ok(None);
            }
        };

        // ----- L3: LLM generalization (optional) -----
        if self.config.llm_generalize {
            if let Some(llm_provider) = llm {
                match self.generalize(llm_provider, &reviewed).await {
                    Ok(generalized) => {
                        tracing::debug!("L3: LLM generalization succeeded");
                        return Ok(Some(generalized));
                    }
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            "L3: LLM generalization failed; using L2 result (graceful degradation)"
                        );
                        // Graceful degradation: skip L3, use L2 result
                    }
                }
            } else {
                tracing::debug!("L3: LLM generalization enabled but no provider supplied; skipping");
            }
        }

        Ok(Some(reviewed))
    }

    /// L3 helper: ask the LLM to generalize specific content into reusable
    /// knowledge.
    async fn generalize(
        &self,
        llm: &dyn LlmProvider,
        content: &str,
    ) -> Result<String, MemoryError> {
        let system_prompt = "\
You are a knowledge editor. Your task is to convert specific implementation \
notes into general, reusable knowledge bullets.

Rules:
1. Remove project-specific details (names, paths, versions)
2. Preserve the core technical insight
3. Make the knowledge applicable to similar scenarios
4. Keep the output concise (1-3 sentences)
5. Do NOT add new information not in the original";

        let user_prompt = format!(
            "Convert this specific implementation note into a general, reusable \
             knowledge bullet. Remove any remaining specific details while preserving \
             the core insight:\n\n{content}"
        );

        let messages = vec![
            Message::system(system_prompt),
            Message::user(user_prompt),
        ];

        let response = llm
            .generate_response(&messages, None, None)
            .await?;

        match response {
            LlmResponse::Text(text) => Ok(text),
            LlmResponse::ToolCalls(_) => Err(MemoryError::LlmError {
                source: None,
                message: "L3 generalization: LLM returned tool calls instead of text".to_string(),
            }),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use memorus_core::traits::llm_provider::{
        LlmResponse, ToolChoice, ToolDefinition,
    };

    // -- Mock LLM provider (local, since memorus-core's mock is #[cfg(test)]-gated) --

    struct MockLlmProvider {
        response_text: String,
        should_fail: bool,
    }

    impl MockLlmProvider {
        fn new() -> Self {
            Self {
                response_text: "Mock response".to_string(),
                should_fail: false,
            }
        }

        fn with_response(mut self, response: impl Into<String>) -> Self {
            self.response_text = response.into();
            self
        }

        fn with_failure(mut self) -> Self {
            self.should_fail = true;
            self
        }
    }

    #[async_trait]
    impl LlmProvider for MockLlmProvider {
        async fn generate_response(
            &self,
            _messages: &[Message],
            _tools: Option<&[ToolDefinition]>,
            _tool_choice: Option<ToolChoice>,
        ) -> memorus_core::error::Result<LlmResponse> {
            if self.should_fail {
                return Err(MemoryError::LlmError {
                    source: None,
                    message: "Mock LLM failure".to_string(),
                });
            }
            Ok(LlmResponse::Text(self.response_text.clone()))
        }

        fn model(&self) -> &str {
            "mock-model"
        }
    }

    // -- Test helpers --------------------------------------------------------

    /// A callback that always approves.
    struct AlwaysApprove;

    #[async_trait]
    impl ReviewCallback for AlwaysApprove {
        async fn review(
            &self,
            _original: &str,
            _redacted: &str,
        ) -> Result<ReviewResult, MemoryError> {
            Ok(ReviewResult::Approve)
        }
    }

    /// A callback that always rejects.
    struct AlwaysReject;

    #[async_trait]
    impl ReviewCallback for AlwaysReject {
        async fn review(
            &self,
            _original: &str,
            _redacted: &str,
        ) -> Result<ReviewResult, MemoryError> {
            Ok(ReviewResult::Reject)
        }
    }

    /// A callback that edits the redacted content to a fixed string.
    struct EditCallback {
        edited_text: String,
    }

    impl EditCallback {
        fn new(text: impl Into<String>) -> Self {
            Self {
                edited_text: text.into(),
            }
        }
    }

    #[async_trait]
    impl ReviewCallback for EditCallback {
        async fn review(
            &self,
            _original: &str,
            _redacted: &str,
        ) -> Result<ReviewResult, MemoryError> {
            Ok(ReviewResult::Edit(self.edited_text.clone()))
        }
    }

    // -- L1: Deterministic PII redaction tests -------------------------------

    #[tokio::test]
    async fn l1_redacts_email() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact("Contact user@example.com for info", &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:EMAIL]"));
        assert!(!result.contains("user@example.com"));
    }

    #[tokio::test]
    async fn l1_redacts_phone() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact("Call +1-555-123-4567 now", &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:PHONE]"));
        assert!(!result.contains("555-123-4567"));
    }

    #[tokio::test]
    async fn l1_redacts_api_key() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact(
                "key is sk-abc123def456ghi789jkl012mno345pqr678",
                &AlwaysApprove,
                None,
            )
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:API_KEY]"));
        assert!(!result.contains("sk-abc123"));
    }

    #[tokio::test]
    async fn l1_redacts_jwt() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact(
                "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
                &AlwaysApprove,
                None,
            )
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:JWT]"));
    }

    #[tokio::test]
    async fn l1_redacts_aws_credentials() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact("AKIAIOSFODNN7EXAMPLE", &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:AWS_CREDENTIALS]"));
    }

    #[tokio::test]
    async fn l1_redacts_credit_card() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact("card: 4111-1111-1111-1111", &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:CREDIT_CARD]"));
    }

    #[tokio::test]
    async fn l1_redacts_ssn() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact("SSN: 123-45-6789", &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:SSN]"));
    }

    #[tokio::test]
    async fn l1_redacts_private_key() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact(
                "-----BEGIN RSA PRIVATE KEY-----\n\
                 MIIEowIBAAKCAQEAsecretkeybodyMIIEow\n\
                 -----END RSA PRIVATE KEY-----",
                &AlwaysApprove,
                None,
            )
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:PRIVATE_KEY]"));
        // Ensure the base64 key body is redacted, not just the header.
        assert!(!result.contains("secretkeybody"), "key body leaked: {}", result);
    }

    #[tokio::test]
    async fn l1_redacts_db_connection() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact("url: postgres://user:pass@host:5432/db", &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:DB_CONNECTION]"));
    }

    #[tokio::test]
    async fn l1_redacts_secret() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact("password=mysecretpass123", &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:SECRET]"));
    }

    #[tokio::test]
    async fn l1_redacts_file_path() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact("file at /home/johndoe", &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[USER_PATH]"));
        assert!(!result.contains("johndoe"));
    }

    #[tokio::test]
    async fn l1_redacts_oauth_token() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact("Header: bearer=eyAbcDefGhiJklMnoPqrS", &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:OAUTH_TOKEN]"));
    }

    #[tokio::test]
    async fn l1_no_pii_unchanged() {
        let redactor = Redactor::new(RedactorConfig::default());
        let text = "This is a perfectly normal sentence about Rust programming.";
        let result = redactor
            .redact(text, &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result, text);
    }

    #[tokio::test]
    async fn l1_mixed_pii() {
        let redactor = Redactor::new(RedactorConfig::default());
        let text = "Contact user@example.com or call +1-555-1234567. \
                    Key: sk-abc123def456ghi789jkl012mno345pqr678";
        let result = redactor
            .redact(text, &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:EMAIL]"));
        assert!(result.contains("[REDACTED:PHONE]"));
        assert!(result.contains("[REDACTED:API_KEY]"));
    }

    // -- L2: User review tests -----------------------------------------------

    #[tokio::test]
    async fn l2_approve_returns_redacted() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact("Contact user@example.com", &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:EMAIL]"));
    }

    #[tokio::test]
    async fn l2_edit_returns_edited_content() {
        let redactor = Redactor::new(RedactorConfig::default());
        let edited = "User-edited sanitized content";
        let callback = EditCallback::new(edited);
        let result = redactor
            .redact("Contact user@example.com", &callback, None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result, edited);
    }

    #[tokio::test]
    async fn l2_reject_returns_none() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact("Contact user@example.com", &AlwaysReject, None)
            .await
            .unwrap();
        assert!(result.is_none());
    }

    // -- AutoApproveCallback tests -------------------------------------------

    #[tokio::test]
    async fn auto_approve_callback_approves() {
        let callback = AutoApproveCallback;
        let result = callback.review("original", "redacted").await.unwrap();
        assert!(matches!(result, ReviewResult::Approve));
    }

    #[tokio::test]
    async fn auto_approve_with_redactor() {
        let redactor = Redactor::new(RedactorConfig {
            silent_auto_approve: true,
            ..Default::default()
        });
        let callback = AutoApproveCallback;
        let result = redactor
            .redact("Contact user@example.com", &callback, None)
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:EMAIL]"));
    }

    // -- L3: LLM generalization tests ----------------------------------------

    #[tokio::test]
    async fn l3_enabled_with_llm_generalizes() {
        let redactor = Redactor::new(RedactorConfig {
            llm_generalize: true,
            silent_auto_approve: false,
        });
        let llm = MockLlmProvider::new()
            .with_response("Use environment variables to configure API keys for testing");
        let result = redactor
            .redact("API_KEY=sk-abc123 test passed", &AlwaysApprove, Some(&llm))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            result,
            "Use environment variables to configure API keys for testing"
        );
    }

    #[tokio::test]
    async fn l3_disabled_skips_generalization() {
        let redactor = Redactor::new(RedactorConfig {
            llm_generalize: false,
            silent_auto_approve: false,
        });
        let llm = MockLlmProvider::new()
            .with_response("This should never appear");
        // Even with an LLM provided, L3 should be skipped when disabled
        let result = redactor
            .redact(
                "Normal text without PII",
                &AlwaysApprove,
                Some(&llm),
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result, "Normal text without PII");
    }

    #[tokio::test]
    async fn l3_enabled_no_llm_skips() {
        let redactor = Redactor::new(RedactorConfig {
            llm_generalize: true,
            silent_auto_approve: false,
        });
        // L3 enabled but no LLM provider → should gracefully skip L3
        let result = redactor
            .redact("Normal text", &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result, "Normal text");
    }

    #[tokio::test]
    async fn l3_llm_failure_graceful_degradation() {
        let redactor = Redactor::new(RedactorConfig {
            llm_generalize: true,
            silent_auto_approve: false,
        });
        let llm = MockLlmProvider::new().with_failure();
        // LLM fails → graceful degradation, use L2 result
        let result = redactor
            .redact("Normal text", &AlwaysApprove, Some(&llm))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result, "Normal text");
    }

    // -- Full pipeline integration tests -------------------------------------

    #[tokio::test]
    async fn full_pipeline_l1_l2_approve_l3_disabled() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact(
                "Send report to admin@corp.io with password=hunter2",
                &AlwaysApprove,
                None,
            )
            .await
            .unwrap()
            .unwrap();
        assert!(result.contains("[REDACTED:EMAIL]"));
        assert!(result.contains("[REDACTED:SECRET]"));
        assert!(!result.contains("admin@corp.io"));
        assert!(!result.contains("hunter2"));
    }

    #[tokio::test]
    async fn full_pipeline_l1_l2_edit_l3_disabled() {
        let redactor = Redactor::new(RedactorConfig::default());
        let callback = EditCallback::new("User reviewed and cleaned the content");
        let result = redactor
            .redact(
                "Send report to admin@corp.io",
                &callback,
                None,
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result, "User reviewed and cleaned the content");
    }

    #[tokio::test]
    async fn full_pipeline_l1_l2_reject() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact(
                "Send report to admin@corp.io",
                &AlwaysReject,
                None,
            )
            .await
            .unwrap();
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn full_pipeline_all_three_layers() {
        let redactor = Redactor::new(RedactorConfig {
            llm_generalize: true,
            silent_auto_approve: false,
        });
        let llm = MockLlmProvider::new()
            .with_response("Send reports to the team lead using secure credentials");
        let result = redactor
            .redact(
                "Send report to admin@corp.io with password=hunter2",
                &AlwaysApprove,
                Some(&llm),
            )
            .await
            .unwrap()
            .unwrap();
        // L3 should override with generalized version
        assert_eq!(
            result,
            "Send reports to the team lead using secure credentials"
        );
    }

    #[tokio::test]
    async fn empty_content() {
        let redactor = Redactor::new(RedactorConfig::default());
        let result = redactor
            .redact("", &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result, "");
    }

    // -- PrivacyEngine reuse verification ------------------------------------

    #[tokio::test]
    async fn privacy_engine_reused_not_reimplemented() {
        // Verify that the Redactor's L1 produces the same results as
        // PrivacyEngine::sanitize() directly.
        let engine = PrivacyEngine::new();
        let redactor = Redactor::new(RedactorConfig::default());

        let text = "Contact user@example.com at /home/alice with key sk-abc123def456ghi789jkl012mno345pqr678";
        let engine_result = engine.sanitize(text);
        let redactor_result = redactor
            .redact(text, &AlwaysApprove, None)
            .await
            .unwrap()
            .unwrap();

        assert_eq!(redactor_result, engine_result.clean);
    }
}
