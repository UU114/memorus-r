//! Reflector engine — multi-stage pipeline for knowledge extraction.

pub mod anchor;
pub mod batch_analyzer;
pub mod hybrid;
pub mod inbox;
pub mod llm;
pub mod prompt;
pub mod router;
pub mod rules;
pub mod stage1_detect;
pub mod stage2_score;
pub mod stage3_privacy;
pub mod stage4_distill;
pub mod types;

use std::sync::Arc;

use memorus_core::traits::LlmProvider;

use crate::privacy::types::CustomPattern;
use crate::privacy::PrivacyEngine;
use rules::InteractionEvent;
use stage1_detect::RuleRegistry;
use stage2_score::Stage2Scorer;
use stage3_privacy::sanitize_candidates;
use stage4_distill::{CandidateBullet, Stage4Distiller};

// ---------------------------------------------------------------------------
// ReflectorMode
// ---------------------------------------------------------------------------

/// Reflector operating mode.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum ReflectorMode {
    Rules,
    Llm,
    Hybrid,
}

impl Default for ReflectorMode {
    fn default() -> Self {
        Self::Rules
    }
}

/// Execution mode for the reflector pipeline.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub enum ReflectorExecMode {
    /// Run the pipeline synchronously (blocks until complete).
    #[default]
    Sync,
    /// Fire-and-forget: return immediately, deliver results via channel.
    Async,
}

// ---------------------------------------------------------------------------
// ReflectorConfig
// ---------------------------------------------------------------------------

/// Configuration for the 4-stage reflector pipeline.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ReflectorConfig {
    /// Operating mode: Rules, Llm, or Hybrid.
    pub mode: ReflectorMode,
    /// Minimum instructivity score to keep a candidate (Stage 2).
    pub score_threshold: u8,
    /// Bonus added to every score during distillation (Stage 2).
    pub distill_bonus: f64,
    /// Maximum character length for distilled content (Stage 4).
    pub max_content_len: usize,
    /// Maximum code lines kept in a distilled bullet (Stage 4).
    pub max_code_lines: usize,
    /// Extra privacy patterns applied in Stage 3.
    pub custom_privacy_patterns: Vec<CustomPattern>,
    /// Timeout in milliseconds for LLM calls (Llm/Hybrid modes).
    pub llm_timeout_ms: u64,
    /// Maximum number of bullets the LLM is allowed to return.
    pub max_bullets_per_llm: usize,
    /// Execution mode: Sync (default) or Async (fire-and-forget).
    #[serde(default)]
    pub exec_mode: ReflectorExecMode,
    /// STORY-R100 — project root used by Stage 4 to resolve anchor paths.
    /// When `None`, the distiller walks up from cwd to find a `.git`,
    /// `pyproject.toml`, or `Cargo.toml` sentinel. Bound at construction
    /// time from `AceConfig.verification.project_root`.
    #[serde(default)]
    pub project_root: Option<std::path::PathBuf>,
}

impl Default for ReflectorConfig {
    fn default() -> Self {
        Self {
            mode: ReflectorMode::default(),
            score_threshold: 30,
            distill_bonus: 0.0,
            max_content_len: 500,
            max_code_lines: 3,
            custom_privacy_patterns: Vec::new(),
            llm_timeout_ms: 5000,
            max_bullets_per_llm: 10,
            exec_mode: ReflectorExecMode::Sync,
            project_root: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Reflector
// ---------------------------------------------------------------------------

/// End-to-end 4-stage reflector pipeline.
///
/// Stage 1: Rule-based pattern detection ([`RuleRegistry`])
/// Stage 2: Classification and scoring ([`Stage2Scorer`])
/// Stage 3: Privacy sanitization ([`PrivacyEngine`])
/// Stage 4: Distillation ([`Stage4Distiller`])
pub struct Reflector {
    registry: RuleRegistry,
    scorer: Stage2Scorer,
    privacy: PrivacyEngine,
    distiller: Stage4Distiller,
    #[allow(dead_code)]
    config: ReflectorConfig,
}

impl Reflector {
    /// Create a reflector with the given configuration.
    pub fn new(config: ReflectorConfig) -> Self {
        let registry = RuleRegistry::default();
        let scorer = Stage2Scorer::new(config.score_threshold, config.distill_bonus);
        let privacy = if config.custom_privacy_patterns.is_empty() {
            PrivacyEngine::new()
        } else {
            PrivacyEngine::with_custom_patterns(config.custom_privacy_patterns.clone())
        };
        let distiller = Stage4Distiller::with_project_root(
            config.max_content_len,
            config.max_code_lines,
            true,
            config.project_root.clone(),
        );
        Self {
            registry,
            scorer,
            privacy,
            distiller,
            config,
        }
    }

    /// Run the full 4-stage pipeline on a single interaction event.
    ///
    /// Returns an empty vec when no patterns are detected, when all
    /// candidates score below the threshold, or when the event is
    /// dominated by code (code_ratio > 0.6).
    pub fn reflect(
        &self,
        event: &InteractionEvent,
        history: &[InteractionEvent],
    ) -> Vec<CandidateBullet> {
        // Stage 1 — detect patterns
        let detected = self.registry.detect(event, history);
        if detected.is_empty() {
            return vec![];
        }

        // Stage 2 — score and classify
        let scored = self.scorer.score(detected, event);
        if scored.is_empty() {
            return vec![];
        }

        // Stage 3 — privacy sanitization
        let sanitized = sanitize_candidates(scored, &self.privacy);

        // Stage 4 — distill into bullets
        self.distiller.distill(sanitized)
    }

    /// Sanitize already-distilled bullets through the privacy engine.
    ///
    /// The synchronous rules pipeline sanitizes at Stage 3 (pre-distill), but
    /// LLM/Hybrid-produced bullets are distilled by the model and never pass
    /// through Stage 3. This applies the same PII redaction to their content,
    /// code, and distilled rule so LLM output cannot leak secrets to the store
    /// (R-ACE-1-1). Redaction of already-clean text is a no-op, so it is safe
    /// to re-run on merged (rules + LLM) sets.
    pub fn sanitize_bullets(&self, bullets: Vec<CandidateBullet>) -> Vec<CandidateBullet> {
        bullets
            .into_iter()
            .map(|mut b| {
                b.content = self.privacy.sanitize(&b.content).clean;
                if let Some(code) = b.code_content.as_ref() {
                    b.code_content = Some(self.privacy.sanitize(code).clean);
                }
                if let Some(rule) = b.distilled_rule.as_ref() {
                    b.distilled_rule = Some(self.privacy.sanitize(rule).clean);
                }
                b
            })
            .collect()
    }
}

impl Default for Reflector {
    fn default() -> Self {
        Self::new(ReflectorConfig::default())
    }
}

// ---------------------------------------------------------------------------
// AsyncReflector
// ---------------------------------------------------------------------------

/// Async-capable reflector that supports Rules, LLM, and Hybrid modes.
///
/// When `llm_provider` is `None`, the LLM and Hybrid modes automatically
/// degrade to rules-only with a warning log.
pub struct AsyncReflector {
    rules_reflector: Reflector,
    llm_provider: Option<Arc<dyn LlmProvider>>,
    config: ReflectorConfig,
}

impl AsyncReflector {
    /// Create a new async reflector.
    ///
    /// Pass `None` for `llm_provider` to force rules-only fallback regardless
    /// of the configured mode.
    pub fn new(config: ReflectorConfig, llm_provider: Option<Arc<dyn LlmProvider>>) -> Self {
        let rules_reflector = Reflector::new(config.clone());
        Self {
            rules_reflector,
            llm_provider,
            config,
        }
    }

    /// Run the reflector pipeline according to the configured mode.
    ///
    /// - **Rules**: delegates to the synchronous 4-stage pipeline.
    /// - **Llm**: calls the LLM provider; falls back to rules on error or
    ///   when no provider is set.
    /// - **Hybrid**: runs rules first, then augments with LLM; falls back to
    ///   rules on error or timeout.
    pub async fn reflect(
        &self,
        event: &InteractionEvent,
        history: &[InteractionEvent],
    ) -> Vec<CandidateBullet> {
        match self.config.mode {
            ReflectorMode::Rules => self.rules_reflector.reflect(event, history),

            ReflectorMode::Llm => {
                let Some(ref llm) = self.llm_provider else {
                    tracing::warn!("AsyncReflector: LLM mode requested but no provider set, falling back to rules");
                    return self.rules_reflector.reflect(event, history);
                };
                let raw_input = format!(
                    "User: {}\nAssistant: {}",
                    event.user_message, event.assistant_response
                );
                match llm::llm_reflect(&raw_input, llm.as_ref(), &self.config).await {
                    // LLM bullets bypass the Stage-3 sanitizer, so redact them
                    // here before they can reach the store (R-ACE-1-1).
                    Ok(bullets) => self.rules_reflector.sanitize_bullets(bullets),
                    Err(e) => {
                        tracing::warn!("AsyncReflector: LLM call failed, falling back to rules: {e}");
                        self.rules_reflector.reflect(event, history)
                    }
                }
            }

            ReflectorMode::Hybrid => {
                let Some(ref llm) = self.llm_provider else {
                    tracing::warn!("AsyncReflector: Hybrid mode requested but no provider set, falling back to rules");
                    return self.rules_reflector.reflect(event, history);
                };
                let merged = hybrid::hybrid_reflect(
                    event,
                    history,
                    &self.rules_reflector,
                    llm.as_ref(),
                    &self.config,
                )
                .await;
                // The LLM-augmented bullets in the merged set skip Stage 3;
                // re-sanitize the whole set (idempotent on the rules bullets).
                self.rules_reflector.sanitize_bullets(merged)
            }
        }
    }

    /// Fire-and-forget reflection: spawns the pipeline in the background
    /// and delivers results via the provided channel.
    ///
    /// Returns immediately. The caller receives results asynchronously
    /// through `tx`. If the pipeline fails, nothing is sent.
    ///
    /// This is useful for high-frequency scenarios where blocking on
    /// memory extraction would degrade user-facing latency.
    /// Fire-and-forget reflection using `tokio::task::spawn_blocking`.
    ///
    /// The synchronous `Reflector` pipeline runs on a blocking thread pool
    /// and delivers results via the provided channel. Since `Reflector`
    /// contains `Box<dyn PatternRule>` (not `Clone`), we share via `Arc`.
    pub fn reflect_background(
        self: &Arc<Self>,
        event: InteractionEvent,
        history: Vec<InteractionEvent>,
        tx: tokio::sync::mpsc::Sender<Vec<CandidateBullet>>,
    ) {
        let this = Arc::clone(self);
        tokio::spawn(async move {
            let results = tokio::task::spawn_blocking(move || {
                this.rules_reflector.reflect(&event, &history)
            })
            .await
            .unwrap_or_default();
            let _ = tx.send(results).await;
        });
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use memorus_core::models::KnowledgeType;

    fn make_event(user: &str, assistant: &str, tools: Vec<&str>) -> InteractionEvent {
        InteractionEvent {
            user_message: user.to_string(),
            assistant_response: assistant.to_string(),
            tool_calls: tools.into_iter().map(String::from).collect(),
            timestamp: Utc::now(),
            conversation_id: None,
            turn_offset: None,
        }
    }

    // 1. Error-fix pattern produces a Method bullet
    #[test]
    fn test_error_fix_produces_method_bullet() {
        let r = Reflector::default();
        let event = make_event(
            "I got an error when running the build",
            "You can fix this by updating the dependency version",
            vec![],
        );
        let bullets = r.reflect(&event, &[]);
        assert!(!bullets.is_empty(), "error_fix should produce bullets");
        assert!(
            bullets.iter().any(|b| b.knowledge_type == KnowledgeType::Method
                || b.knowledge_type == KnowledgeType::Pitfall),
            "error_fix should produce Method or Pitfall: {:?}",
            bullets.iter().map(|b| &b.knowledge_type).collect::<Vec<_>>()
        );
    }

    // 2. New-tool usage produces a Knowledge bullet
    #[test]
    fn test_new_tool_produces_knowledge_bullet() {
        let r = Reflector::default();
        let event = make_event(
            "How do I use this new tool?",
            "You can run the docker command to deploy",
            vec!["docker"],
        );
        let bullets = r.reflect(&event, &[]);
        assert!(
            bullets.iter().any(|b| b.knowledge_type == KnowledgeType::Knowledge),
            "new_tool should produce Knowledge bullet: {:?}",
            bullets.iter().map(|b| &b.knowledge_type).collect::<Vec<_>>()
        );
    }

    // 3. Config change produces a Preference bullet
    #[test]
    fn test_config_change_produces_preference_bullet() {
        let r = Reflector::default();
        let event = make_event(
            "Update the settings in Cargo.toml",
            "Change the config value to enable the feature",
            vec![],
        );
        let bullets = r.reflect(&event, &[]);
        assert!(
            bullets.iter().any(|b| b.knowledge_type == KnowledgeType::Preference),
            "config_change should produce Preference bullet: {:?}",
            bullets.iter().map(|b| &b.knowledge_type).collect::<Vec<_>>()
        );
    }

    // 4. Multiple rules can match and produce multiple bullets
    #[test]
    fn test_multiple_rules_match() {
        let r = Reflector::default();
        // Event that triggers both error_fix and config_change
        let event = make_event(
            "I got an error in the config.toml settings",
            "Fix this by changing the config value",
            vec![],
        );
        let bullets = r.reflect(&event, &[]);
        assert!(
            bullets.len() >= 2,
            "should produce multiple bullets, got {}",
            bullets.len()
        );
    }

    // 5. No match returns empty
    #[test]
    fn test_no_match_returns_empty() {
        let r = Reflector::default();
        let event = make_event(
            "Hello, how are you today?",
            "I am doing well, thank you for asking.",
            vec![],
        );
        let bullets = r.reflect(&event, &[]);
        assert!(bullets.is_empty(), "no-match event should return empty");
    }

    // 6. PII mixed — API key is redacted, other content preserved
    #[test]
    fn test_pii_mixed_api_key_redacted() {
        let r = Reflector::default();
        let event = make_event(
            "I got an error with my API key sk-abc123def456ghi789jkl012mno345pqr678",
            "You should fix this by rotating the credential",
            vec![],
        );
        let bullets = r.reflect(&event, &[]);
        assert!(!bullets.is_empty(), "should produce bullets");
        for bullet in &bullets {
            assert!(
                !bullet.content.contains("sk-abc123"),
                "API key must not appear in content"
            );
        }
    }

    // 7. Empty input returns empty
    #[test]
    fn test_empty_input_returns_empty() {
        let r = Reflector::default();
        let event = make_event("", "", vec![]);
        let bullets = r.reflect(&event, &[]);
        assert!(bullets.is_empty(), "empty input should return empty");
    }

    // 8. Pure code input (code_ratio > 0.6) returns empty
    #[test]
    fn test_pure_code_returns_empty() {
        let r = Reflector::default();
        let event = make_event(
            "fn main() {\n    let x = 1;\n    let y = 2;\n    println!(\"{}\", x+y);\n}",
            "fn helper() {\n    let a = 10;\n    return a;\n}",
            vec![],
        );
        let bullets = r.reflect(&event, &[]);
        assert!(
            bullets.is_empty(),
            "pure code input (code_ratio > 0.6) should return empty"
        );
    }

    // 9. Long text is processed and content is truncated to max_content_len
    #[test]
    fn test_long_text_truncated() {
        let config = ReflectorConfig {
            max_content_len: 50,
            ..ReflectorConfig::default()
        };
        let r = Reflector::new(config);
        // Build a long user message that triggers error_fix
        let long_text = format!("I got an error: {}", "x".repeat(1000));
        let event = make_event(
            &long_text,
            "Fix this by updating the component",
            vec![],
        );
        let bullets = r.reflect(&event, &[]);
        assert!(!bullets.is_empty(), "should produce bullets for long text");
        for bullet in &bullets {
            assert!(
                bullet.content.len() <= 50,
                "content should be truncated to 50 chars, got {}",
                bullet.content.len()
            );
        }
    }

    // 10. Empty history does not affect rule matching
    #[test]
    fn test_empty_history_no_effect() {
        let r = Reflector::default();
        let event = make_event(
            "I got an error while running the build process",
            "Fix this by checking the dependency versions",
            vec![],
        );
        let with_history = r.reflect(&event, &[]);
        let without_history = r.reflect(&event, &[]);
        assert_eq!(with_history.len(), without_history.len());
    }

    // 11. Reflector::default() is usable
    #[test]
    fn test_reflector_default_usable() {
        let r = Reflector::default();
        let event = make_event("hello", "world", vec![]);
        // Should not panic
        let _ = r.reflect(&event, &[]);
    }

    // 12. Performance: pipeline completes in reasonable time (after warm-up).
    //     In release builds this should be well under 5ms. In debug builds we
    //     allow up to 50ms to account for unoptimized code paths.
    #[test]
    fn test_performance_under_5ms() {
        let r = Reflector::default();
        let event = make_event(
            "I got an error in the config.toml settings file",
            "Fix this by changing the config value in the settings panel",
            vec!["cargo"],
        );
        let history: Vec<InteractionEvent> = (0..5)
            .map(|i| make_event(&format!("past message {i}"), &format!("past reply {i}"), vec![]))
            .collect();

        // Warm up lazy-compiled regexes with a throwaway call.
        let _ = r.reflect(&event, &history);

        let start = std::time::Instant::now();
        let _bullets = r.reflect(&event, &history);
        let elapsed = start.elapsed();

        // Use a generous limit for debug builds; release builds are ~10x faster.
        let limit_ms: u128 = if cfg!(debug_assertions) { 50 } else { 5 };
        assert!(
            elapsed.as_millis() < limit_ms,
            "pipeline should complete in < {limit_ms}ms, took {}ms",
            elapsed.as_millis()
        );
    }

    // 13. ReflectorConfig::default() values
    #[test]
    fn test_config_defaults() {
        let cfg = ReflectorConfig::default();
        assert_eq!(cfg.score_threshold, 30);
        assert!((cfg.distill_bonus - 0.0).abs() < f64::EPSILON);
        assert_eq!(cfg.max_content_len, 500);
        assert_eq!(cfg.max_code_lines, 3);
        assert!(cfg.custom_privacy_patterns.is_empty());
    }

    // 14. Custom privacy patterns are applied
    #[test]
    fn test_custom_privacy_patterns_applied() {
        let config = ReflectorConfig {
            custom_privacy_patterns: vec![CustomPattern {
                name: "ticket".to_string(),
                regex_str: r"TICKET-\d+".to_string(),
                replacement: "[REDACTED:TICKET]".to_string(),
            }],
            ..ReflectorConfig::default()
        };
        let r = Reflector::new(config);
        let event = make_event(
            "I got an error on TICKET-42 while running the build",
            "Fix this by checking the TICKET-42 dependency",
            vec![],
        );
        let bullets = r.reflect(&event, &[]);
        assert!(!bullets.is_empty(), "should produce bullets");
        for bullet in &bullets {
            assert!(
                !bullet.content.contains("TICKET-42"),
                "custom pattern should redact TICKET-42 from content"
            );
        }
    }

    // 15. Bullets carry correct metadata
    #[test]
    fn test_bullets_carry_metadata() {
        let r = Reflector::default();
        let event = make_event(
            "I got an error while running the build process",
            "Fix this by checking the dependency versions",
            vec![],
        );
        let bullets = r.reflect(&event, &[]);
        assert!(!bullets.is_empty());
        for bullet in &bullets {
            assert!(bullet.metadata.contains_key("rule_name"));
            assert!(bullet.metadata.contains_key("code_ratio"));
            assert!(bullet.metadata.contains_key("filtered_items_count"));
            assert!(bullet.embedding.is_none());
            assert_eq!(
                bullet.source_type,
                memorus_core::models::SourceType::Interaction
            );
        }
    }

    // 16. Distill bonus affects scoring
    #[test]
    fn test_distill_bonus_affects_scoring() {
        // With a high threshold and no bonus, a borderline event might not pass.
        // With a bonus, it should.
        let config_no_bonus = ReflectorConfig {
            score_threshold: 60,
            distill_bonus: 0.0,
            ..ReflectorConfig::default()
        };
        let config_with_bonus = ReflectorConfig {
            score_threshold: 60,
            distill_bonus: 20.0,
            ..ReflectorConfig::default()
        };
        let r_no = Reflector::new(config_no_bonus);
        let r_yes = Reflector::new(config_with_bonus);

        let event = make_event(
            "I got an error in the config.toml settings",
            "Fix this by changing the config value",
            vec![],
        );
        let bullets_no = r_no.reflect(&event, &[]);
        let bullets_yes = r_yes.reflect(&event, &[]);

        // With bonus, we should get at least as many (or more) bullets
        assert!(
            bullets_yes.len() >= bullets_no.len(),
            "distill bonus should help more candidates pass threshold"
        );
    }

    // 17. ReflectorConfig default includes LLM fields
    #[test]
    fn test_config_defaults_llm_fields() {
        let cfg = ReflectorConfig::default();
        assert_eq!(cfg.llm_timeout_ms, 5000);
        assert_eq!(cfg.max_bullets_per_llm, 10);
    }

    // -----------------------------------------------------------------------
    // AsyncReflector tests (require tokio runtime)
    // -----------------------------------------------------------------------

    use std::sync::Arc;
    use async_trait::async_trait;
    use memorus_core::traits::{
        LlmProvider, LlmResponse, Message, ToolChoice, ToolDefinition,
    };

    /// Mock LLM that returns a valid JSON array of bullets.
    struct MockLlm {
        response: String,
    }

    impl MockLlm {
        fn with_response(response: &str) -> Self {
            Self { response: response.to_string() }
        }

        fn valid_bullets() -> Self {
            Self::with_response(
                r#"[{"content":"When build fails, check dependency versions","category":"method","tags":["cargo"],"confidence":0.85}]"#,
            )
        }
    }

    #[async_trait]
    impl LlmProvider for MockLlm {
        async fn generate_response(
            &self,
            _messages: &[Message],
            _tools: Option<&[ToolDefinition]>,
            _tool_choice: Option<ToolChoice>,
        ) -> memorus_core::error::Result<LlmResponse> {
            Ok(LlmResponse::Text(self.response.clone()))
        }
        fn model(&self) -> &str { "mock" }
    }

    /// Mock LLM that always fails.
    struct FailingLlm;

    #[async_trait]
    impl LlmProvider for FailingLlm {
        async fn generate_response(
            &self,
            _messages: &[Message],
            _tools: Option<&[ToolDefinition]>,
            _tool_choice: Option<ToolChoice>,
        ) -> memorus_core::error::Result<LlmResponse> {
            Err(memorus_core::error::MemoryError::LlmError {
                source: None,
                message: "mock failure".to_string(),
            })
        }
        fn model(&self) -> &str { "failing-mock" }
    }

    /// Mock LLM that sleeps longer than the timeout.
    struct SlowLlm;

    #[async_trait]
    impl LlmProvider for SlowLlm {
        async fn generate_response(
            &self,
            _messages: &[Message],
            _tools: Option<&[ToolDefinition]>,
            _tool_choice: Option<ToolChoice>,
        ) -> memorus_core::error::Result<LlmResponse> {
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
            Ok(LlmResponse::Text("[]".to_string()))
        }
        fn model(&self) -> &str { "slow-mock" }
    }

    // 18. AsyncReflector Rules mode works identically to sync Reflector
    #[tokio::test]
    async fn test_async_rules_mode() {
        let config = ReflectorConfig {
            mode: ReflectorMode::Rules,
            ..ReflectorConfig::default()
        };
        let ar = AsyncReflector::new(config, None);
        let event = make_event(
            "I got an error when running the build",
            "You can fix this by updating the dependency version",
            vec![],
        );
        let bullets = ar.reflect(&event, &[]).await;
        assert!(!bullets.is_empty(), "rules mode should produce bullets");
    }

    // 19. LLM mode with valid provider returns LLM bullets
    #[tokio::test]
    async fn test_async_llm_mode_success() {
        let config = ReflectorConfig {
            mode: ReflectorMode::Llm,
            ..ReflectorConfig::default()
        };
        let llm: Arc<dyn LlmProvider> = Arc::new(MockLlm::valid_bullets());
        let ar = AsyncReflector::new(config, Some(llm));
        let event = make_event(
            "build failed due to dependency",
            "update the dependency version",
            vec![],
        );
        let bullets = ar.reflect(&event, &[]).await;
        assert!(!bullets.is_empty(), "LLM mode should return bullets");
        assert_eq!(bullets[0].content, "When build fails, check dependency versions");
    }

    // 19b. LLM-produced bullet content must be sanitized before return (R-ACE-1-1).
    #[tokio::test]
    async fn test_async_llm_mode_sanitizes_secrets() {
        let config = ReflectorConfig {
            mode: ReflectorMode::Llm,
            ..ReflectorConfig::default()
        };
        // The LLM returns a bullet whose content embeds an API key.
        let llm: Arc<dyn LlmProvider> = Arc::new(MockLlm::with_response(
            r#"[{"content":"Set the key to sk-abc123def456ghi789jkl012mno345pqr678","category":"method","tags":[],"confidence":0.9}]"#,
        ));
        let ar = AsyncReflector::new(config, Some(llm));
        let event = make_event("how to auth", "use the api key", vec![]);
        let bullets = ar.reflect(&event, &[]).await;
        assert!(!bullets.is_empty(), "LLM mode should return bullets");
        assert!(
            !bullets[0].content.contains("sk-abc123"),
            "raw secret leaked from LLM bullet: {}",
            bullets[0].content
        );
    }

    // 20. LLM mode with no provider falls back to rules
    #[tokio::test]
    async fn test_async_llm_mode_no_provider_fallback() {
        let config = ReflectorConfig {
            mode: ReflectorMode::Llm,
            ..ReflectorConfig::default()
        };
        let ar = AsyncReflector::new(config, None);
        let event = make_event(
            "I got an error when running the build",
            "You can fix this by updating the dependency version",
            vec![],
        );
        let bullets = ar.reflect(&event, &[]).await;
        // Should fallback to rules and still produce bullets
        assert!(!bullets.is_empty(), "should fallback to rules");
    }

    // 21. LLM mode with failing provider falls back to rules
    #[tokio::test]
    async fn test_async_llm_mode_error_fallback() {
        let config = ReflectorConfig {
            mode: ReflectorMode::Llm,
            ..ReflectorConfig::default()
        };
        let llm: Arc<dyn LlmProvider> = Arc::new(FailingLlm);
        let ar = AsyncReflector::new(config, Some(llm));
        let event = make_event(
            "I got an error when running the build",
            "You can fix this by updating the dependency version",
            vec![],
        );
        let bullets = ar.reflect(&event, &[]).await;
        assert!(!bullets.is_empty(), "should fallback to rules on LLM error");
    }

    // 22. Hybrid mode produces merged results
    #[tokio::test]
    async fn test_async_hybrid_mode_success() {
        let config = ReflectorConfig {
            mode: ReflectorMode::Hybrid,
            ..ReflectorConfig::default()
        };
        let llm: Arc<dyn LlmProvider> = Arc::new(MockLlm::valid_bullets());
        let ar = AsyncReflector::new(config, Some(llm));
        let event = make_event(
            "I got an error when running the build",
            "You can fix this by updating the dependency version",
            vec![],
        );
        let bullets = ar.reflect(&event, &[]).await;
        assert!(!bullets.is_empty(), "hybrid mode should produce bullets");
    }

    // 23. Hybrid mode with no provider falls back to rules
    #[tokio::test]
    async fn test_async_hybrid_mode_no_provider_fallback() {
        let config = ReflectorConfig {
            mode: ReflectorMode::Hybrid,
            ..ReflectorConfig::default()
        };
        let ar = AsyncReflector::new(config, None);
        let event = make_event(
            "I got an error when running the build",
            "You can fix this by updating the dependency version",
            vec![],
        );
        let bullets = ar.reflect(&event, &[]).await;
        assert!(!bullets.is_empty(), "should fallback to rules");
    }

    // 24. Hybrid mode with LLM timeout falls back to rules
    #[tokio::test]
    async fn test_async_hybrid_mode_timeout_fallback() {
        let config = ReflectorConfig {
            mode: ReflectorMode::Hybrid,
            llm_timeout_ms: 50, // very short timeout
            ..ReflectorConfig::default()
        };
        let llm: Arc<dyn LlmProvider> = Arc::new(SlowLlm);
        let ar = AsyncReflector::new(config, Some(llm));
        let event = make_event(
            "I got an error when running the build",
            "You can fix this by updating the dependency version",
            vec![],
        );
        let bullets = ar.reflect(&event, &[]).await;
        // Should get rules results due to LLM timeout
        assert!(!bullets.is_empty(), "should fallback to rules on timeout");
    }

    // 25. Hybrid mode with failing LLM falls back to rules
    #[tokio::test]
    async fn test_async_hybrid_mode_llm_error_fallback() {
        let config = ReflectorConfig {
            mode: ReflectorMode::Hybrid,
            ..ReflectorConfig::default()
        };
        let llm: Arc<dyn LlmProvider> = Arc::new(FailingLlm);
        let ar = AsyncReflector::new(config, Some(llm));
        let event = make_event(
            "I got an error when running the build",
            "You can fix this by updating the dependency version",
            vec![],
        );
        let bullets = ar.reflect(&event, &[]).await;
        assert!(!bullets.is_empty(), "should fallback to rules on LLM error");
    }

    // -- Async execution mode ------------------------------------------------

    #[test]
    fn test_exec_mode_default_is_sync() {
        let config = ReflectorConfig::default();
        assert!(matches!(config.exec_mode, ReflectorExecMode::Sync));
    }

    #[tokio::test]
    async fn test_reflect_background_delivers_results() {
        let config = ReflectorConfig::default();
        let ar = Arc::new(AsyncReflector::new(config, None));

        let event = make_event(
            "I got an error when running the build",
            "You can fix this by updating the dependency version",
            vec![],
        );

        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        ar.reflect_background(event, vec![], tx);

        // Should receive results within a reasonable time
        let results = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            rx.recv(),
        )
        .await
        .expect("should receive within timeout")
        .expect("channel should not be closed");

        assert!(!results.is_empty(), "background reflect should produce bullets");
    }
}
