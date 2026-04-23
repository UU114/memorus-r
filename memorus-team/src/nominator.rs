//! Nominator: Auto-detect and nominate high-quality local knowledge to the team pool.
//!
//! The Nominator pipeline scans local bullets for high-quality candidates
//! (based on recall count and instructivity score thresholds), sanitizes them
//! through the [`Redactor`] pipeline, and uploads them via [`AceSyncClient`].
//!
//! ## Features
//!
//! - **Configurable thresholds**: `recall_count >= threshold_recall` and
//!   `instructivity_score >= threshold_score`.
//! - **Per-session limit**: At most `max_per_session` nominations per session.
//! - **Never-nominate list**: Users can permanently exclude bullets by hash.
//! - **Silent mode**: Uses [`AutoApproveCallback`] for automatic Redactor L2 approval.
//! - **Deduplication**: Already-nominated hashes are tracked and skipped.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use memorus_core::error::MemoryError;
use memorus_core::models::bullet::BulletMetadata;
use memorus_core::purpose::{
    cosine_similarity, purpose_text_for_embedding, tokenize, tokens_contain, PoolPurpose,
};
use memorus_core::traits::llm_provider::LlmProvider;

use crate::redactor::{Redactor, RedactorConfig, ReviewCallback};
use crate::sync_client::AceSyncClient;

/// Configuration for the [`Nominator`] pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NominatorConfig {
    /// Minimum recall count for a bullet to be considered a candidate.
    pub threshold_recall: u32,
    /// Minimum instructivity score (0.0 - 255.0) for a bullet to be considered.
    pub threshold_score: f64,
    /// Use silent mode (auto-approve Redactor L2).
    pub silent: bool,
    /// Maximum nominations allowed per session.
    pub max_per_session: u32,
}

impl Default for NominatorConfig {
    fn default() -> Self {
        Self {
            threshold_recall: 10,
            threshold_score: 80.0,
            silent: false,
            max_per_session: 1,
        }
    }
}

/// Payload sent to the team pool when a bullet is nominated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NominationPayload {
    /// Redacted content (sanitized by the Redactor pipeline).
    pub content: String,
    /// Tags from the original bullet.
    pub tags: Vec<String>,
    /// Category derived from the bullet's section.
    pub category: String,
    /// Original instructivity score (cast to f64).
    pub original_score: f64,
    /// How many times the bullet has been recalled.
    pub recall_count: u32,
}

/// Auto-detects high-quality local knowledge and nominates it to the team pool.
///
/// Nominations pass through the [`Redactor`] three-layer sanitization pipeline
/// before being uploaded via [`AceSyncClient::push_nomination`].
pub struct Nominator {
    config: NominatorConfig,
    redactor: Redactor,
    /// Hashes of bullets that have already been nominated (persistent).
    nominated_hashes: HashSet<String>,
    /// Hashes of bullets the user has permanently excluded (persistent).
    never_nominate: HashSet<String>,
    /// Number of nominations made in the current session.
    session_nomination_count: u32,
}

impl Nominator {
    /// Create a new Nominator with the given configuration.
    ///
    /// The Redactor is configured with `silent_auto_approve` matching
    /// `config.silent`, and LLM generalization disabled (nominations
    /// preserve the original knowledge structure).
    pub fn new(config: NominatorConfig) -> Self {
        let redactor_config = RedactorConfig {
            llm_generalize: false,
            silent_auto_approve: config.silent,
        };
        Self {
            config,
            redactor: Redactor::new(redactor_config),
            nominated_hashes: HashSet::new(),
            never_nominate: HashSet::new(),
            session_nomination_count: 0,
        }
    }

    /// Scan bullets for candidates and nominate the best one.
    ///
    /// Returns `Ok(Some(payload))` if a nomination was made, `Ok(None)` if
    /// no candidate was found or the session limit was reached, or `Err` on
    /// unrecoverable errors.
    ///
    /// The "best" candidate is the one with the highest instructivity score
    /// among all eligible bullets (above thresholds, not already nominated,
    /// not in the never-nominate list).
    pub async fn scan_and_nominate(
        &mut self,
        bullets: &[BulletMetadata],
        reviewer: &dyn ReviewCallback,
        llm: Option<&dyn LlmProvider>,
        sync_client: &AceSyncClient,
        team_id: &str,
    ) -> Result<Option<NominationPayload>, MemoryError> {
        // Check per-session limit
        if self.session_nomination_count >= self.config.max_per_session {
            tracing::debug!(
                count = self.session_nomination_count,
                max = self.config.max_per_session,
                "session nomination limit reached"
            );
            return Ok(None);
        }

        // Find the best candidate (highest instructivity_score among eligible)
        let best = bullets
            .iter()
            .filter(|b| self.is_candidate(b))
            .max_by_key(|b| b.instructivity_score);

        let bullet = match best {
            Some(b) => b,
            None => {
                tracing::debug!("no nomination candidates found");
                return Ok(None);
            }
        };

        tracing::debug!(
            hash = %bullet.hash,
            score = bullet.instructivity_score,
            recall_count = bullet.recall_count,
            "found nomination candidate"
        );

        // Run through the Redactor pipeline
        let redacted = self
            .redactor
            .redact(&bullet.content, reviewer, llm)
            .await?;

        let content = match redacted {
            Some(c) => c,
            None => {
                // User rejected via L2 — do NOT mark as nominated so it can
                // be re-evaluated in a future session.
                tracing::info!(
                    hash = %bullet.hash,
                    "nomination rejected by reviewer; not marking as nominated"
                );
                return Ok(None);
            }
        };

        // Build payload
        let payload = NominationPayload {
            content,
            tags: bullet.tags.clone(),
            category: format!("{:?}", bullet.section),
            original_score: bullet.instructivity_score as f64,
            recall_count: bullet.recall_count,
        };

        // Upload via sync client
        sync_client.push_nomination(team_id, &payload).await?;

        // Mark as nominated and increment session counter
        self.nominated_hashes.insert(bullet.hash.clone());
        self.session_nomination_count += 1;

        tracing::info!(
            hash = %bullet.hash,
            category = %payload.category,
            "nomination uploaded successfully"
        );

        Ok(Some(payload))
    }

    /// Mark a bullet hash as permanently excluded from nomination.
    pub fn never_nominate(&mut self, hash: &str) {
        self.never_nominate.insert(hash.to_string());
    }

    /// Check if a bullet meets the nomination criteria.
    fn is_candidate(&self, bullet: &BulletMetadata) -> bool {
        // Must meet recall threshold
        if bullet.recall_count < self.config.threshold_recall {
            return false;
        }

        // Must meet score threshold
        if (bullet.instructivity_score as f64) < self.config.threshold_score {
            return false;
        }

        // Must not be already nominated
        if self.nominated_hashes.contains(&bullet.hash) {
            return false;
        }

        // Must not be in the never-nominate list
        if self.never_nominate.contains(&bullet.hash) {
            return false;
        }

        true
    }

    /// Reset session state. Call at the start of each session.
    pub fn reset_session(&mut self) {
        self.session_nomination_count = 0;
    }

    /// Get the number of already-nominated hashes.
    pub fn nominated_count(&self) -> usize {
        self.nominated_hashes.len()
    }

    /// Get the number of never-nominate hashes.
    pub fn never_nominate_count(&self) -> usize {
        self.never_nominate.len()
    }

    /// Load previously nominated hashes (for persistence restoration).
    pub fn load_nominated(&mut self, hashes: Vec<String>) {
        self.nominated_hashes.extend(hashes);
    }

    /// Load previously saved never-nominate hashes (for persistence restoration).
    pub fn load_never_nominate(&mut self, hashes: Vec<String>) {
        self.never_nominate.extend(hashes);
    }
}

// ---------------------------------------------------------------------------
// Purpose-based nomination gate (STORY-R098)
// ---------------------------------------------------------------------------

/// Callable that embeds a single string into a dense vector. Provided by
/// callers so the nominator does not depend on a specific embedding backend.
pub type PurposeEmbedFn<'a> = &'a dyn Fn(&str) -> Vec<f32>;

/// Decide whether a local bullet is a plausible nomination for a team pool.
///
/// Computes `cosine(bullet.embedding, embed(team_purpose.intent_body + keywords))`
/// via the provided `embed_fn` and returns `true` iff the similarity is
/// above `threshold_override` (or `team_purpose.nominate_threshold` if the
/// override is `None`).
///
/// Fallbacks (never panics):
///   - `team_purpose` is `None` or empty → accept (`true`).
///   - `bullet.embedding` missing / dimension mismatch / `embed_fn` `None` →
///     Unicode token-overlap fallback: any keyword hit accepts; otherwise
///     `intent_body` token overlap ratio must meet the threshold.
pub fn should_nominate(
    bullet: &BulletMetadata,
    team_purpose: Option<&PoolPurpose>,
    embed_fn: Option<PurposeEmbedFn<'_>>,
    threshold_override: Option<f64>,
) -> bool {
    let Some(purpose) = team_purpose else {
        // No purpose signal → do not block.
        return true;
    };
    if purpose.is_empty() {
        return true;
    }

    let threshold = threshold_override.unwrap_or(purpose.nominate_threshold);

    // Embedding-based cosine similarity path.
    if let Some(bullet_emb) = bullet.embedding.as_ref() {
        if let Some(embed) = embed_fn {
            let purpose_text = purpose_text_for_embedding(purpose);
            if !purpose_text.is_empty() {
                let purpose_emb = embed(&purpose_text);
                if purpose_emb.len() == bullet_emb.len() && !purpose_emb.is_empty() {
                    let a: Vec<f64> = bullet_emb.iter().map(|x| *x as f64).collect();
                    let b: Vec<f64> = purpose_emb.iter().map(|x| *x as f64).collect();
                    let sim = cosine_similarity(&a, &b);
                    tracing::debug!(
                        cosine = sim,
                        threshold = threshold,
                        "should_nominate: cosine decision"
                    );
                    return sim >= threshold;
                }
            }
        }
    }

    // Token-overlap fallback.
    let content_tokens = tokenize(&bullet.content);
    if content_tokens.is_empty() {
        return false;
    }
    if tokens_contain(&purpose.keywords, &content_tokens) {
        return true;
    }
    let intent_tokens = tokenize(&purpose.intent_body);
    if intent_tokens.is_empty() {
        return false;
    }
    let overlap = intent_tokens
        .iter()
        .filter(|t| content_tokens.contains(*t))
        .count() as f64
        / intent_tokens.len() as f64;
    tracing::debug!(
        overlap = overlap,
        threshold = threshold,
        "should_nominate: token-overlap fallback"
    );
    overlap >= threshold
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use crate::redactor::AutoApproveCallback;
    use memorus_core::models::bullet::Section;

    // -- Mock ReviewCallback that always rejects --

    struct RejectCallback;

    #[async_trait]
    impl ReviewCallback for RejectCallback {
        async fn review(
            &self,
            _original: &str,
            _redacted: &str,
        ) -> Result<crate::redactor::ReviewResult, MemoryError> {
            Ok(crate::redactor::ReviewResult::Reject)
        }
    }

    // -- Helpers --

    fn make_bullet(content: &str, score: u8, recall_count: u32) -> BulletMetadata {
        let mut b = BulletMetadata::new(content.to_string());
        b.instructivity_score = score;
        b.recall_count = recall_count;
        b.tags = vec!["rust".to_string(), "testing".to_string()];
        b.section = Section::Commands;
        b
    }

    fn make_sync_client() -> AceSyncClient {
        AceSyncClient::new("https://ace.example.com".to_string(), None)
    }

    // -- Candidate detection tests --

    #[test]
    fn candidate_above_thresholds() {
        let nominator = Nominator::new(NominatorConfig::default());
        let bullet = make_bullet("Use cargo test", 90, 15);
        assert!(nominator.is_candidate(&bullet));
    }

    #[test]
    fn candidate_below_recall_threshold() {
        let nominator = Nominator::new(NominatorConfig::default());
        // recall_count = 5, threshold = 10
        let bullet = make_bullet("Use cargo test", 90, 5);
        assert!(!nominator.is_candidate(&bullet));
    }

    #[test]
    fn candidate_below_score_threshold() {
        let nominator = Nominator::new(NominatorConfig::default());
        // score = 50, threshold = 80.0
        let bullet = make_bullet("Use cargo test", 50, 15);
        assert!(!nominator.is_candidate(&bullet));
    }

    #[test]
    fn candidate_at_exact_thresholds() {
        let config = NominatorConfig {
            threshold_recall: 10,
            threshold_score: 80.0,
            ..Default::default()
        };
        let nominator = Nominator::new(config);
        let bullet = make_bullet("Use cargo test", 80, 10);
        assert!(nominator.is_candidate(&bullet));
    }

    #[test]
    fn candidate_both_below_thresholds() {
        let nominator = Nominator::new(NominatorConfig::default());
        let bullet = make_bullet("Use cargo test", 50, 5);
        assert!(!nominator.is_candidate(&bullet));
    }

    // -- Never-nominate exclusion --

    #[test]
    fn never_nominate_excludes_bullet() {
        let mut nominator = Nominator::new(NominatorConfig::default());
        let bullet = make_bullet("Use cargo test", 90, 15);
        nominator.never_nominate(&bullet.hash);
        assert!(!nominator.is_candidate(&bullet));
    }

    #[test]
    fn never_nominate_count_tracking() {
        let mut nominator = Nominator::new(NominatorConfig::default());
        assert_eq!(nominator.never_nominate_count(), 0);
        nominator.never_nominate("hash1");
        nominator.never_nominate("hash2");
        assert_eq!(nominator.never_nominate_count(), 2);
        // Duplicate should not increase count
        nominator.never_nominate("hash1");
        assert_eq!(nominator.never_nominate_count(), 2);
    }

    // -- Already-nominated exclusion --

    #[test]
    fn already_nominated_excluded() {
        let mut nominator = Nominator::new(NominatorConfig::default());
        let bullet = make_bullet("Use cargo test", 90, 15);
        nominator.nominated_hashes.insert(bullet.hash.clone());
        assert!(!nominator.is_candidate(&bullet));
    }

    // -- Per-session limit --

    #[tokio::test]
    async fn session_limit_enforced() {
        let config = NominatorConfig {
            max_per_session: 1,
            ..Default::default()
        };
        let mut nominator = Nominator::new(config);
        let client = make_sync_client();
        let auto = AutoApproveCallback;

        let bullet1 = make_bullet("Use cargo test --quiet", 90, 15);
        let bullet2 = make_bullet("Use cargo clippy", 95, 20);

        // First nomination should succeed
        let result = nominator
            .scan_and_nominate(&[bullet1.clone()], &auto, None, &client, "team-1")
            .await
            .unwrap();
        assert!(result.is_some());

        // Second nomination should be blocked by session limit
        let result = nominator
            .scan_and_nominate(&[bullet2], &auto, None, &client, "team-1")
            .await
            .unwrap();
        assert!(result.is_none());
    }

    // -- Reset session --

    #[tokio::test]
    async fn reset_session_allows_new_nominations() {
        let config = NominatorConfig {
            max_per_session: 1,
            ..Default::default()
        };
        let mut nominator = Nominator::new(config);
        let client = make_sync_client();
        let auto = AutoApproveCallback;

        let bullet1 = make_bullet("Use cargo test --quiet", 90, 15);
        let bullet2 = make_bullet("Use cargo clippy", 95, 20);

        // First nomination
        let result = nominator
            .scan_and_nominate(&[bullet1.clone()], &auto, None, &client, "team-1")
            .await
            .unwrap();
        assert!(result.is_some());

        // Reset session
        nominator.reset_session();

        // Second nomination should now succeed (different bullet)
        let result = nominator
            .scan_and_nominate(&[bullet2], &auto, None, &client, "team-1")
            .await
            .unwrap();
        assert!(result.is_some());
    }

    // -- Silent mode (AutoApproveCallback) --

    #[tokio::test]
    async fn silent_mode_auto_approves() {
        let config = NominatorConfig {
            silent: true,
            ..Default::default()
        };
        let mut nominator = Nominator::new(config);
        let client = make_sync_client();
        let auto = AutoApproveCallback;

        let bullet = make_bullet("Normal text without PII", 90, 15);
        let result = nominator
            .scan_and_nominate(&[bullet], &auto, None, &client, "team-1")
            .await
            .unwrap();
        assert!(result.is_some());
        let payload = result.unwrap();
        assert_eq!(payload.content, "Normal text without PII");
    }

    // -- User rejection --

    #[tokio::test]
    async fn user_rejection_not_marked_nominated() {
        let mut nominator = Nominator::new(NominatorConfig::default());
        let client = make_sync_client();
        let reject = RejectCallback;

        let bullet = make_bullet("Some knowledge", 90, 15);
        let hash = bullet.hash.clone();

        let result = nominator
            .scan_and_nominate(&[bullet], &reject, None, &client, "team-1")
            .await
            .unwrap();
        // Should return None (rejected)
        assert!(result.is_none());

        // Should NOT be marked as nominated, so it can be re-evaluated
        assert!(!nominator.nominated_hashes.contains(&hash));
        assert_eq!(nominator.nominated_count(), 0);
    }

    // -- Successful nomination flow --

    #[tokio::test]
    async fn successful_nomination_full_flow() {
        let mut nominator = Nominator::new(NominatorConfig::default());
        let client = make_sync_client();
        let auto = AutoApproveCallback;

        let bullet = make_bullet("Normal text for nomination", 95, 20);
        let hash = bullet.hash.clone();

        let result = nominator
            .scan_and_nominate(&[bullet], &auto, None, &client, "team-1")
            .await
            .unwrap();

        assert!(result.is_some());
        let payload = result.unwrap();
        assert_eq!(payload.content, "Normal text for nomination");
        assert_eq!(payload.tags, vec!["rust", "testing"]);
        assert_eq!(payload.category, "Commands");
        assert!((payload.original_score - 95.0).abs() < f64::EPSILON);
        assert_eq!(payload.recall_count, 20);

        // Should be marked as nominated
        assert!(nominator.nominated_hashes.contains(&hash));
        assert_eq!(nominator.nominated_count(), 1);
    }

    // -- Best candidate selection --

    #[tokio::test]
    async fn selects_highest_score_candidate() {
        let mut nominator = Nominator::new(NominatorConfig::default());
        let client = make_sync_client();
        let auto = AutoApproveCallback;

        let bullet_low = make_bullet("Low score bullet", 85, 15);
        let bullet_high = make_bullet("High score bullet", 99, 15);
        let bullet_mid = make_bullet("Mid score bullet", 90, 15);

        let result = nominator
            .scan_and_nominate(
                &[bullet_low, bullet_high, bullet_mid],
                &auto,
                None,
                &client,
                "team-1",
            )
            .await
            .unwrap();

        assert!(result.is_some());
        let payload = result.unwrap();
        assert!((payload.original_score - 99.0).abs() < f64::EPSILON);
    }

    // -- No candidates --

    #[tokio::test]
    async fn no_candidates_returns_none() {
        let mut nominator = Nominator::new(NominatorConfig::default());
        let client = make_sync_client();
        let auto = AutoApproveCallback;

        // All bullets below thresholds
        let bullets = vec![
            make_bullet("Low score", 50, 5),
            make_bullet("Also low", 60, 3),
        ];

        let result = nominator
            .scan_and_nominate(&bullets, &auto, None, &client, "team-1")
            .await
            .unwrap();
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn empty_bullets_returns_none() {
        let mut nominator = Nominator::new(NominatorConfig::default());
        let client = make_sync_client();
        let auto = AutoApproveCallback;

        let result = nominator
            .scan_and_nominate(&[], &auto, None, &client, "team-1")
            .await
            .unwrap();
        assert!(result.is_none());
    }

    // -- Persistence load/restore --

    #[test]
    fn load_nominated_hashes() {
        let mut nominator = Nominator::new(NominatorConfig::default());
        nominator.load_nominated(vec!["hash1".to_string(), "hash2".to_string()]);
        assert_eq!(nominator.nominated_count(), 2);

        let bullet = make_bullet("test", 90, 15);
        // If bullet hash matches loaded hash, it should be excluded
        nominator.load_nominated(vec![bullet.hash.clone()]);
        assert!(!nominator.is_candidate(&bullet));
    }

    #[test]
    fn load_never_nominate_hashes() {
        let mut nominator = Nominator::new(NominatorConfig::default());
        nominator.load_never_nominate(vec!["hash1".to_string(), "hash2".to_string()]);
        assert_eq!(nominator.never_nominate_count(), 2);

        let bullet = make_bullet("test", 90, 15);
        nominator.load_never_nominate(vec![bullet.hash.clone()]);
        assert!(!nominator.is_candidate(&bullet));
    }

    // -- Default config --

    #[test]
    fn default_config_values() {
        let config = NominatorConfig::default();
        assert_eq!(config.threshold_recall, 10);
        assert!((config.threshold_score - 80.0).abs() < f64::EPSILON);
        assert!(!config.silent);
        assert_eq!(config.max_per_session, 1);
    }

    // -- Config serialization --

    #[test]
    fn config_serde_roundtrip() {
        let config = NominatorConfig {
            threshold_recall: 20,
            threshold_score: 90.0,
            silent: true,
            max_per_session: 3,
        };
        let json = serde_json::to_string(&config).unwrap();
        let deserialized: NominatorConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.threshold_recall, 20);
        assert!((deserialized.threshold_score - 90.0).abs() < f64::EPSILON);
        assert!(deserialized.silent);
        assert_eq!(deserialized.max_per_session, 3);
    }

    // -- Payload serialization --

    #[test]
    fn payload_serde_roundtrip() {
        let payload = NominationPayload {
            content: "Use cargo test --quiet".to_string(),
            tags: vec!["rust".to_string()],
            category: "Commands".to_string(),
            original_score: 95.0,
            recall_count: 20,
        };
        let json = serde_json::to_string(&payload).unwrap();
        let deserialized: NominationPayload = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.content, "Use cargo test --quiet");
        assert_eq!(deserialized.tags, vec!["rust"]);
        assert_eq!(deserialized.category, "Commands");
        assert!((deserialized.original_score - 95.0).abs() < f64::EPSILON);
        assert_eq!(deserialized.recall_count, 20);
    }

    // -- should_nominate (STORY-R098) ---------------------------------------

    fn bullet_with_embedding(content: &str, emb: Vec<f32>) -> BulletMetadata {
        let mut b = BulletMetadata::new(content.to_string());
        b.embedding = Some(emb);
        b
    }

    #[test]
    fn should_nominate_accepts_when_purpose_none() {
        let bullet = make_bullet("anything", 80, 10);
        assert!(should_nominate(&bullet, None, None, None));
    }

    #[test]
    fn should_nominate_accepts_when_purpose_empty() {
        let bullet = make_bullet("anything", 80, 10);
        let p = PoolPurpose::default();
        assert!(should_nominate(&bullet, Some(&p), None, None));
    }

    #[test]
    fn should_nominate_cosine_above_threshold() {
        let bullet = bullet_with_embedding("Rust perf tricks", vec![1.0, 0.0, 0.0]);
        let purpose = PoolPurpose {
            intent_body: "Rust pool".into(),
            keywords: vec!["rust".into()],
            nominate_threshold: 0.9,
            ..Default::default()
        };
        let embed_fn: &dyn Fn(&str) -> Vec<f32> = &|_t| vec![1.0, 0.0, 0.0];
        assert!(should_nominate(&bullet, Some(&purpose), Some(embed_fn), None));
    }

    #[test]
    fn should_nominate_cosine_below_threshold() {
        let bullet = bullet_with_embedding("Rust perf tricks", vec![1.0, 0.0]);
        let purpose = PoolPurpose {
            intent_body: "Rust pool".into(),
            nominate_threshold: 0.9,
            ..Default::default()
        };
        let embed_fn: &dyn Fn(&str) -> Vec<f32> = &|_t| vec![0.0, 1.0];
        assert!(!should_nominate(&bullet, Some(&purpose), Some(embed_fn), None));
    }

    #[test]
    fn should_nominate_fallback_keyword_hit() {
        let bullet = make_bullet("Rust async runtime tips", 80, 10);
        let purpose = PoolPurpose {
            keywords: vec!["rust".into()],
            intent_body: "backend".into(),
            ..Default::default()
        };
        assert!(should_nominate(&bullet, Some(&purpose), None, None));
    }

    #[test]
    fn should_nominate_fallback_token_overlap_passes() {
        let bullet = make_bullet("backend service deploy", 80, 10);
        let purpose = PoolPurpose {
            intent_body: "backend service".into(),
            nominate_threshold: 0.5,
            ..Default::default()
        };
        assert!(should_nominate(&bullet, Some(&purpose), None, None));
    }

    #[test]
    fn should_nominate_fallback_rejects_no_overlap() {
        let bullet = make_bullet("frontend ui tweaks", 80, 10);
        let purpose = PoolPurpose {
            keywords: vec!["rust".into()],
            intent_body: "backend service".into(),
            ..Default::default()
        };
        assert!(!should_nominate(&bullet, Some(&purpose), None, None));
    }

    // -- push_nomination stub --

    #[tokio::test]
    async fn push_nomination_stub_succeeds() {
        let client = make_sync_client();
        let payload = NominationPayload {
            content: "Test content".to_string(),
            tags: vec!["rust".to_string()],
            category: "Commands".to_string(),
            original_score: 90.0,
            recall_count: 10,
        };
        let result = client.push_nomination("team-1", &payload).await;
        assert!(result.is_ok());
    }
}
