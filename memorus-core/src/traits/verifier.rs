//! Verifier trait: checks Bullet anchors against the live filesystem.
//!
//! The Verifier consumes a slice of [`BulletMetadata`] and returns one
//! [`VerificationOutcome`] per bullet describing the current
//! [`VerifiedStatus`] plus the config-derived `trust_score`. The concrete
//! `FileSystemVerifier` lives in `memorus-providers` so this crate stays free
//! of filesystem-walking code.
//!
//! Implementations are pure: they MUST NOT mutate the input bullets and MUST
//! NOT persist anything back into the vector store. The retrieval pipeline
//! (STORY-R102) and CLI verify command (STORY-R105) are responsible for any
//! write-back.

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Mutex;

use crate::error::Result;
use crate::models::bullet::{BulletMetadata, VerifiedStatus};

/// Result of verifying a single bullet's anchors against the filesystem.
///
/// Decoupled from [`BulletMetadata`] — callers decide whether to write the
/// outcome back onto the bullet or attach it transiently to a search result.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VerificationOutcome {
    /// Coarsest status across all anchors (or [`VerifiedStatus::NotApplicable`]
    /// when the bullet has none).
    pub verified_status: VerifiedStatus,
    /// `None` for [`VerifiedStatus::NotApplicable`]; otherwise the
    /// config-driven trust multiplier for the resolved status.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trust_score: Option<f32>,
    /// Wall-clock time at which verification completed.
    pub verified_at: DateTime<Utc>,
}

/// Unified verifier abstraction.
///
/// Implementations check each bullet's [`anchors`](BulletMetadata::anchors)
/// against external state (filesystem, mock, future RPC) and report the
/// resulting [`VerificationOutcome`].
#[async_trait]
pub trait Verifier: Send + Sync {
    /// Verify a single bullet. Equivalent to `verify_many(&[bullet])[0]`.
    async fn verify(&self, bullet: &BulletMetadata) -> Result<VerificationOutcome>;

    /// Verify a batch. Implementations are expected to share work across the
    /// batch (e.g., reading each referenced file at most once).
    async fn verify_many(
        &self,
        bullets: &[BulletMetadata],
    ) -> Result<Vec<VerificationOutcome>>;

    /// Human-readable name of this verifier backend.
    fn name(&self) -> &str;
}

// ---------------------------------------------------------------------------
// MockVerifier — test helper with predefined per-bullet outcomes
// ---------------------------------------------------------------------------

/// Deterministic test verifier: returns a [`VerifiedStatus`] supplied at
/// construction time, keyed by bullet id.
///
/// Bullets without a registered status fall back to
/// [`VerifiedStatus::NotApplicable`] when they have no anchors, otherwise
/// to the constructor-supplied `default_status`. This makes the mock useful
/// for both happy-path retrieval tests and policy tests that need a guaranteed
/// `Stale` or `Unverifiable`.
pub struct MockVerifier {
    overrides: Mutex<HashMap<String, VerifiedStatus>>,
    default_status: VerifiedStatus,
}

impl MockVerifier {
    pub fn new() -> Self {
        Self {
            overrides: Mutex::new(HashMap::new()),
            default_status: VerifiedStatus::Verified,
        }
    }

    /// Set the status returned for bullets without a per-id override.
    pub fn with_default(mut self, status: VerifiedStatus) -> Self {
        self.default_status = status;
        self
    }

    /// Pin a bullet id to a specific status.
    pub fn with_outcome(self, bullet_id: &str, status: VerifiedStatus) -> Self {
        self.overrides
            .lock()
            .expect("mock overrides poisoned")
            .insert(bullet_id.to_string(), status);
        self
    }

    /// STORY-R103 — like [`with_outcome`](Self::with_outcome) but takes
    /// `&self`, letting tests register per-id outcomes after construction
    /// (e.g., after inserting bullets and discovering their generated ids).
    pub fn pin_outcome(&self, bullet_id: &str, status: VerifiedStatus) {
        self.overrides
            .lock()
            .expect("mock overrides poisoned")
            .insert(bullet_id.to_string(), status);
    }

    fn resolve_status(&self, bullet: &BulletMetadata) -> VerifiedStatus {
        if bullet.anchors.is_empty() {
            return VerifiedStatus::NotApplicable;
        }
        let key = bullet.id.to_string();
        let guard = self.overrides.lock().expect("mock overrides poisoned");
        guard.get(&key).copied().unwrap_or(self.default_status)
    }

    fn trust_for(&self, status: VerifiedStatus) -> Option<f32> {
        match status {
            VerifiedStatus::Verified => Some(1.0),
            VerifiedStatus::Stale => Some(0.3),
            VerifiedStatus::Unverifiable => Some(0.7),
            VerifiedStatus::NotApplicable => None,
        }
    }
}

impl Default for MockVerifier {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Verifier for MockVerifier {
    async fn verify(&self, bullet: &BulletMetadata) -> Result<VerificationOutcome> {
        let status = self.resolve_status(bullet);
        Ok(VerificationOutcome {
            verified_status: status,
            trust_score: self.trust_for(status),
            verified_at: Utc::now(),
        })
    }

    async fn verify_many(
        &self,
        bullets: &[BulletMetadata],
    ) -> Result<Vec<VerificationOutcome>> {
        let now = Utc::now();
        Ok(bullets
            .iter()
            .map(|b| {
                let status = self.resolve_status(b);
                VerificationOutcome {
                    verified_status: status,
                    trust_score: self.trust_for(status),
                    verified_at: now,
                }
            })
            .collect())
    }

    fn name(&self) -> &str {
        "mock"
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::bullet::Anchor;
    use chrono::Utc;

    fn anchored_bullet() -> BulletMetadata {
        let text = "fn alpha()";
        let mut b = BulletMetadata::new("alpha".to_string());
        b.anchors.push(Anchor::new(
            "src/a.rs",
            text.to_string(),
            Anchor::compute_hash(text),
            Utc::now(),
        ));
        b
    }

    fn no_anchor_bullet() -> BulletMetadata {
        BulletMetadata::new("no anchors".to_string())
    }

    #[tokio::test]
    async fn mock_verifier_returns_default_verified_for_anchored_bullets() {
        let v = MockVerifier::new();
        let b = anchored_bullet();
        let out = v.verify(&b).await.unwrap();
        assert_eq!(out.verified_status, VerifiedStatus::Verified);
        assert_eq!(out.trust_score, Some(1.0));
    }

    #[tokio::test]
    async fn mock_verifier_returns_not_applicable_when_no_anchors() {
        let v = MockVerifier::new();
        let b = no_anchor_bullet();
        let out = v.verify(&b).await.unwrap();
        assert_eq!(out.verified_status, VerifiedStatus::NotApplicable);
        assert!(out.trust_score.is_none());
    }

    #[tokio::test]
    async fn mock_verifier_with_outcome_pins_specific_id() {
        let b = anchored_bullet();
        let v = MockVerifier::new()
            .with_outcome(&b.id.to_string(), VerifiedStatus::Stale);
        let out = v.verify(&b).await.unwrap();
        assert_eq!(out.verified_status, VerifiedStatus::Stale);
        assert_eq!(out.trust_score, Some(0.3));
    }

    #[tokio::test]
    async fn mock_verifier_with_default_status_applies_to_unmapped_ids() {
        let b = anchored_bullet();
        let v = MockVerifier::new().with_default(VerifiedStatus::Unverifiable);
        let out = v.verify(&b).await.unwrap();
        assert_eq!(out.verified_status, VerifiedStatus::Unverifiable);
        assert_eq!(out.trust_score, Some(0.7));
    }

    #[tokio::test]
    async fn mock_verifier_verify_many_preserves_ordering() {
        let a = anchored_bullet();
        let b = no_anchor_bullet();
        let v = MockVerifier::new()
            .with_outcome(&a.id.to_string(), VerifiedStatus::Stale);
        let outs = v.verify_many(&[a.clone(), b.clone()]).await.unwrap();
        assert_eq!(outs.len(), 2);
        assert_eq!(outs[0].verified_status, VerifiedStatus::Stale);
        assert_eq!(outs[1].verified_status, VerifiedStatus::NotApplicable);
    }

    #[tokio::test]
    async fn mock_verifier_name_is_stable() {
        let v = MockVerifier::new();
        assert_eq!(v.name(), "mock");
    }

    #[tokio::test]
    async fn verifier_outcome_serde_roundtrip() {
        let outcome = VerificationOutcome {
            verified_status: VerifiedStatus::Verified,
            trust_score: Some(1.0),
            verified_at: Utc::now(),
        };
        let json = serde_json::to_string(&outcome).unwrap();
        let restored: VerificationOutcome = serde_json::from_str(&json).unwrap();
        assert_eq!(outcome, restored);
    }

    #[tokio::test]
    async fn verifier_outcome_serde_omits_none_trust_score() {
        let outcome = VerificationOutcome {
            verified_status: VerifiedStatus::NotApplicable,
            trust_score: None,
            verified_at: Utc::now(),
        };
        let json = serde_json::to_string(&outcome).unwrap();
        assert!(!json.contains("trust_score"), "expected omitted: {json}");
    }

    #[tokio::test]
    async fn verifier_trait_is_object_safe_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<Box<dyn Verifier>>();
        assert_sync::<Box<dyn Verifier>>();
    }
}
