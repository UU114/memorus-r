//! Supersede knowledge correction for team bullets.
//!
//! Provides conflict detection between local and team bullets,
//! supersede proposal creation, and routing (urgent vs. normal review).

use std::collections::HashSet;
use std::sync::Arc;

use memorus_core::error::MemoryError;
use memorus_core::models::bullet::BulletMetadata;
use serde::{Deserialize, Serialize};

use crate::sync_client::AceSyncClient;
use crate::types::{TeamBullet, TeamBulletStatus};

// --- Enums ---

/// Priority level for a supersede proposal.
#[derive(Serialize, Deserialize, PartialEq, Eq, Clone, Debug)]
#[serde(rename_all = "lowercase")]
pub enum SupersedePriority {
    /// Goes through governance review (R065).
    Normal,
    /// Bypasses governance, applied immediately.
    Urgent,
}

impl Default for SupersedePriority {
    fn default() -> Self {
        Self::Normal
    }
}

/// Outcome of submitting a supersede proposal.
#[derive(PartialEq, Eq, Clone, Debug)]
pub enum SupersedeResult {
    /// Urgent proposal was applied immediately.
    Applied,
    /// Normal proposal submitted for governance review.
    PendingReview,
}

// --- Structs ---

/// A proposal to supersede (correct) an existing team bullet.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SupersedeProposal {
    /// ID of the TeamBullet being corrected.
    pub origin_id: String,
    /// Corrected content to replace the original.
    pub new_content: String,
    /// Reason for the correction.
    pub reason: String,
    /// Priority determines routing: Normal → review, Urgent → immediate.
    pub priority: SupersedePriority,
    /// Author who proposed the correction.
    pub author_id: String,
}

/// A candidate detected by conflict analysis between local and team bullets.
#[derive(Clone, Debug)]
pub struct SupersedeCandidate {
    /// Content of the local bullet that conflicts.
    pub local_content: String,
    /// Origin ID of the conflicting team bullet.
    pub team_origin_id: String,
    /// Conflict score (0.0 – 1.0); higher means more conflict.
    pub conflict_score: f64,
    /// Human-readable reason for the detected conflict.
    pub detected_reason: String,
}

/// Configuration for the supersede module.
#[derive(Deserialize, Clone, Debug)]
pub struct SupersedeConfig {
    /// Minimum Jaccard similarity to flag a conflict candidate.
    #[serde(default = "default_conflict_threshold")]
    pub conflict_threshold: f64,
    /// Default priority when creating proposals.
    #[serde(default)]
    pub default_priority: SupersedePriority,
    /// Whether urgent proposals are auto-submitted without manual trigger.
    #[serde(default)]
    pub auto_submit_urgent: bool,
}

fn default_conflict_threshold() -> f64 {
    0.8
}

impl Default for SupersedeConfig {
    fn default() -> Self {
        Self {
            conflict_threshold: 0.8,
            default_priority: SupersedePriority::Normal,
            auto_submit_urgent: false,
        }
    }
}

// --- SupersedeManager ---

/// Manages supersede (knowledge correction) workflows.
pub struct SupersedeManager {
    config: SupersedeConfig,
    sync_client: Arc<AceSyncClient>,
    author_id: String,
}

impl SupersedeManager {
    /// Create a new SupersedeManager.
    pub fn new(
        config: SupersedeConfig,
        sync_client: Arc<AceSyncClient>,
        author_id: String,
    ) -> Self {
        Self {
            config,
            sync_client,
            author_id,
        }
    }

    /// Detect supersede candidates by comparing local bullets against team bullets.
    ///
    /// Skips team bullets with `Superseded` status. Returns candidates sorted
    /// by `conflict_score` descending, filtered by `conflict_threshold`.
    pub fn detect_supersede_candidates(
        &self,
        local_bullets: &[BulletMetadata],
        team_bullets: &[TeamBullet],
    ) -> Vec<SupersedeCandidate> {
        let mut candidates = Vec::new();

        for team in team_bullets {
            // Skip already-superseded team bullets.
            if team.status == TeamBulletStatus::Superseded {
                continue;
            }

            let team_id = team
                .origin_id
                .clone()
                .unwrap_or_else(|| team.base.id.to_string());

            for local in local_bullets {
                let score = compute_conflict_score(&local.content, &team.base.content);
                if score >= self.config.conflict_threshold {
                    candidates.push(SupersedeCandidate {
                        local_content: local.content.clone(),
                        team_origin_id: team_id.clone(),
                        conflict_score: score,
                        detected_reason: format!(
                            "Jaccard similarity {:.2} exceeds threshold {:.2}",
                            score, self.config.conflict_threshold
                        ),
                    });
                }
            }
        }

        // Sort by conflict_score descending.
        candidates.sort_by(|a, b| {
            b.conflict_score
                .partial_cmp(&a.conflict_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        candidates
    }

    /// Create a supersede proposal from a detected candidate.
    pub fn create_proposal(
        &self,
        candidate: &SupersedeCandidate,
        new_content: String,
        reason: String,
        priority: Option<SupersedePriority>,
    ) -> SupersedeProposal {
        SupersedeProposal {
            origin_id: candidate.team_origin_id.clone(),
            new_content,
            reason,
            priority: priority.unwrap_or_else(|| self.config.default_priority.clone()),
            author_id: self.author_id.clone(),
        }
    }

    /// Submit a supersede proposal, routing by priority.
    ///
    /// - `Urgent`: pushes immediately via `push_supersede`, then notifies
    ///   re-evaluation (notification failure only logs a warning).
    /// - `Normal`: submits for governance review via `push_supersede_for_review`.
    pub async fn submit_proposal(
        &self,
        team_id: &str,
        proposal: &SupersedeProposal,
    ) -> Result<SupersedeResult, MemoryError> {
        match proposal.priority {
            SupersedePriority::Urgent => {
                self.sync_client
                    .push_supersede(team_id, proposal)
                    .await?;

                // Notification failure is non-blocking.
                if let Err(e) = self
                    .sync_client
                    .notify_re_evaluate(team_id, &proposal.origin_id)
                    .await
                {
                    tracing::warn!(
                        team_id = team_id,
                        origin_id = %proposal.origin_id,
                        error = %e,
                        "notify_re_evaluate failed (non-blocking)"
                    );
                }

                Ok(SupersedeResult::Applied)
            }
            SupersedePriority::Normal => {
                self.sync_client
                    .push_supersede_for_review(team_id, proposal)
                    .await?;
                Ok(SupersedeResult::PendingReview)
            }
        }
    }
}

/// Compute conflict score between two content strings using Jaccard similarity.
///
/// Tokenizes both strings into word sets and returns |intersection| / |union|.
/// This is an MVP approximation; a future version may use vector embeddings.
pub fn compute_conflict_score(local: &str, team: &str) -> f64 {
    let local_words: HashSet<&str> = local.split_whitespace().collect();
    let team_words: HashSet<&str> = team.split_whitespace().collect();

    if local_words.is_empty() && team_words.is_empty() {
        return 1.0;
    }

    let intersection = local_words.intersection(&team_words).count();
    let union = local_words.union(&team_words).count();

    if union == 0 {
        return 0.0;
    }

    intersection as f64 / union as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Enforcement, GovernanceTier};

    /// Helper: create a BulletMetadata with given content.
    fn make_local_bullet(content: &str) -> BulletMetadata {
        BulletMetadata::new(content.to_string())
    }

    /// Helper: create a TeamBullet with given content, status, and origin_id.
    fn make_team_bullet(content: &str, status: TeamBulletStatus, origin_id: Option<&str>) -> TeamBullet {
        let mut tb = TeamBullet::from_bullet(
            BulletMetadata::new(content.to_string()),
            "team-author".to_string(),
            Enforcement::Suggested,
            GovernanceTier::L1Auto,
        );
        tb.status = status;
        tb.origin_id = origin_id.map(|s| s.to_string());
        tb
    }

    /// Helper: build a SupersedeManager with default config.
    fn make_manager() -> SupersedeManager {
        let client = Arc::new(AceSyncClient::new(
            "https://ace.test.com".to_string(),
            None,
        ));
        SupersedeManager::new(SupersedeConfig::default(), client, "test-author".to_string())
    }

    // --- SupersedeProposal construction and serialization ---

    #[test]
    fn test_proposal_construction_and_serialization() {
        let proposal = SupersedeProposal {
            origin_id: "origin-1".to_string(),
            new_content: "corrected content".to_string(),
            reason: "outdated info".to_string(),
            priority: SupersedePriority::Normal,
            author_id: "alice".to_string(),
        };

        let json = serde_json::to_string(&proposal).expect("serialize");
        let deser: SupersedeProposal = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(deser.origin_id, "origin-1");
        assert_eq!(deser.new_content, "corrected content");
        assert_eq!(deser.reason, "outdated info");
        assert_eq!(deser.priority, SupersedePriority::Normal);
        assert_eq!(deser.author_id, "alice");
    }

    // --- SupersedePriority serde ---

    #[test]
    fn test_priority_serde_normal() {
        let json = serde_json::to_string(&SupersedePriority::Normal).expect("serialize");
        assert_eq!(json, r#""normal""#);
        let deser: SupersedePriority = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(deser, SupersedePriority::Normal);
    }

    #[test]
    fn test_priority_serde_urgent() {
        let json = serde_json::to_string(&SupersedePriority::Urgent).expect("serialize");
        assert_eq!(json, r#""urgent""#);
        let deser: SupersedePriority = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(deser, SupersedePriority::Urgent);
    }

    // --- detect_supersede_candidates ---

    #[test]
    fn test_detect_candidates_above_threshold() {
        let mgr = make_manager();
        let local = vec![make_local_bullet("use feature flags for deployments")];
        let team = vec![make_team_bullet(
            "use feature flags for deployments",
            TeamBulletStatus::Approved,
            Some("team-origin-1"),
        )];

        let candidates = mgr.detect_supersede_candidates(&local, &team);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].team_origin_id, "team-origin-1");
        assert!(candidates[0].conflict_score >= 0.8);
    }

    #[test]
    fn test_detect_candidates_skips_superseded() {
        let mgr = make_manager();
        let local = vec![make_local_bullet("use feature flags for deployments")];
        let team = vec![make_team_bullet(
            "use feature flags for deployments",
            TeamBulletStatus::Superseded,
            Some("team-origin-2"),
        )];

        let candidates = mgr.detect_supersede_candidates(&local, &team);
        assert!(candidates.is_empty(), "superseded bullets should be skipped");
    }

    #[test]
    fn test_detect_candidates_below_threshold() {
        let mgr = make_manager();
        let local = vec![make_local_bullet("rust async programming patterns")];
        let team = vec![make_team_bullet(
            "python data science workflow best practices",
            TeamBulletStatus::Approved,
            Some("team-origin-3"),
        )];

        let candidates = mgr.detect_supersede_candidates(&local, &team);
        assert!(candidates.is_empty(), "dissimilar content should not generate candidates");
    }

    #[test]
    fn test_detect_candidates_sorted_descending() {
        let mut config = SupersedeConfig::default();
        config.conflict_threshold = 0.1; // Lower threshold to get multiple candidates
        let client = Arc::new(AceSyncClient::new(
            "https://ace.test.com".to_string(),
            None,
        ));
        let mgr = SupersedeManager::new(config, client, "test-author".to_string());

        let local = vec![make_local_bullet("alpha beta gamma delta")];
        let team = vec![
            make_team_bullet("alpha beta", TeamBulletStatus::Approved, Some("low-match")),
            make_team_bullet("alpha beta gamma delta", TeamBulletStatus::Approved, Some("high-match")),
        ];

        let candidates = mgr.detect_supersede_candidates(&local, &team);
        assert!(candidates.len() >= 2);
        // First candidate should have higher score.
        assert!(candidates[0].conflict_score >= candidates[1].conflict_score);
    }

    // --- create_proposal ---

    #[test]
    fn test_create_proposal_from_candidate() {
        let mgr = make_manager();
        let candidate = SupersedeCandidate {
            local_content: "old content".to_string(),
            team_origin_id: "team-origin-5".to_string(),
            conflict_score: 0.95,
            detected_reason: "high similarity".to_string(),
        };

        let proposal = mgr.create_proposal(
            &candidate,
            "new corrected content".to_string(),
            "fixing typo".to_string(),
            None,
        );

        assert_eq!(proposal.origin_id, "team-origin-5");
        assert_eq!(proposal.new_content, "new corrected content");
        assert_eq!(proposal.reason, "fixing typo");
        // Default priority is Normal.
        assert_eq!(proposal.priority, SupersedePriority::Normal);
        assert_eq!(proposal.author_id, "test-author");
    }

    #[test]
    fn test_create_proposal_custom_priority_overrides_default() {
        let mgr = make_manager();
        let candidate = SupersedeCandidate {
            local_content: "old".to_string(),
            team_origin_id: "team-origin-6".to_string(),
            conflict_score: 0.9,
            detected_reason: "conflict".to_string(),
        };

        let proposal = mgr.create_proposal(
            &candidate,
            "urgent fix".to_string(),
            "critical error".to_string(),
            Some(SupersedePriority::Urgent),
        );

        assert_eq!(proposal.priority, SupersedePriority::Urgent);
    }

    // --- submit_proposal ---

    #[tokio::test]
    async fn test_submit_proposal_urgent_returns_applied() {
        let mgr = make_manager();
        let proposal = SupersedeProposal {
            origin_id: "origin-u1".to_string(),
            new_content: "urgent fix".to_string(),
            reason: "critical".to_string(),
            priority: SupersedePriority::Urgent,
            author_id: "test-author".to_string(),
        };

        let result = mgr.submit_proposal("team-1", &proposal).await.expect("should succeed");
        assert_eq!(result, SupersedeResult::Applied);
    }

    #[tokio::test]
    async fn test_submit_proposal_normal_returns_pending_review() {
        let mgr = make_manager();
        let proposal = SupersedeProposal {
            origin_id: "origin-n1".to_string(),
            new_content: "reviewed fix".to_string(),
            reason: "improvement".to_string(),
            priority: SupersedePriority::Normal,
            author_id: "test-author".to_string(),
        };

        let result = mgr.submit_proposal("team-1", &proposal).await.expect("should succeed");
        assert_eq!(result, SupersedeResult::PendingReview);
    }

    // --- compute_conflict_score ---

    #[test]
    fn test_conflict_score_identical_content() {
        let score = compute_conflict_score(
            "use feature flags for deployments",
            "use feature flags for deployments",
        );
        assert!(
            (score - 1.0).abs() < f64::EPSILON,
            "identical content should score 1.0, got {}",
            score
        );
    }

    #[test]
    fn test_conflict_score_completely_different() {
        let score = compute_conflict_score(
            "rust async programming",
            "python data science",
        );
        assert!(
            score < 0.1,
            "completely different content should score near 0, got {}",
            score
        );
    }

    #[test]
    fn test_conflict_score_partial_overlap() {
        let score = compute_conflict_score(
            "use feature flags for safe deployments",
            "use feature flags for canary releases",
        );
        // Shared: "use", "feature", "flags", "for" = 4
        // Union: "use", "feature", "flags", "for", "safe", "deployments", "canary", "releases" = 8
        // Jaccard = 4/8 = 0.5
        assert!(
            (score - 0.5).abs() < f64::EPSILON,
            "partial overlap should score 0.5, got {}",
            score
        );
    }

    #[test]
    fn test_conflict_score_empty_strings() {
        let score = compute_conflict_score("", "");
        assert!(
            (score - 1.0).abs() < f64::EPSILON,
            "two empty strings should score 1.0, got {}",
            score
        );
    }

    // --- AceSyncClient stub methods ---

    #[tokio::test]
    async fn test_sync_client_push_supersede_stub() {
        let client = AceSyncClient::new("https://ace.test.com".to_string(), None);
        let proposal = SupersedeProposal {
            origin_id: "origin-1".to_string(),
            new_content: "fix".to_string(),
            reason: "test".to_string(),
            priority: SupersedePriority::Urgent,
            author_id: "tester".to_string(),
        };
        let result = client.push_supersede("team-1", &proposal).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_sync_client_push_supersede_for_review_stub() {
        let client = AceSyncClient::new("https://ace.test.com".to_string(), None);
        let proposal = SupersedeProposal {
            origin_id: "origin-2".to_string(),
            new_content: "reviewed fix".to_string(),
            reason: "test".to_string(),
            priority: SupersedePriority::Normal,
            author_id: "tester".to_string(),
        };
        let result = client.push_supersede_for_review("team-1", &proposal).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_sync_client_notify_re_evaluate_stub() {
        let client = AceSyncClient::new("https://ace.test.com".to_string(), None);
        let result = client.notify_re_evaluate("team-1", "origin-1").await;
        assert!(result.is_ok());
    }
}
