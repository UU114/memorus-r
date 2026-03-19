//! Three-tier governance review for team knowledge.
//!
//! Provides `GovernanceManager` that evaluates team bullets through
//! L1Auto, L2Review, or L3Admin governance tiers, plus sweep/alert utilities.

use chrono::{Duration, Utc};
use memorus_core::error::MemoryError;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::sync::RwLock;

use crate::sync_client::AceSyncClient;
use crate::types::{GovernanceTier, TeamBullet, TeamBulletStatus};

/// Configuration for governance thresholds.
#[derive(Debug, Clone, Deserialize)]
pub struct GovernanceConfig {
    /// Minimum effective_score for L1Auto auto-approval.
    pub auto_approve_threshold: f64,
    /// Minimum upvotes for L2Review peer approval.
    pub peer_review_threshold: u32,
    /// Days after which unreviewed Pending bullets are auto-rejected.
    pub auto_reject_days: u32,
    /// Days after which a Pending bullet triggers a stale alert.
    pub stale_alert_days: u32,
    /// Number of Pending bullets that triggers a staging overflow alert.
    pub staging_alert_threshold: usize,
}

impl Default for GovernanceConfig {
    fn default() -> Self {
        Self {
            auto_approve_threshold: 75.0,
            peer_review_threshold: 3,
            auto_reject_days: 30,
            stale_alert_days: 7,
            staging_alert_threshold: 50,
        }
    }
}

/// Decision output from the governance review process.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GovernanceDecision {
    /// Bullet is approved and enters the active team pool.
    Approve,
    /// Bullet is rejected and will not be shared.
    Reject,
    /// Bullet needs further review (stays Pending).
    RequestReview,
}

/// Alert types for governance monitoring.
#[derive(Debug, Clone, PartialEq)]
pub enum GovernanceAlert {
    /// Staging queue exceeds threshold.
    StagingOverflow { count: usize },
    /// A specific bullet has been pending too long.
    StalePending { hash: String, days_pending: u32 },
}

/// Callback trait for governance alerts.
#[async_trait::async_trait]
pub trait AlertCallback: Send + Sync {
    /// Called when governance alerts are detected.
    async fn on_alert(&self, alerts: &[GovernanceAlert]);
}

/// Manages the three-tier governance review process.
pub struct GovernanceManager {
    config: GovernanceConfig,
    #[allow(dead_code)]
    sync_client: Arc<AceSyncClient>,
    /// In-memory staging pool of pending bullets.
    staging: Arc<RwLock<Vec<TeamBullet>>>,
}

impl GovernanceManager {
    /// Create a new GovernanceManager with given config and sync client.
    pub fn new(config: GovernanceConfig, sync_client: Arc<AceSyncClient>) -> Self {
        Self {
            config,
            sync_client,
            staging: Arc::new(RwLock::new(Vec::new())),
        }
    }

    /// Evaluate a bullet through the appropriate governance tier.
    pub async fn evaluate(&self, bullet: &TeamBullet) -> GovernanceDecision {
        match bullet.governance_tier {
            GovernanceTier::L1Auto => self.evaluate_l1(bullet),
            GovernanceTier::L2Review => self.evaluate_l2(bullet),
            GovernanceTier::L3Admin => {
                // L3 always requires explicit curator action
                GovernanceDecision::RequestReview
            }
        }
    }

    /// L1Auto: auto-approve if effective_score meets threshold.
    fn evaluate_l1(&self, bullet: &TeamBullet) -> GovernanceDecision {
        if bullet.effective_score() >= self.config.auto_approve_threshold {
            GovernanceDecision::Approve
        } else {
            GovernanceDecision::Reject
        }
    }

    /// L2Review: approve if upvotes meet peer threshold.
    fn evaluate_l2(&self, bullet: &TeamBullet) -> GovernanceDecision {
        if bullet.upvotes >= self.config.peer_review_threshold {
            GovernanceDecision::Approve
        } else {
            GovernanceDecision::RequestReview
        }
    }

    /// L3Admin: curator explicitly approves or rejects a staged bullet.
    pub async fn curator_review(
        &self,
        bullet_hash: &str,
        decision: GovernanceDecision,
    ) -> Result<(), MemoryError> {
        let mut staging = self.staging.write().await;
        if let Some(bullet) = staging.iter_mut().find(|b| b.base.hash == bullet_hash) {
            match decision {
                GovernanceDecision::Approve => {
                    bullet.status = TeamBulletStatus::Approved;
                }
                GovernanceDecision::Reject => {
                    bullet.status = TeamBulletStatus::Rejected;
                }
                GovernanceDecision::RequestReview => {
                    // No-op, stays Pending
                }
            }
            Ok(())
        } else {
            Err(MemoryError::NotFound {
                id: format!("bullet {} not found in staging", bullet_hash),
            })
        }
    }

    /// Register a vote on a staged bullet.
    pub async fn vote(
        &self,
        bullet_hash: &str,
        is_upvote: bool,
    ) -> Result<(), MemoryError> {
        let mut staging = self.staging.write().await;
        if let Some(bullet) = staging.iter_mut().find(|b| b.base.hash == bullet_hash) {
            if is_upvote {
                bullet.upvote();
            } else {
                bullet.downvote();
            }
            Ok(())
        } else {
            Err(MemoryError::NotFound {
                id: format!("bullet {} not found in staging", bullet_hash),
            })
        }
    }

    /// Sweep stale bullets: auto-reject those pending longer than auto_reject_days.
    pub async fn sweep_stale(&self) -> Vec<String> {
        let now = Utc::now();
        let max_age = Duration::days(self.config.auto_reject_days as i64);
        let mut rejected = Vec::new();

        let mut staging = self.staging.write().await;
        for bullet in staging.iter_mut() {
            if bullet.status == TeamBulletStatus::Pending {
                let age = now - bullet.base.created_at;
                if age > max_age {
                    bullet.status = TeamBulletStatus::Rejected;
                    rejected.push(bullet.base.hash.clone());
                    tracing::info!(
                        hash = %bullet.base.hash,
                        days = age.num_days(),
                        "auto-rejected stale bullet"
                    );
                }
            }
        }

        rejected
    }

    /// Check for governance alerts (staging overflow, stale pending).
    pub async fn check_alerts(&self) -> Vec<GovernanceAlert> {
        let now = Utc::now();
        let stale_threshold = Duration::days(self.config.stale_alert_days as i64);
        let mut alerts = Vec::new();

        let staging = self.staging.read().await;
        let pending: Vec<_> = staging
            .iter()
            .filter(|b| b.status == TeamBulletStatus::Pending)
            .collect();

        // Staging overflow alert
        if pending.len() > self.config.staging_alert_threshold {
            alerts.push(GovernanceAlert::StagingOverflow {
                count: pending.len(),
            });
        }

        // Stale pending alerts
        for bullet in &pending {
            let age = now - bullet.base.created_at;
            if age > stale_threshold {
                alerts.push(GovernanceAlert::StalePending {
                    hash: bullet.base.hash.clone(),
                    days_pending: age.num_days() as u32,
                });
            }
        }

        alerts
    }

    /// Add a bullet to the staging pool.
    pub async fn submit(&self, bullet: TeamBullet) {
        self.staging.write().await.push(bullet);
    }

    /// Get the number of pending bullets in staging.
    pub async fn pending_count(&self) -> usize {
        self.staging
            .read()
            .await
            .iter()
            .filter(|b| b.status == TeamBulletStatus::Pending)
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Enforcement;
    use memorus_core::models::bullet::BulletMetadata;

    /// Helper to create a base BulletMetadata for tests.
    fn make_base_bullet(score: u8) -> BulletMetadata {
        let mut b = BulletMetadata::new("test governance bullet".to_string());
        b.instructivity_score = score;
        b
    }

    /// Helper to create a TeamBullet with given tier and score.
    fn make_team_bullet(tier: GovernanceTier, score: u8) -> TeamBullet {
        TeamBullet::from_bullet(
            make_base_bullet(score),
            "tester".to_string(),
            Enforcement::Suggested,
            tier,
        )
    }

    /// Helper to create a GovernanceManager with default config.
    fn make_manager() -> GovernanceManager {
        let client = Arc::new(AceSyncClient::new(
            "https://ace.test.com".to_string(),
            None,
        ));
        GovernanceManager::new(GovernanceConfig::default(), client)
    }

    // --- L1Auto tests ---

    #[tokio::test]
    async fn test_l1_auto_approve_above_threshold() {
        let mgr = make_manager();
        // score=80, effective_score=80.0 >= 75.0
        let bullet = make_team_bullet(GovernanceTier::L1Auto, 80);
        let decision = mgr.evaluate(&bullet).await;
        assert_eq!(decision, GovernanceDecision::Approve);
    }

    #[tokio::test]
    async fn test_l1_auto_reject_below_threshold() {
        let mgr = make_manager();
        // score=50, effective_score=50.0 < 75.0
        let bullet = make_team_bullet(GovernanceTier::L1Auto, 50);
        let decision = mgr.evaluate(&bullet).await;
        assert_eq!(decision, GovernanceDecision::Reject);
    }

    #[tokio::test]
    async fn test_l1_upvote_changes_decision() {
        let mgr = make_manager();
        // score=70, effective_score=70.0 < 75.0 → Reject
        let mut bullet = make_team_bullet(GovernanceTier::L1Auto, 70);
        assert_eq!(mgr.evaluate(&bullet).await, GovernanceDecision::Reject);

        // After 3 upvotes: modifier = 1 + 0.1*3 = 1.3, score = 70 * 1.3 = 91.0 >= 75.0
        bullet.upvotes = 3;
        assert_eq!(mgr.evaluate(&bullet).await, GovernanceDecision::Approve);
    }

    // --- L2Review tests ---

    #[tokio::test]
    async fn test_l2_review_approve_enough_upvotes() {
        let mgr = make_manager();
        let mut bullet = make_team_bullet(GovernanceTier::L2Review, 80);
        bullet.upvotes = 3; // meets peer_review_threshold (default 3)
        let decision = mgr.evaluate(&bullet).await;
        assert_eq!(decision, GovernanceDecision::Approve);
    }

    #[tokio::test]
    async fn test_l2_review_request_review_insufficient_upvotes() {
        let mgr = make_manager();
        let mut bullet = make_team_bullet(GovernanceTier::L2Review, 80);
        bullet.upvotes = 2; // below threshold
        let decision = mgr.evaluate(&bullet).await;
        assert_eq!(decision, GovernanceDecision::RequestReview);
    }

    // --- L3Admin tests ---

    #[tokio::test]
    async fn test_l3_admin_always_request_review() {
        let mgr = make_manager();
        let bullet = make_team_bullet(GovernanceTier::L3Admin, 100);
        let decision = mgr.evaluate(&bullet).await;
        assert_eq!(decision, GovernanceDecision::RequestReview);
    }

    #[tokio::test]
    async fn test_l3_curator_review_approve() {
        let mgr = make_manager();
        let bullet = make_team_bullet(GovernanceTier::L3Admin, 80);
        let hash = bullet.base.hash.clone();
        mgr.submit(bullet).await;

        mgr.curator_review(&hash, GovernanceDecision::Approve)
            .await
            .expect("curator approve should succeed");

        let staging = mgr.staging.read().await;
        let b = staging.iter().find(|b| b.base.hash == hash).unwrap();
        assert_eq!(b.status, TeamBulletStatus::Approved);
    }

    #[tokio::test]
    async fn test_l3_curator_review_reject() {
        let mgr = make_manager();
        let bullet = make_team_bullet(GovernanceTier::L3Admin, 80);
        let hash = bullet.base.hash.clone();
        mgr.submit(bullet).await;

        mgr.curator_review(&hash, GovernanceDecision::Reject)
            .await
            .expect("curator reject should succeed");

        let staging = mgr.staging.read().await;
        let b = staging.iter().find(|b| b.base.hash == hash).unwrap();
        assert_eq!(b.status, TeamBulletStatus::Rejected);
    }

    #[tokio::test]
    async fn test_l3_curator_review_not_found() {
        let mgr = make_manager();
        let result = mgr
            .curator_review("nonexistent-hash", GovernanceDecision::Approve)
            .await;
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), MemoryError::NotFound { .. }));
    }

    // --- Vote tests ---

    #[tokio::test]
    async fn test_vote_upvote() {
        let mgr = make_manager();
        let bullet = make_team_bullet(GovernanceTier::L2Review, 80);
        let hash = bullet.base.hash.clone();
        mgr.submit(bullet).await;

        mgr.vote(&hash, true).await.expect("upvote should succeed");

        let staging = mgr.staging.read().await;
        let b = staging.iter().find(|b| b.base.hash == hash).unwrap();
        assert_eq!(b.upvotes, 1);
    }

    #[tokio::test]
    async fn test_vote_downvote() {
        let mgr = make_manager();
        let bullet = make_team_bullet(GovernanceTier::L2Review, 80);
        let hash = bullet.base.hash.clone();
        mgr.submit(bullet).await;

        mgr.vote(&hash, false).await.expect("downvote should succeed");

        let staging = mgr.staging.read().await;
        let b = staging.iter().find(|b| b.base.hash == hash).unwrap();
        assert_eq!(b.downvotes, 1);
    }

    #[tokio::test]
    async fn test_vote_not_found() {
        let mgr = make_manager();
        let result = mgr.vote("nonexistent-hash", true).await;
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), MemoryError::NotFound { .. }));
    }

    // --- sweep_stale tests ---

    #[tokio::test]
    async fn test_sweep_stale_rejects_old_bullets() {
        let mgr = make_manager();
        let mut bullet = make_team_bullet(GovernanceTier::L2Review, 80);
        // Set created_at to 31 days ago
        bullet.base.created_at = Utc::now() - Duration::days(31);
        let hash = bullet.base.hash.clone();
        mgr.submit(bullet).await;

        let rejected = mgr.sweep_stale().await;
        assert_eq!(rejected.len(), 1);
        assert_eq!(rejected[0], hash);

        let staging = mgr.staging.read().await;
        let b = staging.iter().find(|b| b.base.hash == hash).unwrap();
        assert_eq!(b.status, TeamBulletStatus::Rejected);
    }

    #[tokio::test]
    async fn test_sweep_stale_keeps_recent_bullets() {
        let mgr = make_manager();
        // Recent bullet (created now)
        let bullet = make_team_bullet(GovernanceTier::L2Review, 80);
        mgr.submit(bullet).await;

        let rejected = mgr.sweep_stale().await;
        assert!(rejected.is_empty());

        assert_eq!(mgr.pending_count().await, 1);
    }

    #[tokio::test]
    async fn test_sweep_stale_ignores_approved() {
        let mgr = make_manager();
        let mut bullet = make_team_bullet(GovernanceTier::L1Auto, 80);
        bullet.base.created_at = Utc::now() - Duration::days(31);
        bullet.status = TeamBulletStatus::Approved;
        mgr.submit(bullet).await;

        let rejected = mgr.sweep_stale().await;
        assert!(rejected.is_empty());

        // Status should still be Approved
        let staging = mgr.staging.read().await;
        assert_eq!(staging[0].status, TeamBulletStatus::Approved);
    }

    // --- check_alerts tests ---

    #[tokio::test]
    async fn test_check_alerts_staging_overflow() {
        let mgr = make_manager();
        // Add 51 pending bullets (threshold is 50)
        for _ in 0..51 {
            let bullet = make_team_bullet(GovernanceTier::L2Review, 80);
            mgr.submit(bullet).await;
        }

        let alerts = mgr.check_alerts().await;
        assert!(alerts.iter().any(|a| matches!(
            a,
            GovernanceAlert::StagingOverflow { count } if *count == 51
        )));
    }

    #[tokio::test]
    async fn test_check_alerts_no_staging_overflow() {
        let mgr = make_manager();
        // Add 50 bullets (at threshold, not over)
        for _ in 0..50 {
            let bullet = make_team_bullet(GovernanceTier::L2Review, 80);
            mgr.submit(bullet).await;
        }

        let alerts = mgr.check_alerts().await;
        assert!(!alerts.iter().any(|a| matches!(
            a,
            GovernanceAlert::StagingOverflow { .. }
        )));
    }

    #[tokio::test]
    async fn test_check_alerts_stale_pending() {
        let mgr = make_manager();
        let mut bullet = make_team_bullet(GovernanceTier::L2Review, 80);
        bullet.base.created_at = Utc::now() - Duration::days(8);
        let hash = bullet.base.hash.clone();
        mgr.submit(bullet).await;

        let alerts = mgr.check_alerts().await;
        assert!(alerts.iter().any(|a| matches!(
            a,
            GovernanceAlert::StalePending { hash: h, days_pending } if h == &hash && *days_pending >= 8
        )));
    }

    #[tokio::test]
    async fn test_check_alerts_no_stale_pending() {
        let mgr = make_manager();
        // Recent bullet (created now)
        let bullet = make_team_bullet(GovernanceTier::L2Review, 80);
        mgr.submit(bullet).await;

        let alerts = mgr.check_alerts().await;
        assert!(!alerts.iter().any(|a| matches!(
            a,
            GovernanceAlert::StalePending { .. }
        )));
    }

    // --- GovernanceConfig tests ---

    #[test]
    fn test_governance_config_default() {
        let config = GovernanceConfig::default();
        assert!((config.auto_approve_threshold - 75.0).abs() < f64::EPSILON);
        assert_eq!(config.peer_review_threshold, 3);
        assert_eq!(config.auto_reject_days, 30);
        assert_eq!(config.stale_alert_days, 7);
        assert_eq!(config.staging_alert_threshold, 50);
    }

    // --- AceSyncClient extension tests ---

    #[tokio::test]
    async fn test_submit_review_stub() {
        let client = AceSyncClient::new("https://ace.test.com".to_string(), None);
        let result = client
            .submit_review("team-1", "hash-abc", &GovernanceDecision::Approve)
            .await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_fetch_pending_stub() {
        let client = AceSyncClient::new("https://ace.test.com".to_string(), None);
        let result = client.fetch_pending("team-1").await;
        assert!(result.is_ok());
        assert!(result.unwrap().is_empty());
    }
}
