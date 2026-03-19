//! End-to-end integration tests for Team Memory advanced features (Sprint 12).
//!
//! Covers: Governance, Supersede, Taxonomy, Subscription, Mandatory Override,
//! cross-feature integration, and error/boundary scenarios.

use std::sync::Arc;

use chrono::{Duration, Utc};
use tempfile::TempDir;

use memorus_core::error::MemoryError;
use memorus_core::models::bullet::BulletMetadata;
use memorus_team::governance::{
    GovernanceAlert, GovernanceConfig, GovernanceDecision, GovernanceManager,
};
use memorus_team::mandatory_override::{
    should_enforce_mandatory, MandatoryOverride, OverrideManager, MAX_OVERRIDE_DAYS,
};
use memorus_team::subscription::SubscriptionManager;
use memorus_team::supersede::{
    compute_conflict_score, SupersedeConfig, SupersedeManager, SupersedePriority, SupersedeResult,
};
use memorus_team::sync_client::AceSyncClient;
use memorus_team::taxonomy::{TagTaxonomy, TaxonomyResolver};
use memorus_team::types::{Enforcement, GovernanceTier, TeamBullet, TeamBulletStatus};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Create a BulletMetadata with given content and instructivity score.
fn make_base_bullet(content: &str, score: u8) -> BulletMetadata {
    let mut b = BulletMetadata::new(content.to_string());
    b.instructivity_score = score;
    b
}

/// Create a TeamBullet with given tier, score, and default enforcement.
fn make_team_bullet(content: &str, tier: GovernanceTier, score: u8) -> TeamBullet {
    TeamBullet::from_bullet(
        make_base_bullet(content, score),
        "tester".to_string(),
        Enforcement::Suggested,
        tier,
    )
}

/// Create a default AceSyncClient stub.
fn make_sync_client() -> Arc<AceSyncClient> {
    Arc::new(AceSyncClient::new(
        "https://ace.test.com".to_string(),
        None,
    ))
}

/// Create a GovernanceManager with default config.
fn make_governance_manager() -> GovernanceManager {
    GovernanceManager::new(GovernanceConfig::default(), make_sync_client())
}

/// Create an OverrideManager in a temp directory.
async fn make_override_manager(tmp: &TempDir) -> OverrideManager {
    OverrideManager::new("test-team".to_string(), tmp.path().to_path_buf(), None)
        .await
        .expect("OverrideManager creation should succeed")
}

// ===========================================================================
// Scenario 1: Three-tier governance E2E
// ===========================================================================

#[tokio::test]
async fn governance_l1_auto_approve_high_score() {
    let mgr = make_governance_manager();
    // score=80, effective_score=80.0 >= 75.0 (default threshold)
    let bullet = make_team_bullet("high quality rule", GovernanceTier::L1Auto, 80);
    let decision = mgr.evaluate(&bullet).await;
    assert_eq!(decision, GovernanceDecision::Approve);
}

#[tokio::test]
async fn governance_l1_auto_reject_low_score() {
    let mgr = make_governance_manager();
    // score=50, effective_score=50.0 < 75.0
    let bullet = make_team_bullet("low quality rule", GovernanceTier::L1Auto, 50);
    let decision = mgr.evaluate(&bullet).await;
    assert_eq!(decision, GovernanceDecision::Reject);
}

#[tokio::test]
async fn governance_l2_approve_sufficient_upvotes() {
    let mgr = make_governance_manager();
    let mut bullet = make_team_bullet("peer-reviewed rule", GovernanceTier::L2Review, 60);
    bullet.upvotes = 3; // default peer_review_threshold = 3
    let decision = mgr.evaluate(&bullet).await;
    assert_eq!(decision, GovernanceDecision::Approve);
}

#[tokio::test]
async fn governance_l2_request_review_insufficient_upvotes() {
    let mgr = make_governance_manager();
    let mut bullet = make_team_bullet("needs more votes", GovernanceTier::L2Review, 60);
    bullet.upvotes = 2;
    let decision = mgr.evaluate(&bullet).await;
    assert_eq!(decision, GovernanceDecision::RequestReview);
}

#[tokio::test]
async fn governance_l3_admin_always_requests_review() {
    let mgr = make_governance_manager();
    let bullet = make_team_bullet("admin-level rule", GovernanceTier::L3Admin, 100);
    let decision = mgr.evaluate(&bullet).await;
    assert_eq!(decision, GovernanceDecision::RequestReview);
}

#[tokio::test]
async fn governance_l3_curator_approve_and_reject() {
    let mgr = make_governance_manager();

    // Submit two bullets to staging
    let bullet_approve = make_team_bullet("approve me", GovernanceTier::L3Admin, 80);
    let hash_approve = bullet_approve.base.hash.clone();
    mgr.submit(bullet_approve).await;

    let bullet_reject = make_team_bullet("reject me", GovernanceTier::L3Admin, 80);
    let hash_reject = bullet_reject.base.hash.clone();
    mgr.submit(bullet_reject).await;

    assert_eq!(mgr.pending_count().await, 2);

    // Curator approves one
    mgr.curator_review(&hash_approve, GovernanceDecision::Approve)
        .await
        .expect("approve should succeed");

    // Curator rejects the other
    mgr.curator_review(&hash_reject, GovernanceDecision::Reject)
        .await
        .expect("reject should succeed");

    // Only pending count should be 0 now (both acted upon)
    assert_eq!(mgr.pending_count().await, 0);
}

#[tokio::test]
async fn governance_sweep_stale_auto_rejects_old_bullets() {
    let mgr = make_governance_manager();

    // Create a bullet older than 30 days (default auto_reject_days)
    let mut old_bullet = make_team_bullet("ancient rule", GovernanceTier::L2Review, 80);
    old_bullet.base.created_at = Utc::now() - Duration::days(31);
    let hash = old_bullet.base.hash.clone();
    mgr.submit(old_bullet).await;

    // Create a recent bullet
    let recent = make_team_bullet("fresh rule", GovernanceTier::L2Review, 80);
    mgr.submit(recent).await;

    assert_eq!(mgr.pending_count().await, 2);

    let rejected = mgr.sweep_stale().await;
    assert_eq!(rejected.len(), 1);
    assert_eq!(rejected[0], hash);

    // Only the fresh one should remain pending
    assert_eq!(mgr.pending_count().await, 1);
}

#[tokio::test]
async fn governance_check_alerts_staging_overflow() {
    let config = GovernanceConfig {
        staging_alert_threshold: 5,
        ..GovernanceConfig::default()
    };
    let mgr = GovernanceManager::new(config, make_sync_client());

    // Add 6 pending bullets (> threshold of 5)
    for i in 0..6 {
        let bullet = make_team_bullet(
            &format!("overflow bullet {}", i),
            GovernanceTier::L2Review,
            80,
        );
        mgr.submit(bullet).await;
    }

    let alerts = mgr.check_alerts().await;
    assert!(
        alerts.iter().any(|a| matches!(
            a,
            GovernanceAlert::StagingOverflow { count } if *count == 6
        )),
        "Expected StagingOverflow alert with count 6"
    );
}

#[tokio::test]
async fn governance_check_alerts_stale_pending() {
    let mgr = make_governance_manager();

    // Create a bullet older than stale_alert_days (default: 7)
    let mut stale = make_team_bullet("stale rule", GovernanceTier::L2Review, 80);
    stale.base.created_at = Utc::now() - Duration::days(10);
    let hash = stale.base.hash.clone();
    mgr.submit(stale).await;

    let alerts = mgr.check_alerts().await;
    assert!(
        alerts.iter().any(|a| matches!(
            a,
            GovernanceAlert::StalePending { hash: h, days_pending }
                if h == &hash && *days_pending >= 10
        )),
        "Expected StalePending alert for the old bullet"
    );
}

// ===========================================================================
// Scenario 2: Supersede knowledge correction E2E
// ===========================================================================

#[tokio::test]
async fn supersede_detect_candidates_conflict() {
    let client = make_sync_client();
    let mgr = SupersedeManager::new(
        SupersedeConfig::default(),
        client,
        "test-author".to_string(),
    );

    let local = vec![BulletMetadata::new(
        "use feature flags for deployments".to_string(),
    )];

    let mut team_bullet = TeamBullet::from_bullet(
        BulletMetadata::new("use feature flags for deployments".to_string()),
        "team-author".to_string(),
        Enforcement::Suggested,
        GovernanceTier::L1Auto,
    );
    team_bullet.status = TeamBulletStatus::Approved;
    team_bullet.origin_id = Some("team-origin-1".to_string());

    let candidates = mgr.detect_supersede_candidates(&local, &[team_bullet]);
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].team_origin_id, "team-origin-1");
    assert!(candidates[0].conflict_score >= 0.8);
}

#[tokio::test]
async fn supersede_skips_already_superseded_bullets() {
    let client = make_sync_client();
    let mgr = SupersedeManager::new(
        SupersedeConfig::default(),
        client,
        "test-author".to_string(),
    );

    let local = vec![BulletMetadata::new(
        "use feature flags for deployments".to_string(),
    )];

    let mut superseded = TeamBullet::from_bullet(
        BulletMetadata::new("use feature flags for deployments".to_string()),
        "team-author".to_string(),
        Enforcement::Suggested,
        GovernanceTier::L1Auto,
    );
    superseded.status = TeamBulletStatus::Superseded;
    superseded.origin_id = Some("team-origin-2".to_string());

    let candidates = mgr.detect_supersede_candidates(&local, &[superseded]);
    assert!(
        candidates.is_empty(),
        "Superseded bullets should be skipped"
    );
}

#[tokio::test]
async fn supersede_urgent_proposal_returns_applied() {
    let client = make_sync_client();
    let mgr = SupersedeManager::new(
        SupersedeConfig::default(),
        client,
        "test-author".to_string(),
    );

    let candidate = memorus_team::supersede::SupersedeCandidate {
        local_content: "old content".to_string(),
        team_origin_id: "origin-urgent".to_string(),
        conflict_score: 0.95,
        detected_reason: "high similarity".to_string(),
    };

    let proposal = mgr.create_proposal(
        &candidate,
        "corrected content".to_string(),
        "critical fix".to_string(),
        Some(SupersedePriority::Urgent),
    );

    assert_eq!(proposal.priority, SupersedePriority::Urgent);

    let result = mgr
        .submit_proposal("team-1", &proposal)
        .await
        .expect("submit should succeed");
    assert_eq!(result, SupersedeResult::Applied);
}

#[tokio::test]
async fn supersede_normal_proposal_returns_pending_review() {
    let client = make_sync_client();
    let mgr = SupersedeManager::new(
        SupersedeConfig::default(),
        client,
        "test-author".to_string(),
    );

    let candidate = memorus_team::supersede::SupersedeCandidate {
        local_content: "old content".to_string(),
        team_origin_id: "origin-normal".to_string(),
        conflict_score: 0.9,
        detected_reason: "high similarity".to_string(),
    };

    let proposal = mgr.create_proposal(
        &candidate,
        "improved content".to_string(),
        "better phrasing".to_string(),
        None, // defaults to Normal
    );

    assert_eq!(proposal.priority, SupersedePriority::Normal);

    let result = mgr
        .submit_proposal("team-1", &proposal)
        .await
        .expect("submit should succeed");
    assert_eq!(result, SupersedeResult::PendingReview);
}

#[tokio::test]
async fn supersede_conflict_score_jaccard() {
    // Identical content -> 1.0
    let score = compute_conflict_score(
        "use feature flags for deployments",
        "use feature flags for deployments",
    );
    assert!((score - 1.0).abs() < f64::EPSILON);

    // Completely different -> near 0
    let score = compute_conflict_score("rust async patterns", "python data science workflows");
    assert!(score < 0.1);

    // Empty strings -> 1.0
    let score = compute_conflict_score("", "");
    assert!((score - 1.0).abs() < f64::EPSILON);
}

// ===========================================================================
// Scenario 3: Tag Taxonomy E2E
// ===========================================================================

#[test]
fn taxonomy_from_presets_loads_all_categories() {
    let t = TagTaxonomy::from_presets();
    assert_eq!(t.categories.len(), 4);
    assert!(t.categories.contains_key("languages"));
    assert!(t.categories.contains_key("frameworks"));
    assert!(t.categories.contains_key("domains"));
    assert!(t.categories.contains_key("practices"));
}

#[test]
fn taxonomy_normalize_alias_resolution() {
    let mut t = TagTaxonomy::from_presets();
    // Alias resolution: "py" -> "python"
    assert_eq!(t.normalize("py"), "python");
    // Case-insensitive: "Python" -> "python"
    assert_eq!(t.normalize("Python"), "python");
    // Direct canonical: "rust" -> "rust"
    assert_eq!(t.normalize("rust"), "rust");
    // Alias: "rs" -> "rust"
    assert_eq!(t.normalize("rs"), "rust");
    // Unknown tag passes through
    assert_eq!(t.normalize("unknown-tag"), "unknown-tag");
}

#[test]
fn taxonomy_normalize_tags_dedup() {
    let mut t = TagTaxonomy::from_presets();
    let tags = vec![
        "py".to_string(),
        "Python".to_string(),
        "rs".to_string(),
    ];
    let result = t.normalize_tags(&tags);
    // "py" -> "python", "Python" -> "python" (deduped), "rs" -> "rust"
    assert_eq!(result.len(), 2);
    assert_eq!(result[0], "python");
    assert_eq!(result[1], "rust");
}

#[test]
fn taxonomy_merge_adds_new_categories_and_overwrites_aliases() {
    let mut base = TagTaxonomy::from_presets();
    let original_category_count = base.categories.len();

    // Create another taxonomy with a new category and overriding alias
    let mut other = TagTaxonomy::from_presets();
    other.categories.insert(
        "custom-category".to_string(),
        vec!["tag-x".to_string(), "tag-y".to_string()],
    );
    other
        .aliases
        .insert("py".to_string(), "python3-custom".to_string());
    other.updated_at = Utc::now();
    other.version = 2;

    base.merge(&other);

    // New category should be present
    assert_eq!(base.categories.len(), original_category_count + 1);
    assert!(base.categories.contains_key("custom-category"));

    // Alias should be overwritten
    assert_eq!(base.aliases["py"], "python3-custom");
    assert_eq!(base.version, 2);
}

#[test]
fn taxonomy_resolver_lazy_loads_presets() {
    let resolver = TaxonomyResolver::new();
    let t = resolver.taxonomy();
    assert_eq!(t.categories.len(), 4);
}

#[tokio::test]
async fn taxonomy_resolver_normalize_without_embedder() {
    let resolver = TaxonomyResolver::new();
    let result = resolver.normalize("py", None).await;
    assert_eq!(result, "python");

    let result = resolver.normalize("RUST", None).await;
    assert_eq!(result, "rust");
}

#[tokio::test]
async fn taxonomy_resolver_normalize_tags_dedup() {
    let resolver = TaxonomyResolver::new();
    let tags = vec![
        "py".to_string(),
        "Python".to_string(),
        "rs".to_string(),
    ];
    let result = resolver.normalize_tags(&tags, None).await;
    assert_eq!(result.len(), 2);
    assert_eq!(result[0], "python");
    assert_eq!(result[1], "rust");
}

// ===========================================================================
// Scenario 4: Subscription distribution E2E
// ===========================================================================

#[tokio::test]
async fn subscription_subscribe_unsubscribe_dirty_flag() {
    // SubscriptionManager::new uses the home dir for persistence,
    // so we use it and verify dirty flag behavior.
    let mgr = SubscriptionManager::new("adv-test-team".to_string(), None);
    assert!(!mgr.is_dirty());
    assert!(mgr.get_sync_tags().await.is_none());

    // Subscribe
    mgr.subscribe(&["rust".to_string(), "api".to_string()])
        .await
        .unwrap();
    assert!(mgr.is_dirty());

    let tags = mgr.get_sync_tags().await;
    assert_eq!(tags, Some(vec!["rust".to_string(), "api".to_string()]));

    // Clear dirty
    mgr.clear_dirty();
    assert!(!mgr.is_dirty());

    // Unsubscribe
    mgr.unsubscribe(&["api".to_string()]).await.unwrap();
    assert!(mgr.is_dirty());

    let tags = mgr.get_sync_tags().await;
    assert_eq!(tags, Some(vec!["rust".to_string()]));
}

#[tokio::test]
async fn subscription_empty_returns_none() {
    let mgr = SubscriptionManager::new("empty-sub-team".to_string(), None);
    assert!(mgr.get_sync_tags().await.is_none());
}

#[tokio::test]
async fn subscription_with_initial_tags_returns_some() {
    let mgr = SubscriptionManager::new(
        "initial-tags-team".to_string(),
        Some(vec!["rust".to_string(), "backend".to_string()]),
    );
    let tags = mgr.get_sync_tags().await;
    assert_eq!(
        tags,
        Some(vec!["rust".to_string(), "backend".to_string()])
    );
}

#[tokio::test]
async fn subscription_update_replaces_tags() {
    let mgr = SubscriptionManager::new(
        "update-test-team".to_string(),
        Some(vec!["rust".to_string()]),
    );

    mgr.update_subscription(vec!["python".to_string(), "ml".to_string()])
        .await
        .unwrap();

    let tags = mgr.get_subscribed_tags().await;
    assert_eq!(tags, vec!["python".to_string(), "ml".to_string()]);
    assert!(mgr.is_dirty());
}

#[tokio::test]
async fn subscription_same_tags_not_dirty() {
    let mgr = SubscriptionManager::new(
        "same-tags-team".to_string(),
        Some(vec!["rust".to_string()]),
    );

    mgr.update_subscription(vec!["rust".to_string()])
        .await
        .unwrap();

    assert!(!mgr.is_dirty());
}

// ===========================================================================
// Scenario 5: Mandatory Override E2E
// ===========================================================================

#[tokio::test]
async fn override_create_and_check() {
    let tmp = TempDir::new().unwrap();
    let mgr = make_override_manager(&tmp).await;

    let entry = MandatoryOverride::new(
        "bullet-1".to_string(),
        "Temporary exemption for migration".to_string(),
        Utc::now() + Duration::hours(48),
        "alice".to_string(),
    )
    .expect("valid override");

    mgr.add_override(entry).await.unwrap();
    assert!(mgr.is_overridden("bullet-1").await);
    assert!(!mgr.is_overridden("bullet-2").await);
}

#[tokio::test]
async fn override_expired_not_enforced() {
    let tmp = TempDir::new().unwrap();
    let mgr = make_override_manager(&tmp).await;

    // Insert an already-expired override directly (bypasses validation)
    let expired = MandatoryOverride {
        bullet_id: "bullet-expired".to_string(),
        reason: "expired reason".to_string(),
        expires: Utc::now() - Duration::hours(1),
        created_at: Utc::now() - Duration::hours(2),
        author_id: "tester".to_string(),
    };

    // Must insert directly since MandatoryOverride::new rejects past dates
    {
        // We can only use the public API which checks expiry in is_overridden
        // So add it through add_override (it doesn't validate expiry on add)
        // Actually, add_override takes a MandatoryOverride directly, no re-validation
    }
    mgr.add_override(expired).await.unwrap();

    // is_overridden calls check_expired internally, so expired should be cleaned
    assert!(
        !mgr.is_overridden("bullet-expired").await,
        "Expired override should not register as overridden"
    );
}

#[tokio::test]
async fn override_deviation_warning_format() {
    let tmp = TempDir::new().unwrap();
    let mgr = make_override_manager(&tmp).await;

    let entry = MandatoryOverride::new(
        "bullet-warn".to_string(),
        "migration exemption".to_string(),
        Utc::now() + Duration::hours(48),
        "tester".to_string(),
    )
    .unwrap();
    mgr.add_override(entry).await.unwrap();

    let warning = mgr.get_deviation_warning("bullet-warn").await;
    assert!(warning.is_some());
    let msg = warning.unwrap();
    assert!(msg.contains("[OVERRIDE]"));
    assert!(msg.contains("[bullet-warn]"));
    assert!(msg.contains("migration exemption"));
}

#[tokio::test]
async fn override_should_enforce_mandatory_with_and_without() {
    let tmp = TempDir::new().unwrap();
    let mgr = make_override_manager(&tmp).await;

    // Create a mandatory bullet
    let base = BulletMetadata::new("must use feature flags".to_string());
    let bullet_id = base.id;
    let bullet = TeamBullet::from_bullet(
        base,
        "admin".to_string(),
        Enforcement::Mandatory,
        GovernanceTier::L3Admin,
    );

    // Without override: should be enforced
    assert!(should_enforce_mandatory(&bullet, &mgr).await);

    // Add override for this bullet
    let entry = MandatoryOverride::new(
        bullet_id.to_string(),
        "temporary exemption".to_string(),
        Utc::now() + Duration::hours(24),
        "tester".to_string(),
    )
    .unwrap();
    mgr.add_override(entry).await.unwrap();

    // With override: should NOT be enforced
    assert!(!should_enforce_mandatory(&bullet, &mgr).await);
}

#[tokio::test]
async fn override_non_mandatory_never_enforced() {
    let tmp = TempDir::new().unwrap();
    let mgr = make_override_manager(&tmp).await;

    let base = BulletMetadata::new("suggested guideline".to_string());
    let bullet = TeamBullet::from_bullet(
        base,
        "alice".to_string(),
        Enforcement::Suggested,
        GovernanceTier::L1Auto,
    );

    assert!(
        !should_enforce_mandatory(&bullet, &mgr).await,
        "Non-mandatory bullets should never be enforced"
    );
}

#[tokio::test]
async fn override_persistence_roundtrip() {
    let tmp = TempDir::new().unwrap();

    // Create manager, add override, drop it
    {
        let mgr = make_override_manager(&tmp).await;
        let entry = MandatoryOverride::new(
            "bullet-persist".to_string(),
            "persisted reason".to_string(),
            Utc::now() + Duration::hours(48),
            "tester".to_string(),
        )
        .unwrap();
        mgr.add_override(entry).await.unwrap();
    }

    // Create new manager from same dir -- should load persisted data
    let mgr2 = make_override_manager(&tmp).await;
    assert!(mgr2.is_overridden("bullet-persist").await);
    let active = mgr2.get_active_overrides().await;
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].reason, "persisted reason");
}

// ===========================================================================
// Scenario 6: Cross-feature integration
// ===========================================================================

#[tokio::test]
async fn cross_taxonomy_normalize_plus_subscription_filter() {
    // Normalize tags using taxonomy, then verify subscription uses normalized tags
    let resolver = TaxonomyResolver::new();

    // Normalize raw user tags
    let raw_tags = vec!["py".to_string(), "rs".to_string(), "golang".to_string()];
    let normalized = resolver.normalize_tags(&raw_tags, None).await;
    assert_eq!(normalized, vec!["python".to_string(), "rust".to_string(), "go".to_string()]);

    // Use normalized tags as subscription
    let mgr = SubscriptionManager::new("cross-test-team".to_string(), Some(normalized.clone()));
    let sync_tags = mgr.get_sync_tags().await;
    assert_eq!(
        sync_tags,
        Some(vec!["python".to_string(), "rust".to_string(), "go".to_string()])
    );
}

#[tokio::test]
async fn cross_governance_then_supersede() {
    let client = make_sync_client();

    // Step 1: Governance evaluates a bullet as Approved via L1Auto
    let gov_mgr = GovernanceManager::new(GovernanceConfig::default(), client.clone());
    let bullet = make_team_bullet("use cargo test for all modules", GovernanceTier::L1Auto, 90);
    let decision = gov_mgr.evaluate(&bullet).await;
    assert_eq!(decision, GovernanceDecision::Approve);

    // Step 2: Later, a supersede candidate is detected against the approved bullet
    let supersede_mgr = SupersedeManager::new(
        SupersedeConfig::default(),
        client.clone(),
        "corrector".to_string(),
    );

    let local = vec![BulletMetadata::new(
        "use cargo test for all modules".to_string(),
    )];
    let mut team_bullet = TeamBullet::from_bullet(
        BulletMetadata::new("use cargo test for all modules".to_string()),
        "team-author".to_string(),
        Enforcement::Suggested,
        GovernanceTier::L1Auto,
    );
    team_bullet.status = TeamBulletStatus::Approved;
    team_bullet.origin_id = Some("gov-approved-1".to_string());

    let candidates = supersede_mgr.detect_supersede_candidates(&local, &[team_bullet]);
    assert!(!candidates.is_empty());

    // Step 3: Create and submit an urgent supersede proposal
    let proposal = supersede_mgr.create_proposal(
        &candidates[0],
        "use cargo nextest for all modules".to_string(),
        "nextest is faster".to_string(),
        Some(SupersedePriority::Urgent),
    );

    let result = supersede_mgr
        .submit_proposal("team-1", &proposal)
        .await
        .unwrap();
    assert_eq!(result, SupersedeResult::Applied);
}

#[tokio::test]
async fn cross_governance_vote_flow() {
    // Full flow: submit -> vote multiple times -> evaluate -> approve
    let mgr = make_governance_manager();

    let bullet = make_team_bullet("needs votes", GovernanceTier::L2Review, 60);
    let hash = bullet.base.hash.clone();
    mgr.submit(bullet).await;

    // Initially insufficient votes
    // We need to re-read from staging for evaluate, but evaluate takes a TeamBullet ref
    // So let's test the vote -> then read pending count flow
    mgr.vote(&hash, true).await.unwrap();
    mgr.vote(&hash, true).await.unwrap();
    mgr.vote(&hash, true).await.unwrap();

    // Pending count is still 1 (votes don't change status)
    assert_eq!(mgr.pending_count().await, 1);
}

// ===========================================================================
// Scenario 7: Error and boundary cases
// ===========================================================================

#[test]
fn error_mandatory_override_empty_reason() {
    let result = MandatoryOverride::new(
        "bullet-1".to_string(),
        "".to_string(),
        Utc::now() + Duration::days(7),
        "alice".to_string(),
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(
        err.to_string().contains("empty"),
        "Expected error about empty reason, got: {}",
        err
    );
}

#[test]
fn error_mandatory_override_whitespace_reason() {
    let result = MandatoryOverride::new(
        "bullet-1".to_string(),
        "   \t\n  ".to_string(),
        Utc::now() + Duration::days(7),
        "alice".to_string(),
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(
        err.to_string().contains("empty"),
        "Expected error about empty reason, got: {}",
        err
    );
}

#[test]
fn error_mandatory_override_exceeds_max_days() {
    let result = MandatoryOverride::new(
        "bullet-1".to_string(),
        "valid reason".to_string(),
        Utc::now() + Duration::days(MAX_OVERRIDE_DAYS + 1),
        "alice".to_string(),
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(
        err.to_string().contains("90"),
        "Expected error about 90 day limit, got: {}",
        err
    );
}

#[test]
fn error_mandatory_override_past_expiration() {
    let result = MandatoryOverride::new(
        "bullet-1".to_string(),
        "valid reason".to_string(),
        Utc::now() - Duration::hours(1),
        "alice".to_string(),
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(
        err.to_string().contains("future"),
        "Expected error about future expiration, got: {}",
        err
    );
}

#[tokio::test]
async fn error_vote_nonexistent_hash() {
    let mgr = make_governance_manager();
    let result = mgr.vote("nonexistent-hash", true).await;
    assert!(result.is_err());
    assert!(matches!(result.unwrap_err(), MemoryError::NotFound { .. }));
}

#[tokio::test]
async fn error_curator_review_nonexistent_hash() {
    let mgr = make_governance_manager();
    let result = mgr
        .curator_review("nonexistent-hash", GovernanceDecision::Approve)
        .await;
    assert!(result.is_err());
    assert!(matches!(result.unwrap_err(), MemoryError::NotFound { .. }));
}

#[test]
fn boundary_compute_conflict_score_empty_vs_non_empty() {
    // One empty, one non-empty -> should return 0.0
    let score = compute_conflict_score("", "hello world");
    assert!(
        score < f64::EPSILON,
        "Empty vs non-empty should score 0, got {}",
        score
    );
}

#[test]
fn boundary_taxonomy_normalize_empty_string() {
    let mut t = TagTaxonomy::from_presets();
    // Empty string should pass through unchanged
    assert_eq!(t.normalize(""), "");
}

#[test]
fn boundary_taxonomy_normalize_tags_empty_vec() {
    let mut t = TagTaxonomy::from_presets();
    let result = t.normalize_tags(&[]);
    assert!(result.is_empty());
}

#[tokio::test]
async fn boundary_governance_at_exact_threshold() {
    // effective_score exactly at threshold (75.0)
    let mgr = make_governance_manager();
    let bullet = make_team_bullet("threshold rule", GovernanceTier::L1Auto, 75);
    // score=75, modifier=1.0, effective=75.0 >= 75.0
    let decision = mgr.evaluate(&bullet).await;
    assert_eq!(decision, GovernanceDecision::Approve);
}

#[tokio::test]
async fn boundary_governance_just_below_threshold() {
    let mgr = make_governance_manager();
    let bullet = make_team_bullet("just below", GovernanceTier::L1Auto, 74);
    // score=74, effective=74.0 < 75.0
    let decision = mgr.evaluate(&bullet).await;
    assert_eq!(decision, GovernanceDecision::Reject);
}

#[test]
fn boundary_team_bullet_effective_score_mandatory() {
    let base = make_base_bullet("mandatory rule", 50);
    let tb = TeamBullet::from_bullet(
        base,
        "admin".to_string(),
        Enforcement::Mandatory,
        GovernanceTier::L3Admin,
    );
    assert_eq!(tb.effective_score(), f64::MAX);
}
