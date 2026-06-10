//! Team-level bullet data model and governance enums.

use chrono::{DateTime, Utc};
use memorus_core::models::bullet::{BulletMetadata, VerifiedStatus};
use serde::{Deserialize, Serialize};

use crate::storage_backend::MandatorySource;

/// Fail-closed serde default for `TeamBullet::provenance`: a wire/legacy bullet
/// missing the field is treated as `Synced` (untrusted), never `LocalAuthored`.
fn default_wire_provenance() -> MandatorySource {
    MandatorySource::Synced
}

// --- Enums ---

/// Enforcement level for a team bullet.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub enum Enforcement {
    #[default]
    Suggested,
    Recommended,
    Mandatory,
}

/// Approval status of a team bullet.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub enum TeamBulletStatus {
    #[default]
    Pending,
    Approved,
    Rejected,
    Superseded,
}

/// Governance tier controlling how a bullet is managed.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub enum GovernanceTier {
    #[default]
    L1Auto,
    L2Review,
    L3Admin,
}

// --- TeamBullet ---

/// A team-level bullet extending BulletMetadata with governance and voting fields.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeamBullet {
    #[serde(flatten)]
    pub base: BulletMetadata,

    #[serde(default)]
    pub author_id: String,
    #[serde(default)]
    pub enforcement: Enforcement,
    #[serde(default)]
    pub upvotes: u32,
    #[serde(default)]
    pub downvotes: u32,
    #[serde(default)]
    pub status: TeamBulletStatus,
    #[serde(default)]
    pub governance_tier: GovernanceTier,
    #[serde(default)]
    pub origin_id: Option<String>,
    #[serde(default)]
    pub context_summary: Option<String>,

    /// Trust provenance set by the producing path. Locally-created bullets get
    /// `LocalAuthored` via [`TeamBullet::from_bullet`]; `apply_sync` stamps
    /// `Synced`/`Verified`.
    ///
    /// On the WIRE the default is fail-closed (`Synced`, via
    /// [`default_wire_provenance`]): a bullet that arrives without an explicit
    /// provenance (legacy JSON, or an attacker omitting the field) is treated as
    /// untrusted, so `apply_sync`'s overwrite is defense-in-depth rather than the
    /// sole guard against laundering an unverified Mandatory bullet.
    #[serde(default = "default_wire_provenance")]
    pub provenance: MandatorySource,

    // STORY-R104: display-only mirror of the most recent local verification
    // result. Governance never reads these fields. Both default to None;
    // when None the team CLI renders them as "-".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_verified_status: Option<VerifiedStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_verified_at: Option<DateTime<Utc>>,
}

impl TeamBullet {
    /// Create a TeamBullet from an existing BulletMetadata.
    ///
    /// STORY-R104: the local bullet's `verified_status` / `verified_at` are
    /// mirrored into `last_verified_status` / `last_verified_at` so the team
    /// view can show the latest verification result without re-running the
    /// Verifier. Governance still ignores these fields entirely.
    pub fn from_bullet(
        bullet: BulletMetadata,
        author_id: String,
        enforcement: Enforcement,
        governance_tier: GovernanceTier,
    ) -> Self {
        let last_verified_status = bullet.verified_status;
        let last_verified_at = bullet.verified_at;
        Self {
            base: bullet,
            author_id,
            enforcement,
            upvotes: 0,
            downvotes: 0,
            status: TeamBulletStatus::default(),
            governance_tier,
            origin_id: None,
            context_summary: None,
            provenance: MandatorySource::LocalAuthored,
            last_verified_status,
            last_verified_at,
        }
    }

    /// Calculate effective score based on votes and enforcement.
    ///
    /// Mandatory enforcement returns `f64::MAX`.
    /// Formula: `base_score * (1 + 0.1 * upvotes - 0.15 * downvotes)` clamped to [0.1, 3.0].
    pub fn effective_score(&self) -> f64 {
        if self.enforcement == Enforcement::Mandatory {
            return f64::MAX;
        }
        let base_score = self.base.instructivity_score as f64;
        let modifier =
            (1.0 + 0.1 * self.upvotes as f64 - 0.15 * self.downvotes as f64).clamp(0.1, 3.0);
        base_score * modifier
    }

    /// Register an upvote.
    pub fn upvote(&mut self) {
        self.upvotes += 1;
    }

    /// Register a downvote.
    pub fn downvote(&mut self) {
        self.downvotes += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper to create a base BulletMetadata for tests.
    fn make_base_bullet() -> BulletMetadata {
        let mut b = BulletMetadata::new("team rule: use feature flags".to_string());
        b.instructivity_score = 80;
        b
    }

    #[test]
    fn test_team_bullet_creation_and_fields() {
        let base = make_base_bullet();
        let id = base.id;
        let tb = TeamBullet::from_bullet(
            base,
            "alice".to_string(),
            Enforcement::Recommended,
            GovernanceTier::L2Review,
        );

        assert_eq!(tb.base.id, id);
        assert_eq!(tb.base.content, "team rule: use feature flags");
        assert_eq!(tb.author_id, "alice");
        assert_eq!(tb.enforcement, Enforcement::Recommended);
        assert_eq!(tb.upvotes, 0);
        assert_eq!(tb.downvotes, 0);
        assert_eq!(tb.status, TeamBulletStatus::Pending);
        assert_eq!(tb.governance_tier, GovernanceTier::L2Review);
        assert!(tb.origin_id.is_none());
        assert!(tb.context_summary.is_none());
        // STORY-R104: defaults are None (base bullet has no verification info).
        assert!(tb.last_verified_status.is_none());
        assert!(tb.last_verified_at.is_none());
    }

    #[test]
    fn test_effective_score_no_votes() {
        let base = make_base_bullet();
        let tb = TeamBullet::from_bullet(
            base,
            "bob".to_string(),
            Enforcement::Suggested,
            GovernanceTier::L1Auto,
        );
        // base_score=80, modifier=1.0, result=80.0
        let score = tb.effective_score();
        assert!((score - 80.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_effective_score_with_upvotes() {
        let base = make_base_bullet();
        let mut tb = TeamBullet::from_bullet(
            base,
            "bob".to_string(),
            Enforcement::Suggested,
            GovernanceTier::L1Auto,
        );
        tb.upvotes = 5;
        // modifier = 1 + 0.1*5 = 1.5, score = 80 * 1.5 = 120.0
        let score = tb.effective_score();
        assert!((score - 120.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_effective_score_with_downvotes() {
        let base = make_base_bullet();
        let mut tb = TeamBullet::from_bullet(
            base,
            "bob".to_string(),
            Enforcement::Suggested,
            GovernanceTier::L1Auto,
        );
        tb.downvotes = 4;
        // modifier = 1 - 0.15*4 = 0.4, score = 80 * 0.4 = 32.0
        let score = tb.effective_score();
        assert!((score - 32.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_effective_score_clamped_low() {
        let base = make_base_bullet();
        let mut tb = TeamBullet::from_bullet(
            base,
            "bob".to_string(),
            Enforcement::Suggested,
            GovernanceTier::L1Auto,
        );
        // Push modifier below 0.1: 1 - 0.15*20 = -2.0 -> clamp to 0.1
        tb.downvotes = 20;
        let score = tb.effective_score();
        assert!((score - 80.0 * 0.1).abs() < f64::EPSILON);
    }

    #[test]
    fn test_effective_score_clamped_high() {
        let base = make_base_bullet();
        let mut tb = TeamBullet::from_bullet(
            base,
            "bob".to_string(),
            Enforcement::Suggested,
            GovernanceTier::L1Auto,
        );
        // Push modifier above 3.0: 1 + 0.1*30 = 4.0 -> clamp to 3.0
        tb.upvotes = 30;
        let score = tb.effective_score();
        assert!((score - 80.0 * 3.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_effective_score_mandatory() {
        let base = make_base_bullet();
        let tb = TeamBullet::from_bullet(
            base,
            "admin".to_string(),
            Enforcement::Mandatory,
            GovernanceTier::L3Admin,
        );
        assert_eq!(tb.effective_score(), f64::MAX);
    }

    #[test]
    fn test_v1_json_deserialize_defaults() {
        // A v1 BulletMetadata JSON without team fields should deserialize
        // into TeamBullet with defaults for the new fields.
        let json_str = r#"{
            "id": "550e8400-e29b-41d4-a716-446655440000",
            "content": "legacy bullet",
            "hash": "abc123",
            "section": "general",
            "knowledge_type": "method",
            "instructivity_score": 50,
            "recall_count": 0,
            "last_recall": null,
            "decay_weight": 1.0,
            "related_tools": [],
            "related_files": [],
            "key_entities": [],
            "tags": [],
            "distilled_rule": null,
            "source_type": "interaction",
            "scope": "global",
            "schema_version": 1,
            "incompatible_tags": [],
            "metadata": {},
            "user_id": null,
            "agent_id": null,
            "run_id": null,
            "created_at": "2026-03-16T00:00:00Z",
            "updated_at": "2026-03-16T00:00:00Z"
        }"#;

        let tb: TeamBullet = serde_json::from_str(json_str).expect("v1 deserialization");
        assert_eq!(tb.base.content, "legacy bullet");
        assert_eq!(tb.base.schema_version, 1);
        // Team-specific fields should have defaults
        assert_eq!(tb.author_id, "");
        assert_eq!(tb.enforcement, Enforcement::Suggested);
        assert_eq!(tb.upvotes, 0);
        assert_eq!(tb.downvotes, 0);
        assert_eq!(tb.status, TeamBulletStatus::Pending);
        assert_eq!(tb.governance_tier, GovernanceTier::L1Auto);
        assert!(tb.origin_id.is_none());
        assert!(tb.context_summary.is_none());
    }

    #[test]
    fn test_v2_json_roundtrip() {
        let base = make_base_bullet();
        let mut tb = TeamBullet::from_bullet(
            base,
            "carol".to_string(),
            Enforcement::Recommended,
            GovernanceTier::L2Review,
        );
        tb.upvotes = 3;
        tb.downvotes = 1;
        tb.status = TeamBulletStatus::Approved;
        tb.origin_id = Some("origin-123".to_string());
        tb.context_summary = Some("important context".to_string());

        let json = serde_json::to_string(&tb).expect("serialize");
        let deserialized: TeamBullet = serde_json::from_str(&json).expect("deserialize");

        assert_eq!(deserialized.base.id, tb.base.id);
        assert_eq!(deserialized.base.content, tb.base.content);
        assert_eq!(deserialized.author_id, "carol");
        assert_eq!(deserialized.enforcement, Enforcement::Recommended);
        assert_eq!(deserialized.upvotes, 3);
        assert_eq!(deserialized.downvotes, 1);
        assert_eq!(deserialized.status, TeamBulletStatus::Approved);
        assert_eq!(deserialized.governance_tier, GovernanceTier::L2Review);
        assert_eq!(deserialized.origin_id, Some("origin-123".to_string()));
        assert_eq!(
            deserialized.context_summary,
            Some("important context".to_string())
        );
    }

    #[test]
    fn test_enum_defaults() {
        assert_eq!(Enforcement::default(), Enforcement::Suggested);
        assert_eq!(TeamBulletStatus::default(), TeamBulletStatus::Pending);
        assert_eq!(GovernanceTier::default(), GovernanceTier::L1Auto);
    }

    #[test]
    fn test_upvote_downvote() {
        let base = make_base_bullet();
        let mut tb = TeamBullet::from_bullet(
            base,
            "dave".to_string(),
            Enforcement::Suggested,
            GovernanceTier::L1Auto,
        );

        assert_eq!(tb.upvotes, 0);
        assert_eq!(tb.downvotes, 0);

        tb.upvote();
        tb.upvote();
        tb.upvote();
        assert_eq!(tb.upvotes, 3);

        tb.downvote();
        assert_eq!(tb.downvotes, 1);
    }

    // -- STORY-R104: last_verified_status / last_verified_at -----------------

    #[test]
    fn test_from_bullet_mirrors_verified_fields() {
        use chrono::TimeZone;
        let mut base = make_base_bullet();
        base.verified_status = Some(VerifiedStatus::Stale);
        base.verified_at = Some(Utc.with_ymd_and_hms(2026, 4, 24, 12, 0, 0).unwrap());

        let tb = TeamBullet::from_bullet(
            base,
            "alice".to_string(),
            Enforcement::Suggested,
            GovernanceTier::L1Auto,
        );

        assert_eq!(tb.last_verified_status, Some(VerifiedStatus::Stale));
        assert_eq!(
            tb.last_verified_at,
            Some(Utc.with_ymd_and_hms(2026, 4, 24, 12, 0, 0).unwrap())
        );
    }

    #[test]
    fn test_last_verified_round_trip_json_uses_snake_case() {
        use chrono::TimeZone;
        let mut tb = TeamBullet::from_bullet(
            make_base_bullet(),
            "alice".to_string(),
            Enforcement::Suggested,
            GovernanceTier::L1Auto,
        );
        tb.last_verified_status = Some(VerifiedStatus::Verified);
        tb.last_verified_at =
            Some(Utc.with_ymd_and_hms(2026, 4, 24, 12, 0, 0).unwrap());

        let json = serde_json::to_string(&tb).expect("serialize");
        // Cross-language wire form parity with Python TeamBullet.
        assert!(json.contains("\"last_verified_status\":\"verified\""), "json={json}");
        assert!(json.contains("\"last_verified_at\":"), "json={json}");

        let restored: TeamBullet = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.last_verified_status, Some(VerifiedStatus::Verified));
        assert_eq!(restored.last_verified_at, tb.last_verified_at);
    }

    #[test]
    fn test_last_verified_omitted_when_none() {
        let tb = TeamBullet::from_bullet(
            make_base_bullet(),
            "alice".to_string(),
            Enforcement::Suggested,
            GovernanceTier::L1Auto,
        );
        assert!(tb.last_verified_status.is_none());
        assert!(tb.last_verified_at.is_none());

        let json = serde_json::to_string(&tb).expect("serialize");
        assert!(!json.contains("last_verified_status"), "json={json}");
        assert!(!json.contains("last_verified_at"), "json={json}");
    }
}
