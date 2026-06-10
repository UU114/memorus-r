use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::collections::HashSet;
use uuid::Uuid;

// --- Enums ---

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Section {
    Commands,
    Debugging,
    Architecture,
    Workflow,
    Tools,
    Patterns,
    Preferences,
    #[default]
    General,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum KnowledgeType {
    #[default]
    Method,
    Trick,
    Pitfall,
    Preference,
    Knowledge,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum SourceType {
    #[default]
    Interaction,
    Manual,
    Import,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    #[default]
    Global,
    Project(String),
    Team(String),
}

// --- Verification layer (STORY-R099 / EPIC-R018) ---

/// Verification state of a Bullet relative to its anchored source code.
///
/// JSON wire form is a lowercase snake_case string. Must stay aligned with
/// `memorus.core.types.VerifiedStatus` on the Python side.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VerifiedStatus {
    /// Anchor still matches current file contents.
    Verified,
    /// Anchor text no longer matches — memory is drift-stale.
    Stale,
    /// The anchor target could not be inspected (file missing, unreadable).
    Unverifiable,
    /// This Bullet carries no anchors; verification does not apply.
    NotApplicable,
}

/// Normalize a file_path to forward-slash form.
///
/// Backslashes from Windows users get rewritten so the on-disk / JSON
/// representation of an [`Anchor`] is stable across platforms.
fn normalize_anchor_path(raw: &str) -> String {
    raw.replace('\\', "/")
}

/// A region anchor pinning a Bullet to a specific code location.
///
/// The tuple (`file_path`, `anchor_text`, `anchor_hash`) identifies the slice
/// of source material a Bullet was distilled from. The Verifier uses this to
/// detect drift between stored memory and current code state.
///
/// The JSON shape matches `memorus.core.types.Anchor` on the Python side.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Anchor {
    /// Path relative to `VerificationConfig.project_root`. Always stored
    /// with forward slashes — construct via [`Anchor::new`] to enforce this.
    pub file_path: String,
    /// Original textual region the Bullet was distilled from (≤ 200 chars).
    pub anchor_text: String,
    /// SHA256 hex digest of `anchor_text`.
    pub anchor_hash: String,
    pub created_at: DateTime<Utc>,
}

impl Anchor {
    /// Build an [`Anchor`], normalizing `file_path` to forward-slash form.
    pub fn new(
        file_path: impl AsRef<str>,
        anchor_text: impl Into<String>,
        anchor_hash: impl Into<String>,
        created_at: DateTime<Utc>,
    ) -> Self {
        Self {
            file_path: normalize_anchor_path(file_path.as_ref()),
            anchor_text: anchor_text.into(),
            anchor_hash: anchor_hash.into(),
            created_at,
        }
    }

    /// Compute the canonical SHA256 hex digest of an `anchor_text` value.
    ///
    /// Matches `Anchor.compute_hash` on the Python side byte-for-byte.
    pub fn compute_hash(anchor_text: &str) -> String {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(anchor_text.as_bytes());
        format!("{:x}", hasher.finalize())
    }
}

/// Memory category: WHO does this memory serve?
///
/// Orthogonal to [`KnowledgeType`] (WHAT was learned).
/// Inspired by Claude Code's four-type taxonomy (user/feedback/project/reference).
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum MemoryCategory {
    /// User role, preferences, expertise level.
    User,
    /// Behavioral correction or confirmation from the user.
    Feedback,
    /// Project context not derivable from code (deadlines, decisions).
    Project,
    /// Pointers to external systems (Linear, Slack, Grafana, etc.).
    Reference,
    /// Uncategorized (default).
    #[default]
    General,
}

// --- SourceRef ---

/// Maximum number of [`SourceRef`] items retained per [`BulletMetadata`].
/// When the merged list exceeds this limit, [`merge_sources`] keeps the
/// earliest `SOURCES_CAP / 2` plus the latest `SOURCES_CAP / 2`.
pub const SOURCES_CAP: usize = 50;

/// Immutable pointer to the original conversation turn that produced a Bullet.
///
/// The combination `(conversation_id, turn_offset)` uniquely identifies a
/// turn within a conversation; `turn_hash` is a content-address allowing
/// later verification and cross-workspace lookups.
///
/// The JSON shape is stable and matches the Python `SourceRef` in
/// `memorus.core.types.SourceRef` (same keys, same order, same semantics).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct SourceRef {
    pub conversation_id: String,
    /// SHA256 hex digest, first 16 chars.
    pub turn_hash: String,
    pub turn_offset: u32,
    pub timestamp: DateTime<Utc>,
    /// `"user"` | `"assistant"`.
    pub role: String,
}

impl SourceRef {
    /// Compute the canonical 16-char SHA256 prefix used for [`SourceRef::turn_hash`].
    ///
    /// Matches `SourceRef.compute_turn_hash` on the Python side byte-for-byte.
    pub fn compute_turn_hash(text: &str) -> String {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(text.as_bytes());
        let out = hasher.finalize();
        let full = format!("{out:x}");
        full[..16].to_string()
    }
}

/// Merge two [`SourceRef`] lists with the exact semantics of the Python side:
///
/// 1. Dedup by `(conversation_id, turn_offset)` — first occurrence wins.
/// 2. Sort ascending by `timestamp`.
/// 3. If the result length exceeds `cap`, keep the earliest `cap / 2` and
///    the latest `cap / 2`.
///
/// The default cap is [`SOURCES_CAP`].
pub fn merge_sources(a: &[SourceRef], b: &[SourceRef]) -> Vec<SourceRef> {
    merge_sources_with_cap(a, b, SOURCES_CAP)
}

/// Merge variant with an explicit cap (primarily useful for testing).
pub fn merge_sources_with_cap(
    a: &[SourceRef],
    b: &[SourceRef],
    cap: usize,
) -> Vec<SourceRef> {
    let mut seen: HashSet<(String, u32)> = HashSet::new();
    let mut merged: Vec<SourceRef> = Vec::with_capacity(a.len() + b.len());
    for src in a.iter().chain(b.iter()) {
        let key = (src.conversation_id.clone(), src.turn_offset);
        if seen.insert(key) {
            merged.push(src.clone());
        }
    }

    merged.sort_by(|x, y| x.timestamp.cmp(&y.timestamp));

    if merged.len() > cap {
        let half = cap / 2;
        let tail_start = merged.len() - half;
        let mut capped: Vec<SourceRef> = merged[..half].to_vec();
        capped.extend_from_slice(&merged[tail_start..]);
        capped
    } else {
        merged
    }
}

// --- BulletMetadata ---

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BulletMetadata {
    pub id: Uuid,
    pub content: String,
    pub hash: String,
    pub section: Section,
    pub knowledge_type: KnowledgeType,
    /// Instructivity score in the documented 0-100 domain. Stored canonically
    /// as `u8`, but a lenient deserializer accepts Python-era float payloads
    /// (e.g. `50.0`) and out-of-range floats (rounded + clamped to 0..=100).
    #[serde(default, deserialize_with = "de_instructivity_u8")]
    pub instructivity_score: u8,
    pub recall_count: u32,
    pub last_recall: Option<DateTime<Utc>>,
    /// When this memory was last verified against current state.
    ///
    /// Renamed from `last_verified_at` in STORY-R099; the serde alias keeps
    /// any local DB rows written before the rename loadable.
    #[serde(default, alias = "last_verified_at", skip_serializing_if = "Option::is_none")]
    pub verified_at: Option<DateTime<Utc>>,
    pub decay_weight: f64,
    pub related_tools: Vec<String>,
    pub related_files: Vec<String>,
    pub key_entities: Vec<String>,
    pub tags: Vec<String>,
    pub distilled_rule: Option<String>,
    pub source_type: SourceType,
    /// Who this memory serves (orthogonal to knowledge_type).
    #[serde(default)]
    pub memory_category: MemoryCategory,
    pub scope: Scope,
    pub schema_version: u8,
    pub incompatible_tags: Vec<String>,
    pub metadata: HashMap<String, serde_json::Value>,
    pub user_id: Option<String>,
    pub agent_id: Option<String>,
    pub run_id: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
    /// Immutable references to the original conversation turns that
    /// produced this Bullet. Defaults to an empty list for legacy JSONL
    /// (pre-STORY-R092) and manually-inserted bullets.
    #[serde(default)]
    pub sources: Vec<SourceRef>,
    /// Region anchors pinning this Bullet to specific code locations
    /// (STORY-R099). Empty for non-code-grounded bullets and for legacy
    /// JSONL written before R099.
    #[serde(default)]
    pub anchors: Vec<Anchor>,
    /// Last-known verification state against the filesystem. `None` means
    /// the Bullet has never been inspected by the Verifier yet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_status: Option<VerifiedStatus>,
    /// Trust multiplier derived from `verified_status`. `None` until the
    /// Verifier runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trust_score: Option<f32>,
}

impl Default for BulletMetadata {
    fn default() -> Self {
        let now = Utc::now();
        Self {
            id: Uuid::new_v4(),
            content: String::new(),
            hash: String::new(),
            section: Section::General,
            knowledge_type: KnowledgeType::Method,
            instructivity_score: 0,
            recall_count: 0,
            last_recall: None,
            verified_at: None,
            decay_weight: 1.0,
            related_tools: Vec::new(),
            related_files: Vec::new(),
            key_entities: Vec::new(),
            tags: Vec::new(),
            distilled_rule: None,
            source_type: SourceType::Interaction,
            memory_category: MemoryCategory::General,
            scope: Scope::Global,
            schema_version: 2,
            incompatible_tags: Vec::new(),
            metadata: HashMap::new(),
            user_id: None,
            agent_id: None,
            run_id: None,
            created_at: now,
            updated_at: now,
            embedding: None,
            sources: Vec::new(),
            anchors: Vec::new(),
            verified_status: None,
            trust_score: None,
        }
    }
}

/// Lenient deserializer for `instructivity_score`.
///
/// Accepts either an integer or a float (Python-era payloads export the score
/// as `f64`, e.g. `50.0`). Float values are rounded half-up and clamped to the
/// documented 0..=100 score domain. NaN is rejected.
fn de_instructivity_u8<'de, D>(deserializer: D) -> std::result::Result<u8, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    // Deserialize permissively as f64 — serde accepts integer literals as f64.
    let raw = f64::deserialize(deserializer)?;
    if raw.is_nan() {
        return Err(D::Error::custom("instructivity_score must not be NaN"));
    }
    let rounded = raw.round();
    let clamped = rounded.clamp(0.0, 100.0);
    Ok(clamped as u8)
}

impl BulletMetadata {
    /// Compute MD5 hash of content string.
    pub fn compute_hash(content: &str) -> String {
        use md5::{Digest, Md5};
        let mut hasher = Md5::new();
        hasher.update(content.as_bytes());
        format!("{:x}", hasher.finalize())
    }

    /// Create a new BulletMetadata with the given content and auto-computed hash.
    pub fn new(content: String) -> Self {
        let hash = Self::compute_hash(&content);
        let now = Utc::now();
        Self {
            content,
            hash,
            created_at: now,
            updated_at: now,
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default() {
        let bullet = BulletMetadata::default();
        assert_eq!(bullet.content, "");
        assert_eq!(bullet.hash, "");
        assert_eq!(bullet.section, Section::General);
        assert_eq!(bullet.knowledge_type, KnowledgeType::Method);
        assert_eq!(bullet.instructivity_score, 0);
        assert_eq!(bullet.recall_count, 0);
        assert!(bullet.last_recall.is_none());
        assert!(bullet.verified_at.is_none());
        assert!((bullet.decay_weight - 1.0).abs() < f64::EPSILON);
        assert!(bullet.related_tools.is_empty());
        assert!(bullet.related_files.is_empty());
        assert!(bullet.key_entities.is_empty());
        assert!(bullet.tags.is_empty());
        assert!(bullet.distilled_rule.is_none());
        assert_eq!(bullet.source_type, SourceType::Interaction);
        assert_eq!(bullet.memory_category, MemoryCategory::General);
        assert_eq!(bullet.scope, Scope::Global);
        assert_eq!(bullet.schema_version, 2);
        assert!(bullet.incompatible_tags.is_empty());
        assert!(bullet.metadata.is_empty());
        assert!(bullet.user_id.is_none());
        assert!(bullet.agent_id.is_none());
        assert!(bullet.run_id.is_none());
        assert!(bullet.embedding.is_none());
    }

    /// Build a JSON object for a default bullet with `instructivity_score`
    /// overridden to the given raw JSON token, for lenient-deserialize tests.
    fn bullet_json_with_score(score_token: &str) -> String {
        let bullet = BulletMetadata::new("score test".to_string());
        let mut value = serde_json::to_value(&bullet).expect("to_value");
        let obj = value.as_object_mut().unwrap();
        obj.insert(
            "instructivity_score".to_string(),
            serde_json::from_str(score_token).expect("score token"),
        );
        serde_json::to_string(&value).expect("to_string")
    }

    #[test]
    fn test_instructivity_score_accepts_integer() {
        let json = bullet_json_with_score("42");
        let b: BulletMetadata = serde_json::from_str(&json).expect("int");
        assert_eq!(b.instructivity_score, 42);
    }

    #[test]
    fn test_instructivity_score_accepts_python_float() {
        // Python-era export writes the score as a float (e.g. 50.0).
        let json = bullet_json_with_score("50.0");
        let b: BulletMetadata = serde_json::from_str(&json).expect("float");
        assert_eq!(b.instructivity_score, 50);
    }

    #[test]
    fn test_instructivity_score_clamps_above_100() {
        let json = bullet_json_with_score("120.7");
        let b: BulletMetadata = serde_json::from_str(&json).expect("clamp");
        assert_eq!(b.instructivity_score, 100);
    }

    #[test]
    fn test_instructivity_score_clamps_negative() {
        let json = bullet_json_with_score("-5.0");
        let b: BulletMetadata = serde_json::from_str(&json).expect("clamp neg");
        assert_eq!(b.instructivity_score, 0);
    }

    #[test]
    fn test_instructivity_score_rounds_half_up() {
        let json = bullet_json_with_score("49.5");
        let b: BulletMetadata = serde_json::from_str(&json).expect("round");
        assert_eq!(b.instructivity_score, 50);
    }

    #[test]
    fn test_serde_roundtrip() {
        let bullet = BulletMetadata::new("test content".to_string());
        let json = serde_json::to_string(&bullet).expect("serialize");
        let deserialized: BulletMetadata =
            serde_json::from_str(&json).expect("deserialize");
        assert_eq!(bullet.id, deserialized.id);
        assert_eq!(bullet.content, deserialized.content);
        assert_eq!(bullet.hash, deserialized.hash);
        assert_eq!(bullet.section, deserialized.section);
        assert_eq!(bullet.knowledge_type, deserialized.knowledge_type);
        assert_eq!(bullet.scope, deserialized.scope);
        assert_eq!(bullet.memory_category, deserialized.memory_category);
        assert_eq!(bullet.verified_at, deserialized.verified_at);
        assert_eq!(bullet.schema_version, 2);
    }

    #[test]
    fn test_section_serialization() {
        let json = serde_json::to_string(&Section::Commands).unwrap();
        assert_eq!(json, r#""commands""#);

        let json = serde_json::to_string(&Section::General).unwrap();
        assert_eq!(json, r#""general""#);

        let json = serde_json::to_string(&Section::Debugging).unwrap();
        assert_eq!(json, r#""debugging""#);

        let deserialized: Section =
            serde_json::from_str(r#""architecture""#).unwrap();
        assert_eq!(deserialized, Section::Architecture);
    }

    #[test]
    fn test_scope_serialization() {
        // Global
        let json = serde_json::to_string(&Scope::Global).unwrap();
        assert_eq!(json, r#""global""#);

        // Project
        let scope = Scope::Project("my-project".to_string());
        let json = serde_json::to_string(&scope).unwrap();
        let deserialized: Scope = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized, scope);

        // Team
        let scope = Scope::Team("my-team".to_string());
        let json = serde_json::to_string(&scope).unwrap();
        let deserialized: Scope = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized, scope);
    }

    #[test]
    fn test_compute_hash() {
        let hash = BulletMetadata::compute_hash("hello");
        // MD5 of "hello" = 5d41402abc4b2a76b9719d911017c592
        assert_eq!(hash, "5d41402abc4b2a76b9719d911017c592");

        // Verify new() sets hash correctly
        let bullet = BulletMetadata::new("hello".to_string());
        assert_eq!(bullet.hash, "5d41402abc4b2a76b9719d911017c592");
        assert_eq!(bullet.content, "hello");
    }

    #[test]
    fn test_python_compat_json() {
        let json_str = r#"{
            "id": "550e8400-e29b-41d4-a716-446655440000",
            "content": "Use cargo test --quiet for silent test runs",
            "hash": "abc123",
            "section": "commands",
            "knowledge_type": "trick",
            "instructivity_score": 85,
            "recall_count": 3,
            "last_recall": "2026-03-16T10:00:00Z",
            "decay_weight": 0.95,
            "related_tools": ["cargo"],
            "related_files": [],
            "key_entities": ["rust", "testing"],
            "tags": ["cargo", "testing"],
            "distilled_rule": "Always use --quiet flag",
            "source_type": "interaction",
            "scope": "global",
            "schema_version": 1,
            "incompatible_tags": [],
            "metadata": {},
            "user_id": "user1",
            "agent_id": null,
            "run_id": null,
            "created_at": "2026-03-16T00:00:00Z",
            "updated_at": "2026-03-16T00:00:00Z"
        }"#;

        let bullet: BulletMetadata =
            serde_json::from_str(json_str).expect("Python compat deserialization");
        assert_eq!(
            bullet.id.to_string(),
            "550e8400-e29b-41d4-a716-446655440000"
        );
        assert_eq!(bullet.content, "Use cargo test --quiet for silent test runs");
        assert_eq!(bullet.hash, "abc123");
        assert_eq!(bullet.section, Section::Commands);
        assert_eq!(bullet.knowledge_type, KnowledgeType::Trick);
        assert_eq!(bullet.instructivity_score, 85);
        assert_eq!(bullet.recall_count, 3);
        assert!(bullet.last_recall.is_some());
        assert!((bullet.decay_weight - 0.95).abs() < f64::EPSILON);
        assert_eq!(bullet.related_tools, vec!["cargo"]);
        assert!(bullet.related_files.is_empty());
        assert_eq!(bullet.key_entities, vec!["rust", "testing"]);
        assert_eq!(bullet.tags, vec!["cargo", "testing"]);
        assert_eq!(
            bullet.distilled_rule,
            Some("Always use --quiet flag".to_string())
        );
        assert_eq!(bullet.source_type, SourceType::Interaction);
        assert_eq!(bullet.scope, Scope::Global);
        assert_eq!(bullet.schema_version, 1);
        assert_eq!(bullet.user_id, Some("user1".to_string()));
        assert!(bullet.agent_id.is_none());
        assert!(bullet.run_id.is_none());
        assert!(bullet.embedding.is_none());
    }

    #[test]
    fn test_schema_v1_backward_compat() {
        // v1 JSON missing memory_category and verified_at should deserialize
        // with defaults (General, None) thanks to #[serde(default)].
        let json_str = r#"{
            "id": "550e8400-e29b-41d4-a716-446655440000",
            "content": "test",
            "hash": "abc",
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

        let bullet: BulletMetadata =
            serde_json::from_str(json_str).expect("v1 backward compat");
        // New fields get serde defaults
        assert_eq!(bullet.memory_category, MemoryCategory::General);
        assert!(bullet.verified_at.is_none());
        // schema_version stays as stored (1), not auto-bumped
        assert_eq!(bullet.schema_version, 1);
    }

    #[test]
    fn test_memory_category_serialization() {
        let json = serde_json::to_string(&MemoryCategory::Feedback).unwrap();
        assert_eq!(json, r#""feedback""#);

        let json = serde_json::to_string(&MemoryCategory::User).unwrap();
        assert_eq!(json, r#""user""#);

        let deserialized: MemoryCategory =
            serde_json::from_str(r#""project""#).unwrap();
        assert_eq!(deserialized, MemoryCategory::Project);

        let deserialized: MemoryCategory =
            serde_json::from_str(r#""reference""#).unwrap();
        assert_eq!(deserialized, MemoryCategory::Reference);
    }

    // -- SourceRef + merge_sources ------------------------------------------

    fn src(conv: &str, offset: u32, seconds: i64) -> SourceRef {
        let base = chrono::DateTime::parse_from_rfc3339("2026-01-01T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        SourceRef {
            conversation_id: conv.to_string(),
            turn_hash: SourceRef::compute_turn_hash(&format!("{conv}:{offset}")),
            turn_offset: offset,
            timestamp: base + chrono::Duration::seconds(seconds),
            role: "assistant".to_string(),
        }
    }

    #[test]
    fn test_source_ref_turn_hash_is_16_hex() {
        let h = SourceRef::compute_turn_hash("hello world");
        assert_eq!(h.len(), 16);
        assert!(h.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn test_source_ref_turn_hash_matches_sha256_prefix() {
        // Match Python: hashlib.sha256(b"hello").hexdigest()[:16]
        let h = SourceRef::compute_turn_hash("hello");
        assert_eq!(h, "2cf24dba5fb0a30e");
    }

    #[test]
    fn test_source_ref_serde_roundtrip() {
        let s = src("conv-1", 3, 10);
        let json = serde_json::to_string(&s).expect("serialize");
        let restored: SourceRef = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(s, restored);
    }

    #[test]
    fn test_source_ref_json_keys() {
        let s = src("conv-1", 2, 7);
        let val: serde_json::Value = serde_json::to_value(&s).unwrap();
        let obj = val.as_object().unwrap();
        // Must match Python key set exactly
        let mut keys: Vec<&str> = obj.keys().map(|k| k.as_str()).collect();
        keys.sort();
        assert_eq!(
            keys,
            vec![
                "conversation_id",
                "role",
                "timestamp",
                "turn_hash",
                "turn_offset",
            ]
        );
    }

    #[test]
    fn test_merge_sources_empty() {
        assert!(merge_sources(&[], &[]).is_empty());
    }

    #[test]
    fn test_merge_sources_dedup_by_conv_and_offset() {
        let a = vec![src("c1", 0, 0), src("c1", 1, 1)];
        let b = vec![src("c1", 0, 5), src("c2", 0, 2)];
        let merged = merge_sources(&a, &b);
        assert_eq!(merged.len(), 3);
        let keys: std::collections::HashSet<(String, u32)> = merged
            .iter()
            .map(|s| (s.conversation_id.clone(), s.turn_offset))
            .collect();
        assert!(keys.contains(&("c1".to_string(), 0)));
        assert!(keys.contains(&("c1".to_string(), 1)));
        assert!(keys.contains(&("c2".to_string(), 0)));
    }

    #[test]
    fn test_merge_sources_sorted_ascending_by_timestamp() {
        let a = vec![src("c1", 2, 30), src("c1", 0, 10)];
        let b = vec![src("c2", 0, 20)];
        let merged = merge_sources(&a, &b);
        let mut prev = merged[0].timestamp;
        for s in merged.iter().skip(1) {
            assert!(s.timestamp >= prev);
            prev = s.timestamp;
        }
    }

    #[test]
    fn test_merge_sources_first_occurrence_wins() {
        let a = vec![SourceRef {
            role: "user".to_string(),
            ..src("c1", 0, 0)
        }];
        let b = vec![SourceRef {
            role: "assistant".to_string(),
            ..src("c1", 0, 99)
        }];
        let merged = merge_sources(&a, &b);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].role, "user");
    }

    #[test]
    fn test_merge_sources_cap_keeps_earliest_25_and_latest_25() {
        let items: Vec<SourceRef> = (0..60)
            .map(|i| src(&format!("c-{i:03}"), 0, i as i64))
            .collect();
        let merged = merge_sources(&items, &[]);
        assert_eq!(merged.len(), SOURCES_CAP);
        // earliest 25
        for (idx, s) in merged.iter().take(25).enumerate() {
            assert_eq!(s.conversation_id, format!("c-{idx:03}"));
        }
        // latest 25
        for (idx, s) in merged.iter().skip(25).enumerate() {
            assert_eq!(s.conversation_id, format!("c-{:03}", 35 + idx));
        }
    }

    #[test]
    fn test_merge_sources_under_cap_preserves_all() {
        let items: Vec<SourceRef> = (0..10)
            .map(|i| src(&format!("c-{i}"), 0, i as i64))
            .collect();
        let merged = merge_sources(&items, &[]);
        assert_eq!(merged.len(), 10);
    }

    // -- BulletMetadata.sources ---------------------------------------------

    #[test]
    fn test_bullet_metadata_default_has_empty_sources() {
        let b = BulletMetadata::default();
        assert!(b.sources.is_empty());
    }

    #[test]
    fn test_bullet_metadata_with_sources_roundtrip() {
        let mut b = BulletMetadata::new("hello".to_string());
        b.sources.push(src("c1", 0, 0));
        b.sources.push(src("c1", 1, 1));
        let json = serde_json::to_string(&b).expect("serialize");
        let r: BulletMetadata = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(r.sources.len(), 2);
        assert_eq!(r.sources[0].conversation_id, "c1");
    }

    #[test]
    fn test_bullet_metadata_backward_compat_no_sources_field() {
        // Legacy JSONL row written before STORY-R092.
        let json_str = r#"{
            "id": "550e8400-e29b-41d4-a716-446655440000",
            "content": "legacy row",
            "hash": "abc",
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
        let b: BulletMetadata =
            serde_json::from_str(json_str).expect("legacy JSONL must load");
        assert!(b.sources.is_empty());
    }

    #[test]
    fn test_source_ref_matches_python_wire_format() {
        // Produced by Python:
        //   SourceRef(conversation_id='conv-xyz', turn_hash='b94d27b9934d3e08',
        //             turn_offset=7,
        //             timestamp=datetime(2026, 4, 23, tzinfo=timezone.utc),
        //             role='assistant').model_dump_json()
        let py_json = r#"{"conversation_id":"conv-xyz","turn_hash":"b94d27b9934d3e08","turn_offset":7,"timestamp":"2026-04-23T00:00:00Z","role":"assistant"}"#;
        let parsed: SourceRef = serde_json::from_str(py_json).expect("Python -> Rust parse");
        assert_eq!(parsed.conversation_id, "conv-xyz");
        assert_eq!(parsed.turn_offset, 7);
        assert_eq!(parsed.role, "assistant");
        assert_eq!(parsed.turn_hash, "b94d27b9934d3e08");

        // Round trip: Rust -> JSON -> Rust must be stable.
        let json = serde_json::to_string(&parsed).unwrap();
        let again: SourceRef = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, again);
    }

    // -- Verification layer (STORY-R099) ------------------------------------

    fn sample_anchor() -> Anchor {
        let text = "fn handle_request(req: Request) -> Response";
        Anchor::new(
            "src/handlers/router.rs",
            text.to_string(),
            Anchor::compute_hash(text),
            chrono::DateTime::parse_from_rfc3339("2026-04-24T12:34:56Z")
                .unwrap()
                .with_timezone(&Utc),
        )
    }

    #[test]
    fn test_anchor_normalizes_backslashes_to_forward_slash() {
        let a = Anchor::new(
            "src\\handlers\\router.rs",
            "fn x() {}",
            Anchor::compute_hash("fn x() {}"),
            Utc::now(),
        );
        assert_eq!(a.file_path, "src/handlers/router.rs");
    }

    #[test]
    fn test_anchor_compute_hash_matches_python_sha256() {
        // Must match hashlib.sha256(b"fn handle_request(req: Request) -> Response").hexdigest()
        let h = Anchor::compute_hash("fn handle_request(req: Request) -> Response");
        assert_eq!(
            h,
            "0a7f38776d53adf8074039b5ef6130c987e41e6c42146948a2a2e886604bd3fa"
        );
        assert_eq!(h.len(), 64);
    }

    #[test]
    fn test_anchor_serde_roundtrip() {
        let a = sample_anchor();
        let json = serde_json::to_string(&a).expect("serialize");
        let restored: Anchor = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(a, restored);
    }

    #[test]
    fn test_anchor_loads_committed_cross_language_fixture() {
        // Same JSON the Python side loads in TestAnchorCrossLanguageFixture.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/anchor_sample.json");
        let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            panic!("missing fixture {}: {e}", path.display())
        });
        let a: Anchor = serde_json::from_str(&raw).expect("python fixture parse");
        assert_eq!(a.file_path, "src/handlers/router.rs");
        assert_eq!(a.anchor_text, "fn handle_request(req: Request) -> Response");
        assert_eq!(a.anchor_hash, Anchor::compute_hash(&a.anchor_text));
    }

    #[test]
    fn test_verified_status_serde_form() {
        // snake_case wire form must match the Python VerifiedStatus values.
        assert_eq!(
            serde_json::to_string(&VerifiedStatus::Verified).unwrap(),
            r#""verified""#
        );
        assert_eq!(
            serde_json::to_string(&VerifiedStatus::Stale).unwrap(),
            r#""stale""#
        );
        assert_eq!(
            serde_json::to_string(&VerifiedStatus::Unverifiable).unwrap(),
            r#""unverifiable""#
        );
        assert_eq!(
            serde_json::to_string(&VerifiedStatus::NotApplicable).unwrap(),
            r#""not_applicable""#
        );
        let parsed: VerifiedStatus =
            serde_json::from_str(r#""not_applicable""#).unwrap();
        assert_eq!(parsed, VerifiedStatus::NotApplicable);
    }

    #[test]
    fn test_bullet_metadata_default_verification_fields() {
        let b = BulletMetadata::default();
        assert!(b.anchors.is_empty());
        assert!(b.verified_status.is_none());
        assert!(b.trust_score.is_none());
        assert!(b.verified_at.is_none());
    }

    #[test]
    fn test_bullet_metadata_with_anchor_roundtrip() {
        let mut b = BulletMetadata::new("with anchor".to_string());
        b.anchors.push(sample_anchor());
        b.verified_status = Some(VerifiedStatus::Verified);
        b.trust_score = Some(1.0);
        b.verified_at = Some(
            chrono::DateTime::parse_from_rfc3339("2026-04-24T13:00:00Z")
                .unwrap()
                .with_timezone(&Utc),
        );

        let json = serde_json::to_string(&b).expect("serialize");
        let restored: BulletMetadata =
            serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.anchors.len(), 1);
        assert_eq!(restored.anchors[0], sample_anchor());
        assert_eq!(restored.verified_status, Some(VerifiedStatus::Verified));
        assert_eq!(restored.trust_score, Some(1.0));
        assert_eq!(restored.verified_at, b.verified_at);
    }

    #[test]
    fn test_bullet_metadata_legacy_last_verified_at_alias() {
        // Pre-R099 JSON used `last_verified_at`; the serde alias must keep
        // that loadable as the renamed `verified_at`.
        let json_str = r#"{
            "id": "550e8400-e29b-41d4-a716-446655440000",
            "content": "legacy",
            "hash": "abc",
            "section": "general",
            "knowledge_type": "method",
            "instructivity_score": 50,
            "recall_count": 0,
            "last_recall": null,
            "last_verified_at": "2026-01-01T00:00:00Z",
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
        let b: BulletMetadata =
            serde_json::from_str(json_str).expect("alias must apply");
        assert!(b.verified_at.is_some());
        assert_eq!(
            b.verified_at.unwrap().to_rfc3339(),
            "2026-01-01T00:00:00+00:00"
        );
        // New R099 fields default cleanly when absent.
        assert!(b.anchors.is_empty());
        assert!(b.verified_status.is_none());
        assert!(b.trust_score.is_none());
    }

    #[test]
    fn test_bullet_metadata_pre_r099_no_verification_keys() {
        // Pre-R099 row without any of the new keys must still load.
        let json_str = r#"{
            "id": "550e8400-e29b-41d4-a716-446655440000",
            "content": "legacy",
            "hash": "abc",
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
        let b: BulletMetadata =
            serde_json::from_str(json_str).expect("backward compat");
        assert!(b.anchors.is_empty());
        assert!(b.verified_at.is_none());
        assert!(b.verified_status.is_none());
        assert!(b.trust_score.is_none());
    }

    #[test]
    fn test_bullet_metadata_python_written_sources_compat() {
        // Shape produced by Python's `model_dump_json()`:
        // - "timestamp" is RFC3339 with microseconds and UTC zone
        // - keys alphabetized or as declared
        let json_str = r#"{
            "id": "550e8400-e29b-41d4-a716-446655440000",
            "content": "hello",
            "hash": "5d41402abc4b2a76b9719d911017c592",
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
            "schema_version": 2,
            "incompatible_tags": [],
            "metadata": {},
            "user_id": null,
            "agent_id": null,
            "run_id": null,
            "created_at": "2026-03-16T00:00:00Z",
            "updated_at": "2026-03-16T00:00:00Z",
            "sources": [
                {
                    "conversation_id": "session-abc",
                    "turn_hash": "0123456789abcdef",
                    "turn_offset": 5,
                    "timestamp": "2026-01-01T00:00:00Z",
                    "role": "assistant"
                }
            ]
        }"#;
        let b: BulletMetadata =
            serde_json::from_str(json_str).expect("python compat");
        assert_eq!(b.sources.len(), 1);
        assert_eq!(b.sources[0].conversation_id, "session-abc");
        assert_eq!(b.sources[0].turn_offset, 5);
        assert_eq!(b.sources[0].role, "assistant");
    }
}
