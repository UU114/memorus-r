use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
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

// --- BulletMetadata ---

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BulletMetadata {
    pub id: Uuid,
    pub content: String,
    pub hash: String,
    pub section: Section,
    pub knowledge_type: KnowledgeType,
    pub instructivity_score: u8,
    pub recall_count: u32,
    pub last_recall: Option<DateTime<Utc>>,
    /// When this memory was last verified against current state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_verified_at: Option<DateTime<Utc>>,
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
            last_verified_at: None,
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
        }
    }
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
        assert!(bullet.last_verified_at.is_none());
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
        assert_eq!(bullet.last_verified_at, deserialized.last_verified_at);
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
        // v1 JSON missing memory_category and last_verified_at should deserialize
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
        assert!(bullet.last_verified_at.is_none());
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
}
