//! Stage 4 — Distillation of sanitized candidates into storage-ready bullets.
//!
//! Takes [`SanitizedCandidate`]s from Stage 3 and produces [`CandidateBullet`]s
//! that are compact, tagged, and ready for the Curator pipeline.

use std::collections::HashMap;
use std::path::PathBuf;

use chrono::Utc;
use regex::Regex;

use memorus_core::models::{Anchor, KnowledgeType, MemoryCategory, Section, SourceRef, SourceType};

use crate::reflector::anchor::extract_anchors;
use crate::reflector::stage3_privacy::SanitizedCandidate;

// ---------------------------------------------------------------------------
// CandidateBullet
// ---------------------------------------------------------------------------

/// A distilled bullet ready for downstream consumption (Curator / storage).
#[derive(Debug, Clone)]
pub struct CandidateBullet {
    /// Main textual content, truncated to `max_content_len` characters.
    pub content: String,
    /// Optional code snippet extracted from the content (max `max_code_lines` lines).
    pub code_content: Option<String>,
    pub knowledge_type: KnowledgeType,
    pub section: Section,
    pub instructivity_score: u8,
    pub related_tools: Vec<String>,
    /// File paths extracted from the content via regex.
    pub related_files: Vec<String>,
    pub key_entities: Vec<String>,
    /// Auto-generated tags based on knowledge type and section.
    pub tags: Vec<String>,
    /// Optional rule string derived from the knowledge type and content.
    pub distilled_rule: Option<String>,
    /// Source type — always [`SourceType::Interaction`] for reflector output.
    pub source_type: SourceType,
    /// Arbitrary metadata carried forward for extensibility.
    pub metadata: HashMap<String, serde_json::Value>,
    /// Who this memory serves (auto-inferred from content and rule).
    pub memory_category: MemoryCategory,
    /// Embedding vector slot, initially `None` (populated by Curator).
    pub embedding: Option<Vec<f32>>,
    /// Immutable references to the original conversation turns that
    /// produced this candidate. Preserved through the Curator when the
    /// candidate is merged into an existing bullet.
    pub sources: Vec<SourceRef>,
    /// STORY-R100 — region anchors captured at ingest time. Defaults to
    /// an empty vec so callers can iterate unconditionally; populated by
    /// [`Stage4Distiller`] when a project_root is configured.
    pub anchors: Vec<Anchor>,
}

// ---------------------------------------------------------------------------
// Stage4Distiller
// ---------------------------------------------------------------------------

/// Configurable distiller that converts sanitized candidates into bullets.
pub struct Stage4Distiller {
    max_content_len: usize,
    max_code_lines: usize,
    generate_rule: bool,
    /// STORY-R100 — resolved project root used for anchor path validation.
    /// When `None`, anchor extraction is skipped entirely (never fails).
    project_root: Option<PathBuf>,
}

impl Stage4Distiller {
    /// Create a new distiller with explicit configuration.
    pub fn new(max_content_len: usize, max_code_lines: usize, generate_rule: bool) -> Self {
        Self {
            max_content_len,
            max_code_lines,
            generate_rule,
            project_root: None,
        }
    }

    /// Variant constructor that also binds a `project_root` for anchor
    /// extraction. Call this from `Reflector::new` when the `AceConfig`
    /// carries a configured `VerificationConfig.project_root`.
    pub fn with_project_root(
        max_content_len: usize,
        max_code_lines: usize,
        generate_rule: bool,
        project_root: Option<PathBuf>,
    ) -> Self {
        Self {
            max_content_len,
            max_code_lines,
            generate_rule,
            project_root,
        }
    }

    /// Distill a batch of sanitized candidates into candidate bullets.
    pub fn distill(&self, candidates: Vec<SanitizedCandidate>) -> Vec<CandidateBullet> {
        candidates
            .into_iter()
            .map(|c| self.distill_one(c))
            .collect()
    }

    /// Distill a single sanitized candidate into a candidate bullet.
    pub fn distill_one(&self, candidate: SanitizedCandidate) -> CandidateBullet {
        let content = truncate_content(&candidate.content_hint, self.max_content_len);
        let code_content =
            extract_and_truncate_code(&candidate.content_hint, self.max_code_lines);
        let tags = generate_tags(&candidate.knowledge_type, &candidate.section);
        let related_files = extract_file_paths(&candidate.content_hint);

        let distilled_rule = if self.generate_rule {
            generate_distilled_rule(&candidate.knowledge_type, &candidate.content_hint)
        } else {
            None
        };

        let memory_category = infer_memory_category(
            &candidate.rule_name,
            &candidate.content_hint,
            &candidate.knowledge_type,
        );

        let mut metadata = HashMap::new();
        metadata.insert(
            "rule_name".to_string(),
            serde_json::Value::String(candidate.rule_name),
        );
        metadata.insert(
            "code_ratio".to_string(),
            serde_json::json!(candidate.code_ratio),
        );
        metadata.insert(
            "filtered_items_count".to_string(),
            serde_json::json!(candidate.filtered_items.len()),
        );

        // STORY-R100 — best-effort anchor extraction. ``extract_anchors``
        // never panics or propagates errors; returns `[]` on any failure.
        let anchors = match &self.project_root {
            Some(root) => extract_anchors(&candidate.content_hint, root, Utc::now()),
            None => Vec::new(),
        };

        CandidateBullet {
            content,
            code_content,
            knowledge_type: candidate.knowledge_type,
            section: candidate.section,
            instructivity_score: candidate.instructivity_score,
            related_tools: candidate.related_tools,
            related_files,
            key_entities: candidate.key_entities,
            tags,
            distilled_rule,
            source_type: SourceType::Interaction,
            memory_category,
            metadata,
            embedding: None,
            sources: candidate.sources,
            anchors,
        }
    }
}

impl Default for Stage4Distiller {
    fn default() -> Self {
        Self {
            max_content_len: 500,
            max_code_lines: 3,
            generate_rule: true,
            project_root: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// Truncate text to `max_len` characters, appending "..." when truncated.
fn truncate_content(text: &str, max_len: usize) -> String {
    if text.len() <= max_len {
        text.to_string()
    } else {
        let boundary = floor_char_boundary(text, max_len.saturating_sub(3));
        format!("{}...", &text[..boundary])
    }
}

/// Find the largest byte index `<= pos` that is a valid char boundary.
/// Equivalent to the unstable `str::floor_char_boundary`.
fn floor_char_boundary(s: &str, pos: usize) -> usize {
    if pos >= s.len() {
        return s.len();
    }
    let mut i = pos;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Extract a fenced or indented code block from `content` and truncate it
/// to `max_lines` lines. Returns `None` if no code block is found.
fn extract_and_truncate_code(content: &str, max_lines: usize) -> Option<String> {
    // Try fenced code blocks first (```...```)
    let fenced_re = Regex::new(r"(?s)```[^\n]*\n(.*?)```").expect("valid regex");
    if let Some(caps) = fenced_re.captures(content) {
        let code = caps.get(1).map(|m| m.as_str().trim_end()).unwrap_or("");
        if !code.is_empty() {
            return Some(truncate_code_lines(code, max_lines));
        }
    }

    // Fall back to indented blocks (lines starting with 4+ spaces or a tab)
    let mut indented_lines: Vec<&str> = Vec::new();
    let mut in_block = false;
    for line in content.lines() {
        let is_indented = line.starts_with("    ") || line.starts_with('\t');
        if is_indented {
            in_block = true;
            indented_lines.push(line);
        } else if in_block {
            // End of contiguous indented block
            break;
        }
    }

    if indented_lines.is_empty() {
        None
    } else {
        Some(truncate_code_lines(&indented_lines.join("\n"), max_lines))
    }
}

/// Truncate a code string to at most `max_lines` lines, appending a
/// trailing `// ...` marker when truncated.
fn truncate_code_lines(code: &str, max_lines: usize) -> String {
    let lines: Vec<&str> = code.lines().collect();
    if lines.len() <= max_lines {
        lines.join("\n")
    } else {
        let mut result: Vec<&str> = lines[..max_lines].to_vec();
        result.push("// ...");
        result.join("\n")
    }
}

/// Generate tags from the knowledge type and section.
fn generate_tags(kt: &KnowledgeType, section: &Section) -> Vec<String> {
    vec![
        format!("type:{kt:?}").to_lowercase(),
        format!("section:{section:?}").to_lowercase(),
    ]
}

/// Extract file-path-like patterns from content using regex.
fn extract_file_paths(content: &str) -> Vec<String> {
    let re = Regex::new(
        r"(?:^|[\s`'\x22(])([a-zA-Z0-9_./-]+\.(?:rs|toml|json|yaml|yml|ts|js|py|md|txt|cfg|sh|bat|html|css|lock))\b",
    )
    .expect("valid regex");

    let mut paths: Vec<String> = re
        .captures_iter(content)
        .filter_map(|c| c.get(1).map(|m| m.as_str().to_string()))
        .collect();

    paths.sort();
    paths.dedup();
    paths
}

/// Generate a distilled rule string from the knowledge type and content hint.
fn generate_distilled_rule(kt: &KnowledgeType, content_hint: &str) -> Option<String> {
    let prefix = match kt {
        KnowledgeType::Method => "[Method]",
        KnowledgeType::Trick => "[Trick]",
        KnowledgeType::Pitfall => "[Pitfall]",
        KnowledgeType::Preference => "[Preference]",
        KnowledgeType::Knowledge => "[Knowledge]",
    };
    Some(format!("{prefix} {}", truncate_content(content_hint, 200)))
}

/// Infer the memory category from the rule name, content, and knowledge type.
///
/// Routing logic inspired by Claude Code's four-type taxonomy:
/// - Feedback: user corrections/confirmations ("don't", "stop", "avoid", "改用")
/// - Reference: external system pointers (URLs, Linear, Slack, Grafana, Jira)
/// - Project: deadlines, milestones, decisions not derivable from code
/// - User: role descriptions, expertise declarations
/// - General: everything else (default)
fn infer_memory_category(
    rule_name: &str,
    content: &str,
    knowledge_type: &KnowledgeType,
) -> MemoryCategory {
    let lower = content.to_lowercase();

    // Feedback: behavioral corrections or confirmations
    let feedback_patterns = [
        "don't", "do not", "stop ", "avoid ", "never ", "instead of",
        "不要", "不应", "禁止", "改用", "换成", "别用",
        "please use", "prefer ", "always use",
    ];
    if feedback_patterns.iter().any(|p| lower.contains(p)) {
        return MemoryCategory::Feedback;
    }
    if *knowledge_type == KnowledgeType::Preference {
        return MemoryCategory::Feedback;
    }

    // Reference: external system pointers
    let reference_patterns = [
        "http://", "https://", "linear", "slack", "grafana", "jira",
        "confluence", "notion", "dashboard", "oncall",
    ];
    if reference_patterns.iter().any(|p| lower.contains(p)) {
        return MemoryCategory::Reference;
    }

    // Project: deadlines, milestones, non-code decisions
    let project_patterns = [
        "deadline", "milestone", "release", "freeze", "sprint",
        "截止", "里程碑", "发布", "上线",
        "compliance", "legal", "stakeholder",
    ];
    if project_patterns.iter().any(|p| lower.contains(p)) {
        return MemoryCategory::Project;
    }

    // User: role and expertise declarations
    let user_patterns = [
        "i am a", "i'm a", "my role", "my background", "years of experience",
        "我是", "我的角色", "我负责",
    ];
    if user_patterns.iter().any(|p| lower.contains(p)) {
        return MemoryCategory::User;
    }

    // ConfigChange rule often maps to Feedback
    if rule_name == "config_change" {
        return MemoryCategory::Feedback;
    }

    MemoryCategory::General
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::privacy::types::FilteredItem;

    /// Helper to build a basic sanitized candidate for testing.
    fn make_sanitized(content_hint: &str) -> SanitizedCandidate {
        SanitizedCandidate {
            knowledge_type: KnowledgeType::Method,
            section: Section::Commands,
            instructivity_score: 80,
            content_hint: content_hint.to_string(),
            code_ratio: 0.3,
            related_tools: vec!["cargo".to_string()],
            key_entities: vec!["Reflector".to_string()],
            rule_name: "test_rule".to_string(),
            filtered_items: vec![],
            sources: Vec::new(),
        }
    }

    // -- Normal distillation flow ------------------------------------------

    #[test]
    fn test_distill_basic() {
        let distiller = Stage4Distiller::default();
        let candidate = make_sanitized("Use cargo build to compile");
        let bullet = distiller.distill_one(candidate);

        assert_eq!(bullet.content, "Use cargo build to compile");
        assert_eq!(bullet.knowledge_type, KnowledgeType::Method);
        assert_eq!(bullet.section, Section::Commands);
        assert_eq!(bullet.instructivity_score, 80);
        assert_eq!(bullet.source_type, SourceType::Interaction);
        assert_eq!(bullet.memory_category, MemoryCategory::General);
        assert!(bullet.embedding.is_none());
    }

    // -- Memory category inference -------------------------------------------

    #[test]
    fn test_category_feedback_dont() {
        let distiller = Stage4Distiller::default();
        let candidate = make_sanitized("don't use unwrap in production");
        let bullet = distiller.distill_one(candidate);
        assert_eq!(bullet.memory_category, MemoryCategory::Feedback);
    }

    #[test]
    fn test_category_feedback_chinese() {
        let distiller = Stage4Distiller::default();
        let candidate = make_sanitized("不要在测试中使用 mock");
        let bullet = distiller.distill_one(candidate);
        assert_eq!(bullet.memory_category, MemoryCategory::Feedback);
    }

    #[test]
    fn test_category_reference_url() {
        let distiller = Stage4Distiller::default();
        let candidate = make_sanitized("Check the dashboard at https://grafana.internal/d/api-latency");
        let bullet = distiller.distill_one(candidate);
        assert_eq!(bullet.memory_category, MemoryCategory::Reference);
    }

    #[test]
    fn test_category_project_deadline() {
        let distiller = Stage4Distiller::default();
        let candidate = make_sanitized("Release freeze begins on 2026-03-05 for mobile");
        let bullet = distiller.distill_one(candidate);
        assert_eq!(bullet.memory_category, MemoryCategory::Project);
    }

    #[test]
    fn test_category_user_role() {
        let distiller = Stage4Distiller::default();
        let candidate = make_sanitized("I am a data scientist focused on ML pipelines");
        let bullet = distiller.distill_one(candidate);
        assert_eq!(bullet.memory_category, MemoryCategory::User);
    }

    #[test]
    fn test_distill_batch() {
        let distiller = Stage4Distiller::default();
        let candidates = vec![
            make_sanitized("Tip one"),
            make_sanitized("Tip two"),
            make_sanitized("Tip three"),
        ];
        let bullets = distiller.distill(candidates);
        assert_eq!(bullets.len(), 3);
        assert_eq!(bullets[0].content, "Tip one");
        assert_eq!(bullets[2].content, "Tip three");
    }

    // -- Content truncation ------------------------------------------------

    #[test]
    fn test_content_truncation() {
        let distiller = Stage4Distiller::new(20, 3, true);
        let long_text = "a".repeat(50);
        let candidate = make_sanitized(&long_text);
        let bullet = distiller.distill_one(candidate);

        assert!(bullet.content.len() <= 20);
        assert!(bullet.content.ends_with("..."));
    }

    #[test]
    fn test_content_no_truncation_when_under_limit() {
        let distiller = Stage4Distiller::new(500, 3, true);
        let candidate = make_sanitized("short text");
        let bullet = distiller.distill_one(candidate);

        assert_eq!(bullet.content, "short text");
        assert!(!bullet.content.ends_with("..."));
    }

    // -- Code content truncation -------------------------------------------

    #[test]
    fn test_code_content_extraction_fenced() {
        let distiller = Stage4Distiller::default();
        let content = "Example:\n```rust\nfn main() {\n    println!(\"hello\");\n}\n```";
        let candidate = make_sanitized(content);
        let bullet = distiller.distill_one(candidate);

        assert!(bullet.code_content.is_some());
        let code = bullet.code_content.unwrap();
        assert!(code.contains("fn main()"));
    }

    #[test]
    fn test_code_content_truncation_over_max_lines() {
        let distiller = Stage4Distiller::new(500, 3, true);
        let content =
            "Code:\n```\nline1\nline2\nline3\nline4\nline5\n```";
        let candidate = make_sanitized(content);
        let bullet = distiller.distill_one(candidate);

        assert!(bullet.code_content.is_some());
        let code = bullet.code_content.unwrap();
        let lines: Vec<&str> = code.lines().collect();
        // 3 code lines + "// ..." marker = 4 total lines
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[3], "// ...");
    }

    #[test]
    fn test_code_content_none_when_no_code() {
        let distiller = Stage4Distiller::default();
        let candidate = make_sanitized("Plain text with no code at all");
        let bullet = distiller.distill_one(candidate);

        assert!(bullet.code_content.is_none());
    }

    // -- Empty candidates --------------------------------------------------

    #[test]
    fn test_distill_empty_candidates() {
        let distiller = Stage4Distiller::default();
        let bullets = distiller.distill(vec![]);
        assert!(bullets.is_empty());
    }

    // -- Metadata ----------------------------------------------------------

    #[test]
    fn test_metadata_populated() {
        let distiller = Stage4Distiller::default();
        let mut candidate = make_sanitized("some hint");
        candidate.rule_name = "my_rule".to_string();
        candidate.code_ratio = 0.42;
        candidate.filtered_items = vec![FilteredItem {
            layer: "custom".to_string(),
            original: "secret".to_string(),
            replacement: "[REDACTED]".to_string(),
            position: (0, 6),
        }];

        let bullet = distiller.distill_one(candidate);
        assert_eq!(
            bullet.metadata.get("rule_name").and_then(|v| v.as_str()),
            Some("my_rule")
        );
        assert!(
            (bullet
                .metadata
                .get("code_ratio")
                .and_then(|v| v.as_f64())
                .unwrap()
                - 0.42)
                .abs()
                < f64::EPSILON
        );
        assert_eq!(
            bullet
                .metadata
                .get("filtered_items_count")
                .and_then(|v| v.as_u64()),
            Some(1)
        );
    }

    // -- Tags --------------------------------------------------------------

    #[test]
    fn test_tags_auto_generated() {
        let distiller = Stage4Distiller::default();
        let candidate = make_sanitized("hint");
        let bullet = distiller.distill_one(candidate);

        assert_eq!(bullet.tags.len(), 2);
        assert_eq!(bullet.tags[0], "type:method");
        assert_eq!(bullet.tags[1], "section:commands");
    }

    #[test]
    fn test_tags_different_types() {
        let distiller = Stage4Distiller::default();
        let mut candidate = make_sanitized("hint");
        candidate.knowledge_type = KnowledgeType::Pitfall;
        candidate.section = Section::Debugging;

        let bullet = distiller.distill_one(candidate);
        assert_eq!(bullet.tags[0], "type:pitfall");
        assert_eq!(bullet.tags[1], "section:debugging");
    }

    // -- Distilled rule ----------------------------------------------------

    #[test]
    fn test_distilled_rule_generated() {
        let distiller = Stage4Distiller::default();
        let candidate = make_sanitized("Always run clippy before committing");
        let bullet = distiller.distill_one(candidate);

        assert!(bullet.distilled_rule.is_some());
        let rule = bullet.distilled_rule.unwrap();
        assert!(rule.starts_with("[Method]"));
        assert!(rule.contains("Always run clippy"));
    }

    #[test]
    fn test_distilled_rule_disabled() {
        let distiller = Stage4Distiller::new(500, 3, false);
        let candidate = make_sanitized("Some tip");
        let bullet = distiller.distill_one(candidate);

        assert!(bullet.distilled_rule.is_none());
    }

    #[test]
    fn test_distilled_rule_truncated_for_long_content() {
        let distiller = Stage4Distiller::default();
        let long_hint = "x".repeat(300);
        let candidate = make_sanitized(&long_hint);
        let bullet = distiller.distill_one(candidate);

        let rule = bullet.distilled_rule.unwrap();
        // "[Method] " = 9 chars + truncated content (≤200 chars)
        assert!(rule.len() <= 9 + 200);
        assert!(rule.ends_with("..."));
    }

    // -- Related files extraction ------------------------------------------

    #[test]
    fn test_related_files_extraction() {
        let distiller = Stage4Distiller::default();
        let content = "Edit src/main.rs and check Cargo.toml for deps";
        let candidate = make_sanitized(content);
        let bullet = distiller.distill_one(candidate);

        assert!(bullet.related_files.contains(&"Cargo.toml".to_string()));
        assert!(bullet.related_files.contains(&"src/main.rs".to_string()));
    }

    #[test]
    fn test_related_files_empty_when_none() {
        let distiller = Stage4Distiller::default();
        let candidate = make_sanitized("No file references here");
        let bullet = distiller.distill_one(candidate);

        assert!(bullet.related_files.is_empty());
    }

    // -- Embedding ---------------------------------------------------------

    #[test]
    fn test_embedding_initially_none() {
        let distiller = Stage4Distiller::default();
        let candidate = make_sanitized("anything");
        let bullet = distiller.distill_one(candidate);

        assert!(bullet.embedding.is_none());
    }

    // -- Source type -------------------------------------------------------

    #[test]
    fn test_source_type_always_interaction() {
        let distiller = Stage4Distiller::default();
        let candidate = make_sanitized("anything");
        let bullet = distiller.distill_one(candidate);

        assert_eq!(bullet.source_type, SourceType::Interaction);
    }

    // -- Sources propagation -------------------------------------------------

    #[test]
    fn test_sources_propagated_from_sanitized() {
        use chrono::Utc;
        use memorus_core::models::SourceRef;

        let distiller = Stage4Distiller::default();
        let mut candidate = make_sanitized("anything");
        candidate.sources = vec![SourceRef {
            conversation_id: "conv-1".to_string(),
            turn_hash: SourceRef::compute_turn_hash("anything"),
            turn_offset: 7,
            timestamp: Utc::now(),
            role: "assistant".to_string(),
        }];
        let bullet = distiller.distill_one(candidate);
        assert_eq!(bullet.sources.len(), 1);
        assert_eq!(bullet.sources[0].conversation_id, "conv-1");
        assert_eq!(bullet.sources[0].turn_offset, 7);
    }

    #[test]
    fn test_empty_sources_default() {
        let distiller = Stage4Distiller::default();
        let candidate = make_sanitized("anything");
        let bullet = distiller.distill_one(candidate);
        assert!(bullet.sources.is_empty());
    }

    // -- Helper function unit tests ----------------------------------------

    #[test]
    fn test_truncate_content_short() {
        assert_eq!(truncate_content("hello", 10), "hello");
    }

    #[test]
    fn test_truncate_content_exact() {
        assert_eq!(truncate_content("hello", 5), "hello");
    }

    #[test]
    fn test_truncate_content_long() {
        let result = truncate_content("hello world", 8);
        assert!(result.ends_with("..."));
        assert!(result.len() <= 8);
    }

    #[test]
    fn test_generate_tags_all_variants() {
        let tags = generate_tags(&KnowledgeType::Trick, &Section::Workflow);
        assert_eq!(tags, vec!["type:trick", "section:workflow"]);
    }

    #[test]
    fn test_extract_file_paths_multiple() {
        let content = "See config.toml and src/lib.rs for details";
        let paths = extract_file_paths(content);
        assert!(paths.contains(&"config.toml".to_string()));
        assert!(paths.contains(&"src/lib.rs".to_string()));
    }

    #[test]
    fn test_extract_file_paths_dedup() {
        let content = "Edit main.rs then edit main.rs again";
        let paths = extract_file_paths(content);
        // Should contain exactly one occurrence
        assert_eq!(paths.iter().filter(|p| *p == "main.rs").count(), 1);
    }

    #[test]
    fn test_extract_and_truncate_code_indented() {
        let content = "Example:\n    let x = 1;\n    let y = 2;\nEnd.";
        let result = extract_and_truncate_code(content, 3);
        assert!(result.is_some());
        assert!(result.unwrap().contains("let x = 1;"));
    }
}
