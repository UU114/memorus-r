//! Stage 2 — Classification and scoring of detected patterns.
//!
//! Takes [`DetectedPattern`]s from Stage 1 and produces [`ScoredCandidate`]s
//! with information-density-adjusted scores, automatic section classification,
//! and enriched entity/tool metadata.

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::RegexSet;

use memorus_core::models::{KnowledgeType, Section, SourceRef};
use memorus_core::purpose::{apply_purpose, PoolPurpose};

use crate::reflector::rules::{DetectedPattern, InteractionEvent};

// ---------------------------------------------------------------------------
// Output type
// ---------------------------------------------------------------------------

/// A scored and classified candidate produced by Stage 2.
#[derive(Debug, Clone)]
pub struct ScoredCandidate {
    pub knowledge_type: KnowledgeType,
    pub section: Section,
    pub instructivity_score: u8,
    pub content_hint: String,
    pub code_ratio: f64,
    pub related_tools: Vec<String>,
    pub key_entities: Vec<String>,
    pub rule_name: String,
    /// References to the original conversation turns; populated from
    /// [`InteractionEvent::conversation_id`] and
    /// [`InteractionEvent::turn_offset`] when both are present. Empty
    /// otherwise (ad-hoc ingestion, manual `learn`, etc.).
    pub sources: Vec<SourceRef>,
}

// ---------------------------------------------------------------------------
// Stage2Scorer
// ---------------------------------------------------------------------------

/// Applies information-density scoring, section classification, and entity
/// enrichment to detected patterns.
pub struct Stage2Scorer {
    threshold: u8,
    distill_bonus: f64,
    /// Optional pool purpose. When present, scores are adjusted via
    /// [`apply_purpose`] before threshold filtering so excluded topics
    /// can drop below `threshold` and get filtered out.
    purpose: Option<PoolPurpose>,
}

impl Default for Stage2Scorer {
    fn default() -> Self {
        Self {
            threshold: 30,
            distill_bonus: 0.0,
            purpose: None,
        }
    }
}

impl Stage2Scorer {
    /// Create a scorer with custom threshold and distill bonus.
    pub fn new(threshold: u8, distill_bonus: f64) -> Self {
        Self {
            threshold,
            distill_bonus,
            purpose: None,
        }
    }

    /// Create a scorer wired to a pool purpose (STORY-R098).
    pub fn with_purpose(threshold: u8, distill_bonus: f64, purpose: PoolPurpose) -> Self {
        Self {
            threshold,
            distill_bonus,
            purpose: Some(purpose),
        }
    }

    /// Attach (or replace) the pool purpose on an existing scorer.
    pub fn set_purpose(&mut self, purpose: Option<PoolPurpose>) {
        self.purpose = purpose;
    }

    /// Score and classify a batch of detected patterns, filtering those below
    /// the threshold.
    pub fn score(
        &self,
        patterns: Vec<DetectedPattern>,
        event: &InteractionEvent,
    ) -> Vec<ScoredCandidate> {
        let combined = format!("{} {}", event.user_message, event.assistant_response);
        // `combined` is identical for every pattern in the batch, so density is
        // invariant — compute it once instead of per-pattern inside the loop.
        let density = compute_density(&combined);

        patterns
            .into_iter()
            .filter_map(|p| {
                let mut raw =
                    p.base_score as f64 * (0.6 + 0.4 * density / 100.0) + self.distill_bonus;
                // Apply purpose-driven adjustment BEFORE threshold filtering
                // so excluded topics can actually be filtered out.
                if let Some(purpose) = self.purpose.as_ref() {
                    raw = apply_purpose(raw, &combined, Some(purpose));
                }
                let score = raw.clamp(0.0, 100.0) as u8;

                if score < self.threshold {
                    return None;
                }

                let section = classify_section(&p.content_hint, &event.user_message);
                let mut tools = p.related_tools;
                let extra_tools = extract_related_tools(&event.tool_calls, &combined);
                for t in extra_tools {
                    if !tools.contains(&t) {
                        tools.push(t);
                    }
                }

                let mut entities = p.key_entities;
                let extra_entities = extract_key_entities(&combined);
                for e in extra_entities {
                    if !entities.contains(&e) {
                        entities.push(e);
                    }
                }

                let sources = build_sources_from_event(event);

                Some(ScoredCandidate {
                    knowledge_type: p.knowledge_type,
                    section,
                    instructivity_score: score,
                    content_hint: p.content_hint,
                    code_ratio: p.code_ratio,
                    related_tools: tools,
                    key_entities: entities,
                    rule_name: p.rule_name,
                    sources,
                })
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Source tracking
// ---------------------------------------------------------------------------

/// Build a single-element [`SourceRef`] list from an event when the caller
/// tracks conversation identity. Returns an empty Vec when the event has no
/// `conversation_id`, matching the Python behavior in
/// `BulletDistiller._build_sources`.
fn build_sources_from_event(event: &InteractionEvent) -> Vec<SourceRef> {
    let conversation_id = match event.conversation_id.as_ref() {
        Some(id) if !id.is_empty() => id.clone(),
        _ => return Vec::new(),
    };

    let (role, turn_text) = if !event.assistant_response.is_empty() {
        ("assistant", event.assistant_response.as_str())
    } else {
        ("user", event.user_message.as_str())
    };

    let turn_hash = SourceRef::compute_turn_hash(turn_text);
    let turn_offset = event.turn_offset.unwrap_or(0);

    vec![SourceRef {
        conversation_id,
        turn_hash,
        turn_offset,
        timestamp: event.timestamp,
        role: role.to_string(),
    }]
}

// ---------------------------------------------------------------------------
// Information density
// ---------------------------------------------------------------------------

/// Compute information density as the ratio of unique words to total words,
/// scaled to 0-100.
fn compute_density(text: &str) -> f64 {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return 0.0;
    }
    let unique: HashSet<&str> = words.iter().copied().collect();
    (unique.len() as f64 / words.len() as f64) * 100.0
}

// ---------------------------------------------------------------------------
// Section classification
// ---------------------------------------------------------------------------

/// Pre-compiled regex set for section classification keywords.
static SECTION_PATTERNS: LazyLock<RegexSet> = LazyLock::new(|| {
    RegexSet::new([
        r"(?i)\b(?:command|cli|terminal|shell|cargo|git|npm)\b",      // 0 Commands
        r"(?i)\b(?:error|debug|fix|bug|crash|panic)\b",               // 1 Debugging
        r"(?i)\b(?:design|pattern|struct|module|architecture)\b",     // 2 Architecture
        r"(?i)\b(?:workflow|process|pipeline|deploy|ci)\b",           // 3 Workflow
        r"(?i)\b(?:tool|plugin|extension|ide|editor)\b",              // 4 Tools
        r"(?i)\b(?:pattern|practice|convention|idiom)\b",             // 5 Patterns
        r"(?i)\b(?:prefer|style|format|config)\b",                    // 6 Preferences
    ])
    .expect("section regex set must compile")
});

/// Classify the appropriate [`Section`] based on keyword matching in the
/// content hint and user message.
fn classify_section(content_hint: &str, user_message: &str) -> Section {
    let combined = format!("{} {}", content_hint, user_message);
    let matches: Vec<usize> = SECTION_PATTERNS.matches(&combined).into_iter().collect();

    if matches.is_empty() {
        return Section::General;
    }

    // Return the section corresponding to the first (highest priority) match.
    match matches[0] {
        0 => Section::Commands,
        1 => Section::Debugging,
        2 => Section::Architecture,
        3 => Section::Workflow,
        4 => Section::Tools,
        5 => Section::Patterns,
        6 => Section::Preferences,
        _ => Section::General,
    }
}

// ---------------------------------------------------------------------------
// Key entity extraction
// ---------------------------------------------------------------------------

/// Pre-compiled regex patterns for extracting key entities.
static TOOL_NAMES_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"(?i)\b(cargo|git|npm|pip|rustc|gcc|clang|docker|kubectl|make|cmake|gradle|maven|yarn|pnpm|rustup|clippy|rustfmt)\b")
        .expect("tool names regex must compile")
});

static FILE_PATH_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"\b[\w\-./]+\.(rs|toml|json|yaml|yml|ts|js|py|go|java|c|cpp|h|hpp|md|txt|sh|bat|css|html|xml|sql|proto)\b")
        .expect("file path regex must compile")
});

static ERROR_CODE_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"\b(E\d{4}|RUSTSEC[-–]\d{4}[-–]\d{4})\b")
        .expect("error code regex must compile")
});

static CAMEL_CASE_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"\b[A-Z][a-z]+(?:[A-Z][a-z0-9]*)+\b")
        .expect("camel case regex must compile")
});

static SNAKE_CASE_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
        .expect("snake case regex must compile")
});

/// Extract key entities (tool names, file paths, error codes, technical
/// identifiers) from text.
fn extract_key_entities(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut entities = Vec::new();

    let mut push_unique = |val: &str| {
        let s = val.to_string();
        if seen.insert(s.clone()) {
            entities.push(s);
        }
    };

    for m in TOOL_NAMES_RE.find_iter(text) {
        push_unique(&m.as_str().to_lowercase());
    }
    for m in FILE_PATH_RE.find_iter(text) {
        push_unique(m.as_str());
    }
    for m in ERROR_CODE_RE.find_iter(text) {
        push_unique(m.as_str());
    }
    for m in CAMEL_CASE_RE.find_iter(text) {
        push_unique(m.as_str());
    }
    for m in SNAKE_CASE_RE.find_iter(text) {
        push_unique(m.as_str());
    }

    entities
}

// ---------------------------------------------------------------------------
// Related tools extraction
// ---------------------------------------------------------------------------

/// Known tool keywords to scan for in text.
static TOOL_KEYWORDS_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"(?i)\b(cargo|git|npm|pip|docker|kubectl|make|cmake|rustup|clippy|rustfmt|yarn|pnpm|gradle|maven|gcc|clang|rustc)\b")
        .expect("tool keywords regex must compile")
});

/// Extract related tools from explicit tool_calls and keyword scanning in text.
fn extract_related_tools(tool_calls: &[String], text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut tools = Vec::new();

    // Include explicit tool calls first.
    for tc in tool_calls {
        let lower = tc.to_lowercase();
        if seen.insert(lower.clone()) {
            tools.push(lower);
        }
    }

    // Scan text for tool keywords.
    for m in TOOL_KEYWORDS_RE.find_iter(text) {
        let lower = m.as_str().to_lowercase();
        if seen.insert(lower.clone()) {
            tools.push(lower);
        }
    }

    tools
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;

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

    fn make_pattern(rule_name: &str, base_score: u8) -> DetectedPattern {
        DetectedPattern {
            rule_name: rule_name.to_string(),
            knowledge_type: KnowledgeType::Knowledge,
            base_score,
            content_hint: String::new(),
            code_ratio: 0.0,
            related_tools: vec![],
            key_entities: vec![],
        }
    }

    // -- compute_density -----------------------------------------------------

    #[test]
    fn test_density_empty() {
        assert!((compute_density("") - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_density_all_unique() {
        let density = compute_density("one two three four five");
        assert!(
            (density - 100.0).abs() < f64::EPSILON,
            "all unique words should give 100, got {density}"
        );
    }

    #[test]
    fn test_density_with_duplicates() {
        // 6 words, 3 unique → 50.0
        let density = compute_density("foo bar foo baz bar foo");
        assert!(
            (density - 50.0).abs() < f64::EPSILON,
            "expected 50.0, got {density}"
        );
    }

    #[test]
    fn test_density_single_word() {
        let density = compute_density("hello");
        assert!(
            (density - 100.0).abs() < f64::EPSILON,
            "single word should be 100, got {density}"
        );
    }

    // -- scoring formula -----------------------------------------------------

    #[test]
    fn test_score_formula_high_density() {
        let scorer = Stage2Scorer::new(0, 0.0);
        let event = make_event("alpha bravo charlie delta", "echo foxtrot golf hotel", vec![]);
        // All 8 words unique → density = 100 → multiplier = 0.6 + 0.4 = 1.0
        // score = 80 * 1.0 = 80
        let pattern = make_pattern("test", 80);
        let results = scorer.score(vec![pattern], &event);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].instructivity_score, 80);
    }

    #[test]
    fn test_score_formula_zero_density() {
        let scorer = Stage2Scorer::new(0, 0.0);
        // single word repeated → density → very low but not exactly 0
        // "a a a a" = 4 words, 1 unique → density = 25.0
        // score = 80 * (0.6 + 0.4 * 25/100) = 80 * 0.7 = 56
        let event = make_event("a a", "a a", vec![]);
        let pattern = make_pattern("test", 80);
        let results = scorer.score(vec![pattern], &event);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].instructivity_score, 56);
    }

    #[test]
    fn test_score_formula_with_distill_bonus() {
        let scorer = Stage2Scorer::new(0, 10.0);
        let event = make_event("alpha bravo charlie", "delta echo foxtrot", vec![]);
        // All 6 words unique → density = 100 → score = 50 * 1.0 + 10 = 60
        let pattern = make_pattern("test", 50);
        let results = scorer.score(vec![pattern], &event);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].instructivity_score, 60);
    }

    #[test]
    fn test_score_clamp_to_100() {
        let scorer = Stage2Scorer::new(0, 50.0);
        let event = make_event("unique text", "different words", vec![]);
        let pattern = make_pattern("test", 90);
        let results = scorer.score(vec![pattern], &event);
        assert_eq!(results.len(), 1);
        // 90 * 1.0 + 50 = 140 → clamped to 100
        assert_eq!(results[0].instructivity_score, 100);
    }

    #[test]
    fn test_score_base_zero() {
        let scorer = Stage2Scorer::new(0, 0.0);
        let event = make_event("some text", "other text", vec![]);
        let pattern = make_pattern("test", 0);
        let results = scorer.score(vec![pattern], &event);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].instructivity_score, 0);
    }

    // -- threshold filtering -------------------------------------------------

    #[test]
    fn test_threshold_filters_low_scores() {
        let scorer = Stage2Scorer::new(50, 0.0);
        let event = make_event("a a a a a a a a", "a a a a a a a a", vec![]);
        // density will be very low (~6.25 for 16 words, 1 unique)
        // score = 40 * (0.6 + 0.4 * 6.25/100) = 40 * 0.625 = 25 → below 50
        let pattern = make_pattern("test", 40);
        let results = scorer.score(vec![pattern], &event);
        assert!(results.is_empty(), "score below threshold should be filtered");
    }

    #[test]
    fn test_threshold_keeps_high_scores() {
        let scorer = Stage2Scorer::new(30, 0.0);
        let event = make_event("alpha bravo charlie", "delta echo foxtrot", vec![]);
        let pattern = make_pattern("test", 80);
        let results = scorer.score(vec![pattern], &event);
        assert_eq!(results.len(), 1);
    }

    #[test]
    fn test_default_threshold_is_30() {
        let scorer = Stage2Scorer::default();
        assert_eq!(scorer.threshold, 30);
        assert!((scorer.distill_bonus - 0.0).abs() < f64::EPSILON);
    }

    // -- section classification ----------------------------------------------

    #[test]
    fn test_classify_commands() {
        assert_eq!(classify_section("run cargo build", ""), Section::Commands);
        assert_eq!(classify_section("", "use git push"), Section::Commands);
        assert_eq!(classify_section("cli tool", ""), Section::Commands);
        assert_eq!(classify_section("terminal session", ""), Section::Commands);
        assert_eq!(classify_section("npm install", ""), Section::Commands);
    }

    #[test]
    fn test_classify_debugging() {
        assert_eq!(classify_section("fix the error", ""), Section::Debugging);
        assert_eq!(classify_section("debug this", ""), Section::Debugging);
        assert_eq!(classify_section("found a bug", ""), Section::Debugging);
        assert_eq!(classify_section("crash report", ""), Section::Debugging);
        assert_eq!(classify_section("panic at runtime", ""), Section::Debugging);
    }

    #[test]
    fn test_classify_architecture() {
        assert_eq!(
            classify_section("system design", ""),
            Section::Architecture
        );
        assert_eq!(
            classify_section("module structure", ""),
            Section::Architecture
        );
    }

    #[test]
    fn test_classify_workflow() {
        assert_eq!(
            classify_section("deploy pipeline", ""),
            Section::Workflow
        );
        assert_eq!(classify_section("ci process", ""), Section::Workflow);
    }

    #[test]
    fn test_classify_tools() {
        assert_eq!(classify_section("ide plugin", ""), Section::Tools);
        assert_eq!(classify_section("editor extension", ""), Section::Tools);
    }

    #[test]
    fn test_classify_patterns() {
        assert_eq!(
            classify_section("best practice", ""),
            Section::Patterns
        );
        assert_eq!(classify_section("coding convention", ""), Section::Patterns);
        assert_eq!(classify_section("rust idiom", ""), Section::Patterns);
    }

    #[test]
    fn test_classify_preferences() {
        assert_eq!(
            classify_section("prefer tabs", ""),
            Section::Preferences
        );
        assert_eq!(classify_section("format config", ""), Section::Preferences);
        assert_eq!(
            classify_section("coding style", ""),
            Section::Preferences
        );
    }

    #[test]
    fn test_classify_general_default() {
        assert_eq!(
            classify_section("hello world", "something"),
            Section::General
        );
    }

    // -- key entity extraction -----------------------------------------------

    #[test]
    fn test_extract_tool_names() {
        let entities = extract_key_entities("Use cargo and git for this project");
        assert!(entities.contains(&"cargo".to_string()));
        assert!(entities.contains(&"git".to_string()));
    }

    #[test]
    fn test_extract_file_paths() {
        let entities = extract_key_entities("Edit src/main.rs and Cargo.toml");
        assert!(
            entities.iter().any(|e| e.ends_with(".rs")),
            "should find .rs file: {entities:?}"
        );
        assert!(
            entities.iter().any(|e| e.ends_with(".toml")),
            "should find .toml file: {entities:?}"
        );
    }

    #[test]
    fn test_extract_error_codes() {
        let entities = extract_key_entities("Got E0308 type mismatch");
        assert!(
            entities.contains(&"E0308".to_string()),
            "should find error code: {entities:?}"
        );
    }

    #[test]
    fn test_extract_camel_case() {
        let entities = extract_key_entities("Implement MyService for FooBar");
        assert!(entities.contains(&"MyService".to_string()));
        assert!(entities.contains(&"FooBar".to_string()));
    }

    #[test]
    fn test_extract_snake_case() {
        let entities = extract_key_entities("call compute_density and hash_map");
        assert!(entities.contains(&"compute_density".to_string()));
        assert!(entities.contains(&"hash_map".to_string()));
    }

    #[test]
    fn test_extract_entities_empty() {
        let entities = extract_key_entities("");
        assert!(entities.is_empty());
    }

    #[test]
    fn test_extract_entities_dedup() {
        let entities = extract_key_entities("cargo cargo cargo");
        assert_eq!(
            entities.iter().filter(|e| *e == "cargo").count(),
            1,
            "should deduplicate"
        );
    }

    // -- related tools extraction --------------------------------------------

    #[test]
    fn test_extract_related_tools_from_calls() {
        let tools = extract_related_tools(&["Cargo".to_string()], "some text");
        assert!(tools.contains(&"cargo".to_string()));
    }

    #[test]
    fn test_extract_related_tools_from_text() {
        let tools = extract_related_tools(&[], "Use git and npm for builds");
        assert!(tools.contains(&"git".to_string()));
        assert!(tools.contains(&"npm".to_string()));
    }

    #[test]
    fn test_extract_related_tools_dedup() {
        let tools = extract_related_tools(&["git".to_string()], "also use git here");
        assert_eq!(
            tools.iter().filter(|t| *t == "git").count(),
            1,
            "should deduplicate"
        );
    }

    #[test]
    fn test_extract_related_tools_empty() {
        let tools = extract_related_tools(&[], "no tools mentioned");
        assert!(tools.is_empty());
    }

    // -- full integration through scorer -------------------------------------

    #[test]
    fn test_scorer_enriches_entities_and_tools() {
        let scorer = Stage2Scorer::new(0, 0.0);
        let event = make_event(
            "Fix the cargo build error E0308",
            "Update the MyService struct",
            vec!["cargo"],
        );
        let pattern = DetectedPattern {
            rule_name: "error_fix".to_string(),
            knowledge_type: KnowledgeType::Pitfall,
            base_score: 70,
            content_hint: "fix cargo error".to_string(),
            code_ratio: 0.1,
            related_tools: vec![],
            key_entities: vec![],
        };
        let results = scorer.score(vec![pattern], &event);
        assert_eq!(results.len(), 1);
        let r = &results[0];
        assert_eq!(r.knowledge_type, KnowledgeType::Pitfall);
        assert_eq!(r.section, Section::Commands);
        assert!(r.related_tools.contains(&"cargo".to_string()));
        assert!(r.key_entities.iter().any(|e| e == "E0308"));
        assert!(r.key_entities.iter().any(|e| e == "MyService"));
    }

    #[test]
    fn test_scorer_empty_patterns() {
        let scorer = Stage2Scorer::default();
        let event = make_event("hello", "world", vec![]);
        let results = scorer.score(vec![], &event);
        assert!(results.is_empty());
    }

    // -- Sources propagation from InteractionEvent ----------------------------

    #[test]
    fn test_build_sources_empty_when_no_conversation_id() {
        let event = make_event("u", "a", vec![]);
        let sources = build_sources_from_event(&event);
        assert!(sources.is_empty());
    }

    #[test]
    fn test_build_sources_from_event_with_conversation_id() {
        let mut event = make_event("user q", "assistant a", vec![]);
        event.conversation_id = Some("conv-xyz".to_string());
        event.turn_offset = Some(3);
        let sources = build_sources_from_event(&event);
        assert_eq!(sources.len(), 1);
        assert_eq!(sources[0].conversation_id, "conv-xyz");
        assert_eq!(sources[0].turn_offset, 3);
        assert_eq!(sources[0].role, "assistant");
    }

    #[test]
    fn test_build_sources_default_offset_is_zero() {
        let mut event = make_event("user q", "assistant a", vec![]);
        event.conversation_id = Some("conv-xyz".to_string());
        event.turn_offset = None;
        let sources = build_sources_from_event(&event);
        assert_eq!(sources[0].turn_offset, 0);
    }

    #[test]
    fn test_scored_candidate_includes_sources() {
        let scorer = Stage2Scorer::new(0, 0.0);
        let mut event = make_event("question", "answer", vec![]);
        event.conversation_id = Some("c1".to_string());
        event.turn_offset = Some(2);
        let pattern = make_pattern("rule", 50);
        let results = scorer.score(vec![pattern], &event);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].sources.len(), 1);
        assert_eq!(results[0].sources[0].conversation_id, "c1");
        assert_eq!(results[0].sources[0].turn_offset, 2);
    }

    #[test]
    fn test_scorer_multiple_patterns() {
        let scorer = Stage2Scorer::new(0, 0.0);
        let event = make_event("alpha bravo charlie", "delta echo foxtrot", vec![]);
        let p1 = make_pattern("rule_a", 60);
        let p2 = make_pattern("rule_b", 80);
        let results = scorer.score(vec![p1, p2], &event);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].rule_name, "rule_a");
        assert_eq!(results[1].rule_name, "rule_b");
    }

    #[test]
    fn test_scorer_partial_filter() {
        let scorer = Stage2Scorer::new(50, 0.0);
        let event = make_event("alpha bravo charlie delta", "echo foxtrot golf hotel", vec![]);
        // density = 100 → high_score = 80 * 1.0 = 80 ✓, low_score = 40 * 1.0 = 40 ✗
        let high = make_pattern("high", 80);
        let low = make_pattern("low", 40);
        let results = scorer.score(vec![high, low], &event);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].rule_name, "high");
    }

    #[test]
    fn test_scorer_preserves_content_hint() {
        let scorer = Stage2Scorer::new(0, 0.0);
        let event = make_event("test", "test", vec![]);
        let mut pattern = make_pattern("test", 50);
        pattern.content_hint = "important hint text".to_string();
        let results = scorer.score(vec![pattern], &event);
        assert_eq!(results[0].content_hint, "important hint text");
    }

    #[test]
    fn test_scorer_preserves_code_ratio() {
        let scorer = Stage2Scorer::new(0, 0.0);
        let event = make_event("test", "test", vec![]);
        let mut pattern = make_pattern("test", 50);
        pattern.code_ratio = 0.42;
        let results = scorer.score(vec![pattern], &event);
        assert!((results[0].code_ratio - 0.42).abs() < f64::EPSILON);
    }

    // -- Purpose integration (STORY-R098) -----------------------------------

    #[test]
    fn test_purpose_keyword_boost_applied() {
        let purpose = PoolPurpose {
            keywords: vec!["rust".into(), "async".into()],
            ..Default::default()
        };
        let scorer_no = Stage2Scorer::new(0, 0.0);
        let scorer_with = Stage2Scorer::with_purpose(0, 0.0, purpose);

        // All unique tokens → density 100 → multiplier 1.0
        let event = make_event(
            "alpha bravo charlie rust",
            "delta echo foxtrot async",
            vec![],
        );
        let pattern = make_pattern("test", 50);

        let r1 = scorer_no.score(vec![pattern.clone()], &event);
        let r2 = scorer_with.score(vec![pattern], &event);
        assert_eq!(r1.len(), 1);
        assert_eq!(r2.len(), 1);
        // With boost, score should be strictly higher.
        assert!(r2[0].instructivity_score > r1[0].instructivity_score);
    }

    #[test]
    fn test_purpose_excluded_penalty_filters_below_threshold() {
        let purpose = PoolPurpose {
            excluded_topics: vec!["frontend".into()],
            ..Default::default()
        };
        // Threshold 30 — penalized score should drop below it.
        let scorer = Stage2Scorer::with_purpose(30, 0.0, purpose);
        let event = make_event(
            "frontend design tips",
            "polish the ui components",
            vec![],
        );
        let pattern = make_pattern("test", 80);
        let results = scorer.score(vec![pattern], &event);
        // 80 * ~0.6-1.0 density * 0.3 penalty ≈ <= 24, below threshold 30.
        assert!(results.is_empty(), "exclusion should push score below threshold");
    }

    #[test]
    fn test_purpose_none_equivalent_to_no_purpose() {
        let mut scorer_a = Stage2Scorer::new(0, 0.0);
        scorer_a.set_purpose(None);
        let scorer_b = Stage2Scorer::new(0, 0.0);
        let event = make_event("alpha bravo", "charlie delta", vec![]);
        let p = make_pattern("t", 60);
        let ra = scorer_a.score(vec![p.clone()], &event);
        let rb = scorer_b.score(vec![p], &event);
        assert_eq!(ra[0].instructivity_score, rb[0].instructivity_score);
    }
}
