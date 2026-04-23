//! Pool Purpose — pool-level intent declaration (STORY-R098).
//!
//! Loads `.ace/purpose.md` (YAML frontmatter + Markdown body) that steers
//! Reflector scoring and Team nomination.
//!
//! Path priority:
//!   1. `<project>/.ace/purpose.md` (project-local)
//!   2. `~/.ace/purpose.md` (user-global)
//!   3. None → fallback: empty PoolPurpose (no scoring impact)
//!
//! Project overrides Global **at the field level** (merge, not
//! file-level replacement).
//!
//! Scoring rules (identical to the Python implementation):
//!   - excluded_topic token hit → score *= 0.3
//!   - keyword token hit        → score *= 1.2
//!   - neither                   → unchanged
//!
//! Token matching: lowercase + Unicode word-boundary (NOT substring).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};

/// Default similarity threshold for team nomination.
pub const DEFAULT_NOMINATE_THRESHOLD: f64 = 0.6;

/// Standard purpose directory inside a pool.
pub const PURPOSE_DIR: &str = ".ace";
/// Standard purpose filename.
pub const PURPOSE_FILENAME: &str = "purpose.md";

// ---------------------------------------------------------------------------
// Data model
// ---------------------------------------------------------------------------

/// A pool-level intent declaration.
///
/// Field semantics mirror the Python `PoolPurpose` dataclass so that the
/// same `.ace/purpose.md` file loaded by either runtime produces the same
/// structured data.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolPurpose {
    /// Logical pool identifier, e.g. "team:backend" / "project:xyz" / "global".
    #[serde(default)]
    pub scope: String,
    /// Tokens that boost matching content.
    #[serde(default)]
    pub keywords: Vec<String>,
    /// Tokens that penalize matching content.
    #[serde(default)]
    pub excluded_topics: Vec<String>,
    /// Markdown body (frontmatter stripped).
    #[serde(skip)]
    pub intent_body: String,
    /// Source file the purpose was loaded from.
    #[serde(skip)]
    pub source_path: Option<PathBuf>,
    /// Similarity threshold for nomination.
    #[serde(default = "default_nominate_threshold")]
    pub nominate_threshold: f64,
}

fn default_nominate_threshold() -> f64 {
    DEFAULT_NOMINATE_THRESHOLD
}

impl Default for PoolPurpose {
    fn default() -> Self {
        Self {
            scope: String::new(),
            keywords: Vec::new(),
            excluded_topics: Vec::new(),
            intent_body: String::new(),
            source_path: None,
            nominate_threshold: DEFAULT_NOMINATE_THRESHOLD,
        }
    }
}

impl PoolPurpose {
    /// Return true if this purpose carries no signals.
    pub fn is_empty(&self) -> bool {
        self.scope.is_empty()
            && self.keywords.is_empty()
            && self.excluded_topics.is_empty()
            && self.intent_body.trim().is_empty()
    }
}

// ---------------------------------------------------------------------------
// Tokenization
// ---------------------------------------------------------------------------

/// Lowercase Unicode-aware word tokenization.
///
/// A "word" is a maximal run of code points that are NOT Unicode
/// whitespace, ASCII punctuation, or emoji separators. Hyphens are
/// separators so that compound tokens like "ui-design" split into
/// `{"ui", "design"}` on the **content** side while the keyword side
/// applies an all-tokens-must-hit policy — see [`tokens_contain`].
pub fn tokenize(text: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    if text.is_empty() {
        return out;
    }
    // Lowercase while iterating: use `char::to_lowercase` for Unicode-
    // correct folding (ASCII `to_ascii_lowercase` would miss Cyrillic etc.).
    let mut current = String::new();
    for ch in text.chars() {
        if is_word_char(ch) {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if !current.is_empty() {
            out.insert(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        out.insert(current);
    }
    out
}

/// A word character in our token model is any alphanumeric code point
/// (across any script) plus underscore. Hyphens and punctuation split.
fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// Check whether any of `needles` matches as a whole token (or
/// all-tokens-subset, for compound needles) inside `haystack_tokens`.
pub fn tokens_contain(needles: &[String], haystack_tokens: &HashSet<String>) -> bool {
    for needle in needles {
        let needle_tokens = tokenize(needle);
        if needle_tokens.is_empty() {
            continue;
        }
        if needle_tokens.iter().all(|t| haystack_tokens.contains(t)) {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Scoring
// ---------------------------------------------------------------------------

/// Apply purpose-driven score adjustment.
///
/// Returns `base_score` unchanged when `purpose` is None, empty, or has
/// no keyword/exclusion matches in `content`.
pub fn apply_purpose(base_score: f64, content: &str, purpose: Option<&PoolPurpose>) -> f64 {
    let Some(p) = purpose else {
        return base_score;
    };
    if p.is_empty() {
        return base_score;
    }
    let tokens = tokenize(content);
    if tokens.is_empty() {
        return base_score;
    }
    if tokens_contain(&p.excluded_topics, &tokens) {
        return base_score * 0.3;
    }
    if tokens_contain(&p.keywords, &tokens) {
        return base_score * 1.2;
    }
    base_score
}

// ---------------------------------------------------------------------------
// Loader
// ---------------------------------------------------------------------------

/// Resolve (project_path, global_path) candidates for the purpose file.
///
/// Existence is not checked.
pub fn resolve_purpose_paths(
    project_dir: Option<&Path>,
    home_dir: Option<&Path>,
) -> (PathBuf, PathBuf) {
    let project = project_dir
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let home = home_dir
        .map(|p| p.to_path_buf())
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."));
    let project_path = project.join(PURPOSE_DIR).join(PURPOSE_FILENAME);
    let global_path = home.join(PURPOSE_DIR).join(PURPOSE_FILENAME);
    (project_path, global_path)
}

/// Load a single purpose.md. Returns None if the file is missing or
/// unreadable. Malformed YAML warns once and returns a body-only purpose.
pub fn load_purpose_file(path: &Path) -> Option<PoolPurpose> {
    if !path.is_file() {
        return None;
    }
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            tracing::warn!("failed to read {}: {}", path.display(), e);
            return None;
        }
    };
    Some(parse_purpose_text(&text, Some(path.to_path_buf())))
}

/// Load the effective PoolPurpose, merging project over global at field level.
///
/// Missing files are **not** warnings — this is the common, zero-config case.
pub fn load_pool_purpose(
    project_dir: Option<&Path>,
    home_dir: Option<&Path>,
) -> PoolPurpose {
    let (project_path, global_path) = resolve_purpose_paths(project_dir, home_dir);
    let project = load_purpose_file(&project_path);
    let global = load_purpose_file(&global_path);

    match (project, global) {
        (Some(p), Some(g)) => merge_fields(p, g),
        (Some(p), None) => p,
        (None, Some(g)) => g,
        (None, None) => PoolPurpose::default(),
    }
}

fn merge_fields(primary: PoolPurpose, fallback: PoolPurpose) -> PoolPurpose {
    let scope = if primary.scope.is_empty() {
        fallback.scope
    } else {
        primary.scope
    };
    let keywords = if primary.keywords.is_empty() {
        fallback.keywords
    } else {
        primary.keywords
    };
    let excluded_topics = if primary.excluded_topics.is_empty() {
        fallback.excluded_topics
    } else {
        primary.excluded_topics
    };
    let intent_body = if primary.intent_body.trim().is_empty() {
        fallback.intent_body
    } else {
        primary.intent_body
    };
    let source_path = primary.source_path.or(fallback.source_path);
    let nominate_threshold = if (primary.nominate_threshold - DEFAULT_NOMINATE_THRESHOLD).abs()
        < f64::EPSILON
    {
        fallback.nominate_threshold
    } else {
        primary.nominate_threshold
    };
    PoolPurpose {
        scope,
        keywords,
        excluded_topics,
        intent_body,
        source_path,
        nominate_threshold,
    }
}

/// Warn-once set: paths that have already emitted a malformed-YAML warning.
fn warned_paths() -> &'static Mutex<HashSet<String>> {
    static WARNED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    WARNED.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Parse frontmatter + body into a PoolPurpose (pub(crate) for tests).
pub fn parse_purpose_text(text: &str, source_path: Option<PathBuf>) -> PoolPurpose {
    // Detect `---\n...---\n` frontmatter.
    let (front, body) = split_frontmatter(text);

    let Some(front) = front else {
        return PoolPurpose {
            intent_body: body.trim().to_string(),
            source_path,
            ..Default::default()
        };
    };

    match serde_yaml::from_str::<serde_yaml::Value>(front) {
        Ok(val) => from_yaml_value(val, body.trim().to_string(), source_path),
        Err(e) => {
            let key = source_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "<memory>".to_string());
            let mut lock = warned_paths().lock().expect("warned_paths mutex");
            if !lock.contains(&key) {
                tracing::warn!("malformed YAML frontmatter in {}: {}", key, e);
                lock.insert(key);
            }
            PoolPurpose {
                intent_body: body.trim().to_string(),
                source_path,
                ..Default::default()
            }
        }
    }
}

/// Split `text` into (Some(frontmatter), body) if it starts with a YAML
/// frontmatter block delimited by `---`, else returns (None, full text).
fn split_frontmatter(text: &str) -> (Option<&str>, &str) {
    // Must start with "---" followed by newline.
    let after_open = if let Some(stripped) = text.strip_prefix("---\n") {
        stripped
    } else if let Some(stripped) = text.strip_prefix("---\r\n") {
        stripped
    } else {
        return (None, text);
    };

    // Find the closing "---" on its own line.
    // We scan for "\n---" followed by end-of-line or EOF.
    let mut search_start = 0usize;
    while let Some(pos) = after_open[search_start..].find("\n---") {
        let abs = search_start + pos;
        let after_close = &after_open[abs + 4..];
        if after_close.is_empty()
            || after_close.starts_with('\n')
            || after_close.starts_with("\r\n")
        {
            let front = &after_open[..abs];
            // Step past the closing "---" AND its trailing newline if present.
            let mut body_start = abs + 4;
            if after_close.starts_with("\r\n") {
                body_start += 2;
            } else if after_close.starts_with('\n') {
                body_start += 1;
            }
            let body = &after_open[body_start.min(after_open.len())..];
            return (Some(front), body);
        }
        search_start = abs + 4;
    }

    // No closing delimiter — treat entire text as body.
    (None, text)
}

fn from_yaml_value(
    val: serde_yaml::Value,
    body: String,
    source_path: Option<PathBuf>,
) -> PoolPurpose {
    let map = match val {
        serde_yaml::Value::Mapping(m) => m,
        _ => {
            return PoolPurpose {
                intent_body: body,
                source_path,
                ..Default::default()
            };
        }
    };

    let scope = map
        .get("scope")
        .and_then(|v| match v {
            serde_yaml::Value::String(s) => Some(s.clone()),
            serde_yaml::Value::Number(n) => Some(n.to_string()),
            _ => None,
        })
        .unwrap_or_default();

    let keywords = map
        .get("keywords")
        .map(as_string_list)
        .unwrap_or_default();

    let excluded_topics = map
        .get("excluded_topics")
        .map(as_string_list)
        .unwrap_or_default();

    let nominate_threshold = map
        .get("nominate_threshold")
        .and_then(|v| match v {
            serde_yaml::Value::Number(n) => n.as_f64(),
            serde_yaml::Value::String(s) => s.parse::<f64>().ok(),
            _ => None,
        })
        .unwrap_or(DEFAULT_NOMINATE_THRESHOLD);

    PoolPurpose {
        scope,
        keywords,
        excluded_topics,
        intent_body: body,
        source_path,
        nominate_threshold,
    }
}

fn as_string_list(val: &serde_yaml::Value) -> Vec<String> {
    match val {
        serde_yaml::Value::Sequence(seq) => seq
            .iter()
            .filter_map(|v| match v {
                serde_yaml::Value::String(s) => {
                    let t = s.trim();
                    (!t.is_empty()).then(|| t.to_string())
                }
                serde_yaml::Value::Number(n) => Some(n.to_string()),
                _ => None,
            })
            .collect(),
        serde_yaml::Value::String(s) => s
            .split(',')
            .filter_map(|t| {
                let t = t.trim();
                (!t.is_empty()).then(|| t.to_string())
            })
            .collect(),
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Template helper
// ---------------------------------------------------------------------------

/// Return a ready-to-commit template purpose.md body.
pub fn purpose_template(scope: &str) -> String {
    format!(
        "---\n\
         scope: {}\n\
         keywords: []\n\
         excluded_topics: []\n\
         nominate_threshold: 0.6\n\
         ---\n\
         \n\
         # Purpose\n\
         Describe what this pool cares about. Mention the domain,\n\
         the kinds of knowledge you want to capture, and anything that\n\
         should explicitly stay out of this pool.\n",
        scope
    )
}

// ---------------------------------------------------------------------------
// Prompt context + similarity helpers
// ---------------------------------------------------------------------------

/// Render purpose for LLM prompt injection. Returns an empty string when
/// the purpose is absent or has no body, so callers can unconditionally
/// prepend the result.
pub fn purpose_prompt_context(purpose: Option<&PoolPurpose>) -> String {
    let Some(p) = purpose else {
        return String::new();
    };
    if p.intent_body.trim().is_empty() {
        return String::new();
    }
    let kw = if p.keywords.is_empty() {
        "(none)".to_string()
    } else {
        p.keywords.join(", ")
    };
    format!(
        "[Context]\nPool purpose: {}\nKeywords: {}\n",
        p.intent_body.trim(),
        kw
    )
}

/// Concatenate intent_body and keywords into a single string for embedding.
pub fn purpose_text_for_embedding(purpose: &PoolPurpose) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !purpose.intent_body.trim().is_empty() {
        parts.push(purpose.intent_body.trim().to_string());
    }
    if !purpose.keywords.is_empty() {
        parts.push(purpose.keywords.join(" "));
    }
    parts.join("\n")
}

/// Cosine similarity between two dense vectors. Returns 0.0 for mismatched
/// dimensions, empty inputs, or zero-norm vectors.
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || b.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_word_boundary_not_substring() {
        let t = tokenize("I use Rust for systems programming.");
        assert!(t.contains("rust"));
        assert!(t.contains("systems"));
        assert!(!t.contains("rusty"));
    }

    #[test]
    fn tokenize_unicode_chinese_and_emoji() {
        let t = tokenize("后端 backend 开发 🚀 perf");
        assert!(t.contains("后端"));
        assert!(t.contains("开发"));
        assert!(t.contains("backend"));
        assert!(t.contains("perf"));
    }

    #[test]
    fn tokenize_lowercase_and_dedup() {
        let t = tokenize("CARGO Cargo cargo");
        assert_eq!(t.len(), 1);
        assert!(t.contains("cargo"));
    }

    #[test]
    fn apply_purpose_none_and_empty_noop() {
        assert!((apply_purpose(80.0, "anything", None) - 80.0).abs() < f64::EPSILON);
        let empty = PoolPurpose::default();
        assert!((apply_purpose(80.0, "anything", Some(&empty)) - 80.0).abs() < f64::EPSILON);
    }

    #[test]
    fn apply_purpose_keyword_boost() {
        let p = PoolPurpose {
            keywords: vec!["rust".into(), "async".into()],
            ..Default::default()
        };
        let out = apply_purpose(50.0, "Async Rust tips for production", Some(&p));
        assert!((out - 60.0).abs() < 1e-9);
    }

    #[test]
    fn apply_purpose_excluded_penalty() {
        let p = PoolPurpose {
            keywords: vec!["rust".into()],
            excluded_topics: vec!["frontend".into(), "ui-design".into()],
            ..Default::default()
        };
        let out = apply_purpose(80.0, "Frontend UI tweaks", Some(&p));
        assert!((out - 80.0 * 0.3).abs() < 1e-9);
    }

    #[test]
    fn apply_purpose_exclusion_beats_keyword() {
        let p = PoolPurpose {
            keywords: vec!["rust".into()],
            excluded_topics: vec!["frontend".into()],
            ..Default::default()
        };
        let out = apply_purpose(80.0, "Rust frontend tweaks", Some(&p));
        assert!((out - 80.0 * 0.3).abs() < 1e-9);
    }

    #[test]
    fn apply_purpose_word_boundary_not_substring() {
        let p = PoolPurpose {
            keywords: vec!["rust".into()],
            ..Default::default()
        };
        let out = apply_purpose(50.0, "a rusty old pipe", Some(&p));
        assert!((out - 50.0).abs() < f64::EPSILON);
    }

    #[test]
    fn apply_purpose_multi_token_keyword() {
        let p = PoolPurpose {
            excluded_topics: vec!["ui-design".into()],
            ..Default::default()
        };
        let out = apply_purpose(50.0, "Some UI design improvements", Some(&p));
        assert!((out - 50.0 * 0.3).abs() < 1e-9);
    }

    #[test]
    fn apply_purpose_unicode_keyword() {
        let p = PoolPurpose {
            keywords: vec!["后端".into()],
            ..Default::default()
        };
        let out = apply_purpose(50.0, "后端 服务", Some(&p));
        assert!((out - 60.0).abs() < 1e-9);
    }

    // ---- Loader -------------------------------------------------------

    fn write_purpose(dir: &Path, body: &str) -> PathBuf {
        let ace_dir = dir.join(PURPOSE_DIR);
        fs::create_dir_all(&ace_dir).unwrap();
        let path = ace_dir.join(PURPOSE_FILENAME);
        fs::write(&path, body).unwrap();
        path
    }

    #[test]
    fn load_missing_returns_empty() {
        let tmp = tempfile::tempdir().unwrap();
        let proj = tmp.path().join("proj");
        let home = tmp.path().join("home");
        fs::create_dir_all(&proj).unwrap();
        fs::create_dir_all(&home).unwrap();
        let p = load_pool_purpose(Some(&proj), Some(&home));
        assert!(p.is_empty());
        assert!(p.source_path.is_none());
    }

    #[test]
    fn load_project_only() {
        let tmp = tempfile::tempdir().unwrap();
        let proj = tmp.path().join("proj");
        let home = tmp.path().join("home");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&proj).unwrap();
        write_purpose(
            &proj,
            "---\nscope: project:backend\nkeywords: [rust, async]\nexcluded_topics: [frontend]\n---\n\n# Purpose\nBackend best practices.\n",
        );
        let p = load_pool_purpose(Some(&proj), Some(&home));
        assert_eq!(p.scope, "project:backend");
        assert_eq!(p.keywords, vec!["rust", "async"]);
        assert_eq!(p.excluded_topics, vec!["frontend"]);
        assert!(p.intent_body.contains("Backend best practices"));
    }

    #[test]
    fn load_global_only() {
        let tmp = tempfile::tempdir().unwrap();
        let proj = tmp.path().join("proj");
        let home = tmp.path().join("home");
        fs::create_dir_all(&proj).unwrap();
        fs::create_dir_all(&home).unwrap();
        write_purpose(
            &home,
            "---\nscope: global\nkeywords: [rust]\n---\n\nGlobal body.\n",
        );
        let p = load_pool_purpose(Some(&proj), Some(&home));
        assert_eq!(p.scope, "global");
        assert_eq!(p.keywords, vec!["rust"]);
    }

    #[test]
    fn load_project_overrides_global_per_field() {
        let tmp = tempfile::tempdir().unwrap();
        let proj = tmp.path().join("proj");
        let home = tmp.path().join("home");
        fs::create_dir_all(&proj).unwrap();
        fs::create_dir_all(&home).unwrap();
        write_purpose(
            &home,
            "---\nscope: global\nkeywords: [python]\nexcluded_topics: [marketing]\n---\nGlobal\n",
        );
        write_purpose(
            &proj,
            "---\nscope: project:backend\nkeywords: [rust]\n---\nProject\n",
        );
        let p = load_pool_purpose(Some(&proj), Some(&home));
        assert_eq!(p.scope, "project:backend");
        assert_eq!(p.keywords, vec!["rust"]);
        // Project did NOT declare excluded_topics, so global fills the gap.
        assert_eq!(p.excluded_topics, vec!["marketing"]);
    }

    #[test]
    fn load_malformed_yaml_recovers_with_body() {
        let tmp = tempfile::tempdir().unwrap();
        let proj = tmp.path().join("proj");
        let home = tmp.path().join("home");
        fs::create_dir_all(&proj).unwrap();
        fs::create_dir_all(&home).unwrap();
        write_purpose(
            &proj,
            "---\nkeywords: [unterminated\n---\n\nbody only\n",
        );
        let p = load_pool_purpose(Some(&proj), Some(&home));
        assert!(p.keywords.is_empty());
        assert!(p.intent_body.contains("body only"));
    }

    #[test]
    fn load_no_frontmatter_becomes_body() {
        let tmp = tempfile::tempdir().unwrap();
        let proj = tmp.path().join("proj");
        let home = tmp.path().join("home");
        fs::create_dir_all(&proj).unwrap();
        fs::create_dir_all(&home).unwrap();
        write_purpose(&proj, "# Purpose\nJust a body, no YAML.\n");
        let p = load_pool_purpose(Some(&proj), Some(&home));
        assert!(p.keywords.is_empty());
        assert!(p.intent_body.contains("Just a body"));
    }

    #[test]
    fn split_frontmatter_extracts_correctly() {
        let (front, body) = split_frontmatter("---\nkey: value\n---\nbody\n");
        assert_eq!(front.unwrap().trim(), "key: value");
        assert_eq!(body.trim(), "body");
    }

    #[test]
    fn split_frontmatter_missing_returns_none() {
        let (front, body) = split_frontmatter("no frontmatter here\n");
        assert!(front.is_none());
        assert_eq!(body, "no frontmatter here\n");
    }

    // ---- Template / prompt context / similarity ------------------------

    #[test]
    fn template_parses_roundtrip() {
        let text = purpose_template("team:backend");
        let p = parse_purpose_text(&text, None);
        assert_eq!(p.scope, "team:backend");
        assert!(p.keywords.is_empty());
        assert!(p.excluded_topics.is_empty());
    }

    #[test]
    fn prompt_context_empty_cases() {
        assert_eq!(purpose_prompt_context(None), "");
        let p = PoolPurpose {
            keywords: vec!["rust".into()],
            ..Default::default()
        };
        assert_eq!(purpose_prompt_context(Some(&p)), "");
    }

    #[test]
    fn prompt_context_renders_body_and_keywords() {
        let p = PoolPurpose {
            keywords: vec!["rust".into(), "async".into()],
            intent_body: "Backend best practices.".into(),
            ..Default::default()
        };
        let out = purpose_prompt_context(Some(&p));
        assert!(out.contains("Pool purpose: Backend best practices."));
        assert!(out.contains("Keywords: rust, async"));
    }

    #[test]
    fn cosine_similarity_cases() {
        let v = vec![1.0, 2.0, 3.0];
        assert!((cosine_similarity(&v, &v) - 1.0).abs() < 1e-9);
        assert!((cosine_similarity(&[1.0, 0.0], &[0.0, 1.0])).abs() < 1e-9);
        assert!((cosine_similarity(&[1.0], &[1.0, 2.0])).abs() < f64::EPSILON);
        assert!((cosine_similarity(&[0.0, 0.0], &[1.0, 2.0])).abs() < f64::EPSILON);
    }

    #[test]
    fn default_threshold_constant() {
        assert!((DEFAULT_NOMINATE_THRESHOLD - 0.6).abs() < f64::EPSILON);
    }
}
