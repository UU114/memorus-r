//! Verification hints for Generator search results.
//!
//! Analyzes bullet content and produces advisory hints telling consumers
//! what to verify before acting on a memory. Inspired by Claude Code's
//! "zero-trust verification" principle: memories are claims that were
//! true when written, not guaranteed-current facts.

use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// The kind of verification recommended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationKind {
    /// Content references a file path — verify it still exists.
    FileExists,
    /// Content references a function/symbol — verify it still exists.
    SymbolExists,
    /// Content references a version number — verify it's current.
    VersionCurrent,
    /// Content references a date — verify relevance.
    DateRelevance,
}

/// A single verification hint for a search result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationHint {
    pub kind: VerificationKind,
    /// The specific item that should be verified.
    pub target: String,
    /// Human-readable advisory message.
    pub message: String,
}

// ---------------------------------------------------------------------------
// Regex patterns
// ---------------------------------------------------------------------------

static FILE_PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?:^|[\s`'\x22(])([a-zA-Z0-9_./-]+\.(?:rs|toml|json|yaml|yml|ts|js|py|md|txt|cfg|sh|bat|html|css|lock))\b",
    )
    .expect("valid regex")
});

static VERSION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b[vV]?(\d+\.\d+(?:\.\d+)?)\b").expect("valid regex")
});

static DATE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(\d{4}-\d{2}-\d{2})\b").expect("valid regex")
});

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Generate verification hints for the given content.
pub fn generate_hints(content: &str) -> Vec<VerificationHint> {
    let mut hints = Vec::new();

    // File paths
    for cap in FILE_PATH_RE.captures_iter(content) {
        if let Some(m) = cap.get(1) {
            let path = m.as_str().to_string();
            hints.push(VerificationHint {
                kind: VerificationKind::FileExists,
                target: path.clone(),
                message: format!("Verify that `{path}` still exists in the codebase"),
            });
        }
    }

    // Version numbers
    for cap in VERSION_RE.captures_iter(content) {
        if let Some(m) = cap.get(1) {
            let version = m.as_str().to_string();
            hints.push(VerificationHint {
                kind: VerificationKind::VersionCurrent,
                target: version.clone(),
                message: format!("Verify that version {version} is still current"),
            });
        }
    }

    // Dates
    for cap in DATE_RE.captures_iter(content) {
        if let Some(m) = cap.get(1) {
            let date = m.as_str().to_string();
            hints.push(VerificationHint {
                kind: VerificationKind::DateRelevance,
                target: date.clone(),
                message: format!("Check whether the date {date} is still relevant"),
            });
        }
    }

    // Deduplicate by target
    hints.sort_by(|a, b| a.target.cmp(&b.target));
    hints.dedup_by(|a, b| a.target == b.target);

    hints
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_file_path_hint() {
        let hints = generate_hints("Edit src/main.rs for the fix");
        assert!(hints.iter().any(|h| h.kind == VerificationKind::FileExists
            && h.target == "src/main.rs"));
    }

    #[test]
    fn test_version_hint() {
        let hints = generate_hints("Upgrade to v3.2.1 for the fix");
        assert!(hints.iter().any(|h| h.kind == VerificationKind::VersionCurrent
            && h.target == "3.2.1"));
    }

    #[test]
    fn test_date_hint() {
        let hints = generate_hints("Deadline is 2026-03-05");
        assert!(hints.iter().any(|h| h.kind == VerificationKind::DateRelevance
            && h.target == "2026-03-05"));
    }

    #[test]
    fn test_plain_text_no_hints() {
        let hints = generate_hints("Always run tests before committing code");
        assert!(hints.is_empty());
    }

    #[test]
    fn test_multiple_hints() {
        let hints = generate_hints(
            "Edit src/lib.rs (v2.0.0) before 2026-04-01"
        );
        assert!(hints.iter().any(|h| h.kind == VerificationKind::FileExists));
        assert!(hints.iter().any(|h| h.kind == VerificationKind::VersionCurrent));
        assert!(hints.iter().any(|h| h.kind == VerificationKind::DateRelevance));
    }
}
