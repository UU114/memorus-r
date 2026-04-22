//! Derivability penalty for Generator scoring.
//!
//! Detects content that could be derived from code, git, or config files
//! and applies a scoring weight modifier. Memories are still stored but
//! rank lower in search results.
//!
//! Inspired by Claude Code's "non-derivability" principle.

use std::sync::LazyLock;

use regex::Regex;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Result of derivability analysis on bullet content.
#[derive(Debug, Clone)]
pub struct DerivabilityPenalty {
    /// Multiplier for final score (0.5..=1.0). Lower = more derivable.
    pub weight_modifier: f64,
    /// Human-readable reasons for the penalty.
    pub reasons: Vec<String>,
}

// ---------------------------------------------------------------------------
// Regex patterns
// ---------------------------------------------------------------------------

/// Bare file paths without surrounding explanatory text.
/// Matches lines that are ONLY a file path (possibly with whitespace).
static BARE_PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^\s*[a-zA-Z0-9_./-]+\.(rs|toml|json|yaml|yml|ts|js|py|md|txt|cfg|sh|bat|html|css|lock)\s*$")
        .expect("valid regex")
});

/// Git-derivable information: commit hashes, branch names, "authored by".
static GIT_INFO_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(commit [0-9a-f]{7,40}|authored by|branch [a-zA-Z0-9_./-]+|merge (request|pull))\b")
        .expect("valid regex")
});

/// Bare config key=value patterns (TOML/YAML/INI style).
static BARE_CONFIG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^\s*[a-zA-Z_][a-zA-Z0-9_]*\s*[=:]\s*\S+\s*$")
        .expect("valid regex")
});

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Compute a derivability penalty for the given content.
///
/// Returns a weight modifier in \[0.5, 1.0\] — lower values indicate more
/// derivable content that should rank lower in search results.
pub fn compute_derivability(content: &str) -> DerivabilityPenalty {
    let mut reasons = Vec::new();
    let mut modifier = 1.0_f64;

    // Bare file paths (no surrounding explanation)
    if BARE_PATH_RE.is_match(content) {
        modifier *= 0.8;
        reasons.push("bare file path reference".to_string());
    }

    // Git-derivable info
    if GIT_INFO_RE.is_match(content) {
        modifier *= 0.7;
        reasons.push("git-derivable information".to_string());
    }

    // Bare config values
    let lines: Vec<&str> = content.lines().collect();
    let config_lines = lines.iter().filter(|l| BARE_CONFIG_RE.is_match(l)).count();
    let total_lines = lines.len().max(1);
    if config_lines as f64 / total_lines as f64 > 0.5 {
        modifier *= 0.8;
        reasons.push("bare config values".to_string());
    }

    // Clamp to minimum 0.5
    modifier = modifier.max(0.5);

    DerivabilityPenalty {
        weight_modifier: modifier,
        reasons,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normal_content_no_penalty() {
        let result = compute_derivability(
            "When debugging async code, always check for missing .await calls"
        );
        assert!((result.weight_modifier - 1.0).abs() < f64::EPSILON);
        assert!(result.reasons.is_empty());
    }

    #[test]
    fn test_bare_file_path_penalized() {
        let result = compute_derivability("src/main.rs");
        assert!(result.weight_modifier < 1.0);
        assert!(result.reasons.iter().any(|r| r.contains("file path")));
    }

    #[test]
    fn test_git_info_penalized() {
        let result = compute_derivability(
            "This was fixed in commit a1b2c3d4e5f6 by the team"
        );
        assert!(result.weight_modifier < 1.0);
        assert!(result.reasons.iter().any(|r| r.contains("git")));
    }

    #[test]
    fn test_bare_config_penalized() {
        let content = "max_retries = 3\ntimeout = 30\nhost = localhost";
        let result = compute_derivability(content);
        assert!(result.weight_modifier < 1.0);
        assert!(result.reasons.iter().any(|r| r.contains("config")));
    }

    #[test]
    fn test_combined_penalties_multiplicative() {
        // Content with both git info and bare path
        let content = "commit a1b2c3d4e5f6\nsrc/main.rs";
        let result = compute_derivability(content);
        // Should have both penalties applied
        assert!(result.weight_modifier <= 0.7 * 0.8 + f64::EPSILON);
        assert!(result.reasons.len() >= 2);
    }

    #[test]
    fn test_penalty_floor_at_half() {
        // Even with all penalties, should not drop below 0.5
        let content = "commit a1b2c3d4e5f6\nsrc/main.rs\nmax = 3\nport = 8080\nhost = x";
        let result = compute_derivability(content);
        assert!(result.weight_modifier >= 0.5);
    }

    #[test]
    fn test_file_path_with_context_not_penalized() {
        // A file path embedded in explanatory text is NOT a bare path
        let result = compute_derivability(
            "Edit src/main.rs to add the new error handler for timeouts"
        );
        // BARE_PATH_RE requires the path to be the ENTIRE line
        assert!((result.weight_modifier - 1.0).abs() < f64::EPSILON);
    }
}
