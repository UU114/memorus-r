//! Types for the privacy sanitization engine.

/// Result of sanitizing a text input through the privacy engine.
#[derive(Debug, Clone)]
pub struct SanitizeResult {
    /// The cleaned text with all PII replaced.
    pub clean: String,
    /// Details about each individual replacement made.
    pub filtered: Vec<FilteredItem>,
}

/// A single PII replacement within the sanitized text.
#[derive(Debug, Clone)]
pub struct FilteredItem {
    /// Name of the PII layer that matched (e.g. "email", "api_key").
    pub layer: String,
    /// The original matched text.
    pub original: String,
    /// The replacement text inserted.
    pub replacement: String,
    /// Byte position range `(start, end)` in the text *before* this round of
    /// replacement was applied.
    pub position: (usize, usize),
}

/// A user-supplied custom pattern for additional PII filtering.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CustomPattern {
    /// Human-readable name for the pattern.
    pub name: String,
    /// The regex string to compile.
    pub regex_str: String,
    /// The replacement text to insert when the pattern matches.
    pub replacement: String,
}

/// Internal compiled form of [`CustomPattern`].
pub(crate) struct CompiledCustomPattern {
    pub name: String,
    pub compiled: regex::Regex,
    pub replacement: String,
}

/// Error returned when a user-supplied custom pattern fails to compile.
///
/// Carries the offending pattern name + regex so the failure is actionable at
/// construction time (fail-closed: an invalid PII pattern must not be silently
/// dropped, which would leave the data it was meant to redact exposed).
#[derive(Debug)]
pub struct InvalidCustomPattern {
    pub name: String,
    pub regex: String,
    pub source: regex::Error,
}

impl std::fmt::Display for InvalidCustomPattern {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "invalid custom privacy pattern '{}' ({}): {}",
            self.name, self.regex, self.source
        )
    }
}

impl std::error::Error for InvalidCustomPattern {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}
