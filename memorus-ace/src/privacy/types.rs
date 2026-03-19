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
