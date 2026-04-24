//! TopicPage summariser — LLM-backed with a deterministic fallback.
//!
//! Mirrors `memorus/core/engines/topic/summarizer.py`. The [`Summarizer`]
//! trait is minimal so callers can plug in whichever LLM client they
//! already use; when the LLM path fails the
//! [`FallbackSummarizer`] produces a noun-phrase title + truncated
//! concatenation — deterministic so tests run offline.

use regex::Regex;
use std::sync::OnceLock;

pub const MAX_SUMMARY_WORDS: usize = 200;
pub const FALLBACK_TITLE_WORDS: usize = 8;

/// Output of [`Summarizer::summarize`] — title + narrative + model meta.
#[derive(Debug, Clone, PartialEq)]
pub struct SummaryResult {
    pub title: String,
    pub summary: String,
    pub model_hash: String,
}

/// Trait abstracting LLM + fallback summarisation paths.
pub trait Summarizer {
    /// Produce a title + ≤200-word summary for *bullet_contents*.
    fn summarize(&self, bullet_contents: &[String], hint: Option<&str>) -> SummaryResult;
}

// ---------------------------------------------------------------------------
// Fallback — LLM-free, always available
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone, Copy)]
pub struct FallbackSummarizer;

impl FallbackSummarizer {
    pub const MODEL_HASH: &'static str = "fallback:noun-phrase";
}

impl Summarizer for FallbackSummarizer {
    fn summarize(&self, bullet_contents: &[String], _hint: Option<&str>) -> SummaryResult {
        if bullet_contents.is_empty() {
            return SummaryResult {
                title: "Empty Topic".into(),
                summary: String::new(),
                model_hash: Self::MODEL_HASH.into(),
            };
        }
        let title_seed = bullet_contents
            .iter()
            .find(|c| !c.trim().is_empty())
            .cloned()
            .unwrap_or_default();
        let title = first_noun_phrase(&title_seed, FALLBACK_TITLE_WORDS);
        let joined: String = bullet_contents
            .iter()
            .filter_map(|s| {
                let t = s.trim();
                if t.is_empty() { None } else { Some(t.to_string()) }
            })
            .collect::<Vec<_>>()
            .join("\n");
        let summary = truncate_words(&joined, MAX_SUMMARY_WORDS);
        SummaryResult {
            title,
            summary,
            model_hash: Self::MODEL_HASH.into(),
        }
    }
}

// ---------------------------------------------------------------------------
// LLM path — generic client trait so we don't pull reqwest into memorus-ace
// ---------------------------------------------------------------------------

/// Minimal LLM client surface consumed by [`LlmSummarizer`].
pub trait LlmClient: Send + Sync {
    /// Produce a completion; boxed-error return lets concrete clients keep
    /// their own error types.
    fn complete(
        &self,
        prompt: &str,
        max_tokens: usize,
        model: &str,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>>;
}

pub struct LlmSummarizer<C: LlmClient> {
    client: Option<C>,
    model: String,
    max_tokens: usize,
    fallback: FallbackSummarizer,
}

impl<C: LlmClient> LlmSummarizer<C> {
    pub fn new(client: Option<C>, model: impl Into<String>, max_tokens: usize) -> Self {
        Self {
            client,
            model: model.into(),
            max_tokens,
            fallback: FallbackSummarizer,
        }
    }

    pub fn model_hash(&self) -> &str {
        &self.model
    }
}

impl<C: LlmClient> Summarizer for LlmSummarizer<C> {
    fn summarize(&self, bullet_contents: &[String], hint: Option<&str>) -> SummaryResult {
        let Some(client) = &self.client else {
            return self.fallback.summarize(bullet_contents, hint);
        };

        let prompt = build_prompt(bullet_contents, hint);
        let body = match client.complete(&prompt, self.max_tokens, &self.model) {
            Ok(body) => body,
            Err(e) => {
                tracing::warn!("LlmSummarizer failed ({e}) — using fallback");
                return self.fallback.summarize(bullet_contents, hint);
            }
        };

        let (title, summary) = parse_response(&body);
        if title.is_empty() || summary.is_empty() {
            tracing::info!("LlmSummarizer produced unparseable body — fallback");
            return self.fallback.summarize(bullet_contents, hint);
        }
        SummaryResult {
            title,
            summary: truncate_words(&summary, MAX_SUMMARY_WORDS),
            model_hash: self.model.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// Internals
// ---------------------------------------------------------------------------

fn build_prompt(bullet_contents: &[String], hint: Option<&str>) -> String {
    let mut enumerated = String::new();
    for c in bullet_contents {
        let t = c.trim();
        if t.is_empty() {
            continue;
        }
        enumerated.push_str("- ");
        enumerated.push_str(t);
        enumerated.push('\n');
    }
    let mut prompt = format!(
        "You are summarising a cluster of related engineering notes into a \
single TopicPage.\n\n\
Return *exactly* this structure:\n\
TITLE: <kebab-case title, up to 8 words>\n\
SUMMARY: <flowing narrative, ≤200 words, English>\n\n\
Cluster bullets:\n{enumerated}"
    );
    if let Some(h) = hint {
        if !h.trim().is_empty() {
            prompt.push_str("\n\nContext hint: ");
            prompt.push_str(h.trim());
            prompt.push('\n');
        }
    }
    prompt
}

fn title_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?mi)^\s*TITLE\s*:\s*(.+?)\s*$").expect("valid regex"))
}

fn summary_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?mis)^\s*SUMMARY\s*:\s*(.+)$").expect("valid regex")
    })
}

pub fn parse_response(body: &str) -> (String, String) {
    if body.is_empty() {
        return (String::new(), String::new());
    }
    let title = title_regex()
        .captures(body)
        .and_then(|c| c.get(1).map(|m| m.as_str().trim().to_string()))
        .unwrap_or_default();
    let summary = summary_regex()
        .captures(body)
        .and_then(|c| c.get(1).map(|m| m.as_str().trim().to_string()))
        .unwrap_or_default();
    (title, summary)
}

pub fn truncate_words(text: &str, max_words: usize) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() <= max_words {
        return text.trim().to_string();
    }
    words[..max_words].join(" ").trim().to_string()
}

/// Best-effort title: first sentence up to *max_words* tokens.
pub fn first_noun_phrase(text: &str, max_words: usize) -> String {
    let head = text.lines().next().unwrap_or("");
    // Cut at the first sentence terminator.
    let mut trimmed = head;
    for sep in ["。", "！", "？", ". ", "! ", "? "] {
        if let Some(idx) = trimmed.find(sep) {
            if idx > 0 {
                trimmed = &trimmed[..idx];
                break;
            }
        }
    }
    let tokens: Vec<&str> = trimmed
        .split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '_' || c > '\u{7f}'))
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() {
        let cleaned = trimmed.trim();
        if cleaned.is_empty() {
            "Untitled Topic".into()
        } else {
            cleaned.to_string()
        }
    } else {
        tokens[..tokens.len().min(max_words)].join(" ")
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    struct EchoClient(String);
    impl LlmClient for EchoClient {
        fn complete(
            &self,
            _prompt: &str,
            _max_tokens: usize,
            _model: &str,
        ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
            Ok(self.0.clone())
        }
    }

    struct ErrClient;
    impl LlmClient for ErrClient {
        fn complete(
            &self,
            _prompt: &str,
            _max_tokens: usize,
            _model: &str,
        ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
            Err("llm down".into())
        }
    }

    #[test]
    fn fallback_emits_nonempty_title_and_summary() {
        let bullets = vec![
            "always use pnpm install --frozen-lockfile in CI".to_string(),
            "avoid npm install in CI — lockfile drift".to_string(),
            "enable corepack to pin pnpm".to_string(),
        ];
        let sr = FallbackSummarizer.summarize(&bullets, None);
        assert!(!sr.title.trim().is_empty());
        assert!(!sr.summary.trim().is_empty());
        assert_eq!(sr.model_hash, FallbackSummarizer::MODEL_HASH);
        let wc = sr.summary.split_whitespace().count();
        assert!(wc <= MAX_SUMMARY_WORDS);
    }

    #[test]
    fn fallback_on_empty_input() {
        let sr = FallbackSummarizer.summarize(&[], None);
        assert_eq!(sr.title, "Empty Topic");
        assert!(sr.summary.is_empty());
    }

    #[test]
    fn llm_missing_client_uses_fallback() {
        let s: LlmSummarizer<EchoClient> = LlmSummarizer::new(None, "gpt-4o-mini", 256);
        let sr = s.summarize(&vec!["one".into(), "two".into()], None);
        assert!(sr.model_hash.starts_with("fallback:"));
    }

    #[test]
    fn llm_error_falls_back() {
        let s = LlmSummarizer::new(Some(ErrClient), "gpt-4o-mini", 256);
        let sr = s.summarize(&vec!["x".into()], None);
        assert!(sr.model_hash.starts_with("fallback:"));
    }

    #[test]
    fn llm_parses_title_and_summary() {
        let body = "TITLE: Package Manager Selection\nSUMMARY: Pnpm is preferred for CI.\n";
        let s = LlmSummarizer::new(Some(EchoClient(body.into())), "gpt-4o-mini", 256);
        let sr = s.summarize(&vec!["use pnpm frozen lockfile".into()], None);
        assert_eq!(sr.title, "Package Manager Selection");
        assert!(sr.summary.starts_with("Pnpm is preferred"));
        assert_eq!(sr.model_hash, "gpt-4o-mini");
    }

    #[test]
    fn llm_unparseable_falls_back() {
        let s = LlmSummarizer::new(Some(EchoClient("gibberish".into())), "gpt-4o-mini", 256);
        let sr = s.summarize(&vec!["x".into()], None);
        assert!(sr.model_hash.starts_with("fallback:"));
    }

    #[test]
    fn llm_truncates_long_summary() {
        let big = format!("TITLE: T\nSUMMARY: {}", "word ".repeat(500));
        let s = LlmSummarizer::new(Some(EchoClient(big)), "gpt-4o-mini", 256);
        let sr = s.summarize(&vec!["x".into()], None);
        assert!(sr.summary.split_whitespace().count() <= MAX_SUMMARY_WORDS);
    }

    #[test]
    fn parse_response_handles_noise() {
        let (t, s) = parse_response("TITLE: Foo\nSUMMARY: Bar baz");
        assert_eq!(t, "Foo");
        assert!(s.starts_with("Bar baz"));
        assert_eq!(parse_response(""), ("".to_string(), "".to_string()));
    }
}
