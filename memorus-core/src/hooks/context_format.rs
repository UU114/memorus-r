//! Context formatting utilities for rendering bullet memories in different output formats.

use crate::models::bullet::BulletMetadata;
use serde::{Deserialize, Serialize};

/// Output format for rendering recalled bullet memories.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ContextFormat {
    /// XML-tagged output (e.g., for Claude-style system prompts).
    Xml,
    /// Markdown bullet list (default).
    #[default]
    Markdown,
    /// Plain text, one bullet per line.
    Plain,
}

/// Estimate the token count of a text string.
///
/// Uses a simple heuristic: word_count * 1.3, which approximates BPE tokenizer
/// behavior for English text.
pub fn estimate_tokens(text: &str) -> usize {
    let word_count = text.split_whitespace().count();
    ((word_count as f64) * 1.3).ceil() as usize
}

/// Format a slice of bullets into a string using the specified format.
///
/// If `max_tokens` is provided, the output is truncated to fit within the token budget.
/// Bullets are included in order until the budget is exhausted.
pub fn format_context(
    bullets: &[BulletMetadata],
    format: &ContextFormat,
    max_tokens: Option<usize>,
) -> String {
    let full = match format {
        ContextFormat::Xml => format_xml(bullets),
        ContextFormat::Markdown => format_markdown(bullets),
        ContextFormat::Plain => format_plain(bullets),
    };

    match max_tokens {
        Some(limit) if limit > 0 => truncate_to_tokens(bullets, format, limit),
        _ => full,
    }
}

/// Truncate output by including bullets one-by-one until the token budget is hit.
fn truncate_to_tokens(
    bullets: &[BulletMetadata],
    format: &ContextFormat,
    max_tokens: usize,
) -> String {
    let mut included = Vec::new();
    let mut current_tokens = 0usize;

    // Account for wrapper overhead tokens
    let wrapper_overhead = match format {
        ContextFormat::Xml => estimate_tokens("<memories>\n</memories>"),
        ContextFormat::Markdown => estimate_tokens("## Recalled Memories\n"),
        ContextFormat::Plain => 0,
    };
    current_tokens += wrapper_overhead;

    for bullet in bullets {
        let single = format_single(bullet, format);
        let bullet_tokens = estimate_tokens(&single);
        if current_tokens + bullet_tokens > max_tokens {
            break;
        }
        current_tokens += bullet_tokens;
        included.push(bullet);
    }

    match format {
        ContextFormat::Xml => format_xml(&included.into_iter().cloned().collect::<Vec<_>>()),
        ContextFormat::Markdown => {
            format_markdown(&included.into_iter().cloned().collect::<Vec<_>>())
        }
        ContextFormat::Plain => format_plain(&included.into_iter().cloned().collect::<Vec<_>>()),
    }
}

/// Format a single bullet for token estimation purposes.
fn format_single(bullet: &BulletMetadata, format: &ContextFormat) -> String {
    match format {
        ContextFormat::Xml => {
            let tags = if bullet.tags.is_empty() {
                String::new()
            } else {
                format!(" tags=\"{}\"", bullet.tags.join(","))
            };
            format!(
                "  <memory score=\"{}\"{}>\n    {}\n  </memory>\n",
                bullet.instructivity_score, tags, bullet.content
            )
        }
        ContextFormat::Markdown => {
            let tags = if bullet.tags.is_empty() {
                String::new()
            } else {
                format!(" `{}`", bullet.tags.join("` `"))
            };
            format!(
                "- **[{}]** {}{}\n",
                bullet.instructivity_score, bullet.content, tags
            )
        }
        ContextFormat::Plain => {
            format!("[{}] {}\n", bullet.instructivity_score, bullet.content)
        }
    }
}

fn format_xml(bullets: &[BulletMetadata]) -> String {
    if bullets.is_empty() {
        return "<memories />\n".to_string();
    }
    let mut out = String::from("<memories>\n");
    for bullet in bullets {
        out.push_str(&format_single(bullet, &ContextFormat::Xml));
    }
    out.push_str("</memories>\n");
    out
}

fn format_markdown(bullets: &[BulletMetadata]) -> String {
    if bullets.is_empty() {
        return "## Recalled Memories\n\n_No relevant memories found._\n".to_string();
    }
    let mut out = String::from("## Recalled Memories\n\n");
    for bullet in bullets {
        out.push_str(&format_single(bullet, &ContextFormat::Markdown));
    }
    out
}

fn format_plain(bullets: &[BulletMetadata]) -> String {
    if bullets.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for bullet in bullets {
        out.push_str(&format_single(bullet, &ContextFormat::Plain));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bullet(content: &str, score: u8, tags: Vec<&str>) -> BulletMetadata {
        BulletMetadata {
            content: content.to_string(),
            instructivity_score: score,
            tags: tags.into_iter().map(String::from).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn test_estimate_tokens_empty() {
        assert_eq!(estimate_tokens(""), 0);
    }

    #[test]
    fn test_estimate_tokens_simple() {
        // 3 words * 1.3 = 3.9 => 4
        assert_eq!(estimate_tokens("hello world test"), 4);
    }

    #[test]
    fn test_estimate_tokens_single_word() {
        // 1 word * 1.3 = 1.3 => 2
        assert_eq!(estimate_tokens("hello"), 2);
    }

    #[test]
    fn test_format_xml_empty() {
        let result = format_context(&[], &ContextFormat::Xml, None);
        assert_eq!(result, "<memories />\n");
    }

    #[test]
    fn test_format_xml_with_bullets() {
        let bullets = vec![make_bullet("Use cargo test", 85, vec!["cargo", "testing"])];
        let result = format_context(&bullets, &ContextFormat::Xml, None);
        assert!(result.contains("<memories>"));
        assert!(result.contains("</memories>"));
        assert!(result.contains("score=\"85\""));
        assert!(result.contains("tags=\"cargo,testing\""));
        assert!(result.contains("Use cargo test"));
    }

    #[test]
    fn test_format_xml_no_tags() {
        let bullets = vec![make_bullet("No tags bullet", 50, vec![])];
        let result = format_context(&bullets, &ContextFormat::Xml, None);
        assert!(result.contains("score=\"50\""));
        assert!(!result.contains("tags="));
        assert!(result.contains("No tags bullet"));
    }

    #[test]
    fn test_format_markdown_empty() {
        let result = format_context(&[], &ContextFormat::Markdown, None);
        assert!(result.contains("No relevant memories found"));
    }

    #[test]
    fn test_format_markdown_with_bullets() {
        let bullets = vec![make_bullet("Run tests quietly", 90, vec!["testing"])];
        let result = format_context(&bullets, &ContextFormat::Markdown, None);
        assert!(result.contains("## Recalled Memories"));
        assert!(result.contains("**[90]**"));
        assert!(result.contains("Run tests quietly"));
        assert!(result.contains("`testing`"));
    }

    #[test]
    fn test_format_plain_empty() {
        let result = format_context(&[], &ContextFormat::Plain, None);
        assert!(result.is_empty());
    }

    #[test]
    fn test_format_plain_with_bullets() {
        let bullets = vec![
            make_bullet("First memory", 80, vec![]),
            make_bullet("Second memory", 60, vec![]),
        ];
        let result = format_context(&bullets, &ContextFormat::Plain, None);
        assert!(result.contains("[80] First memory"));
        assert!(result.contains("[60] Second memory"));
    }

    #[test]
    fn test_format_context_with_max_tokens() {
        // Create bullets that would exceed a small token budget
        let bullets = vec![
            make_bullet("Short", 90, vec![]),
            make_bullet(
                "This is a much longer bullet point with many words that should exceed the token budget",
                70,
                vec![],
            ),
        ];
        let result = format_context(&bullets, &ContextFormat::Plain, Some(5));
        // Should include fewer bullets than total
        assert!(result.contains("Short"));
    }

    #[test]
    fn test_context_format_default() {
        let fmt = ContextFormat::default();
        assert_eq!(fmt, ContextFormat::Markdown);
    }

    #[test]
    fn test_context_format_serde() {
        let json = serde_json::to_string(&ContextFormat::Xml).unwrap();
        assert_eq!(json, "\"xml\"");

        let fmt: ContextFormat = serde_json::from_str("\"markdown\"").unwrap();
        assert_eq!(fmt, ContextFormat::Markdown);

        let fmt: ContextFormat = serde_json::from_str("\"plain\"").unwrap();
        assert_eq!(fmt, ContextFormat::Plain);
    }
}
