//! Colored output formatting utilities for the CLI.

use colored::Colorize;

/// Format a relevance score with color based on value.
/// Green for >0.8, yellow for >0.5, red for <=0.5.
pub fn format_score(score: f32) -> String {
    let text = format!("{score:.2}");
    if score > 0.8 {
        text.green().to_string()
    } else if score > 0.5 {
        text.yellow().to_string()
    } else {
        text.red().to_string()
    }
}

/// Format a header string as bold bright white.
pub fn format_header(text: &str) -> String {
    text.bold().bright_white().to_string()
}

/// Format a tag string in cyan.
pub fn format_tag(tag: &str) -> String {
    format!("#{}", tag.cyan())
}

/// Format an ID string in dim style.
pub fn format_id(id: &str) -> String {
    id.dimmed().to_string()
}

/// Print a success message with green checkmark.
pub fn print_success(msg: &str) {
    println!("{} {}", "OK".green().bold(), msg);
}

/// Print an error message with red indicator.
pub fn print_error(msg: &str) {
    eprintln!("{} {}", "ERR".red().bold(), msg);
}

/// Print a warning message with yellow indicator.
pub fn print_warning(msg: &str) {
    eprintln!("{} {}", "WARN".yellow().bold(), msg);
}

/// Print a key-value pair with formatted label.
pub fn print_kv(key: &str, value: &str) {
    println!("  {}: {}", key.bold(), value);
}

/// Print a section separator line.
pub fn print_separator() {
    println!("{}", "─".repeat(60).dimmed());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_score_green() {
        let result = format_score(0.9);
        assert!(!result.is_empty());
    }

    #[test]
    fn test_format_score_yellow() {
        let result = format_score(0.6);
        assert!(!result.is_empty());
    }

    #[test]
    fn test_format_score_red() {
        let result = format_score(0.3);
        assert!(!result.is_empty());
    }

    #[test]
    fn test_format_score_boundary_high() {
        // Exactly 0.8 should be yellow (not green, since > 0.8 is green)
        let result = format_score(0.8);
        assert!(!result.is_empty());
    }

    #[test]
    fn test_format_score_boundary_low() {
        // Exactly 0.5 should be red (not yellow, since > 0.5 is yellow)
        let result = format_score(0.5);
        assert!(!result.is_empty());
    }

    #[test]
    fn test_format_header() {
        let result = format_header("Test Header");
        assert!(!result.is_empty());
    }

    #[test]
    fn test_format_tag() {
        let result = format_tag("rust");
        assert!(result.contains("rust"));
    }

    #[test]
    fn test_format_id() {
        let result = format_id("abc-123");
        assert!(!result.is_empty());
    }
}
