//! Stage 1 — Rule-based pattern detection.
//!
//! Contains [`RuleRegistry`] which aggregates [`PatternRule`] implementations
//! and the shared helper functions used by individual rules.

use std::sync::LazyLock;

use regex::Regex;

use crate::reflector::rules::{
    ConfigChangeRule, DetectedPattern, ErrorFixRule, InteractionEvent, NewToolRule, PatternRule,
    RepetitiveOpRule, RetrySuccessRule,
};

// ---------------------------------------------------------------------------
// RuleRegistry
// ---------------------------------------------------------------------------

/// Registry that holds a set of [`PatternRule`]s and runs them against events.
pub struct RuleRegistry {
    rules: Vec<Box<dyn PatternRule>>,
}

impl Default for RuleRegistry {
    /// Creates a registry pre-loaded with the five built-in rules.
    fn default() -> Self {
        Self {
            rules: vec![
                Box::new(ErrorFixRule),
                Box::new(RetrySuccessRule),
                Box::new(ConfigChangeRule),
                Box::new(NewToolRule),
                Box::new(RepetitiveOpRule),
            ],
        }
    }
}

impl RuleRegistry {
    /// Append a custom rule to the registry.
    pub fn register(&mut self, rule: Box<dyn PatternRule>) {
        self.rules.push(rule);
    }

    /// Run all registered rules against `event`.
    ///
    /// If the combined text has a code ratio > 0.6 the event is skipped
    /// (returns an empty vec) to avoid storing raw code dumps.
    pub fn detect(
        &self,
        event: &InteractionEvent,
        history: &[InteractionEvent],
    ) -> Vec<DetectedPattern> {
        let combined = format!("{}\n{}", event.user_message, event.assistant_response);
        if compute_code_ratio(&combined) > 0.6 {
            return Vec::new();
        }

        self.rules
            .iter()
            .filter_map(|r| r.check(event, history))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// Estimate the fraction of lines that look like source code.
pub fn compute_code_ratio(text: &str) -> f64 {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return 0.0;
    }
    let code_count = lines.iter().filter(|l| is_code_line(l)).count();
    code_count as f64 / lines.len() as f64
}

/// Heuristic: a line looks like code if it contains common programming tokens.
pub fn is_code_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }

    // Fenced code-block markers
    if trimmed.starts_with("```") {
        return true;
    }

    // Common syntactic markers
    let markers = [
        "fn ", "let ", "pub ", "use ", "mod ", "impl ", "struct ", "enum ", "trait ", "match ",
        "if ", "else ", "for ", "while ", "return ", "const ", "static ", "async ", "await ",
        "import ", "from ", "def ", "class ", "self.", "print(", "println!", "eprintln!",
        "#[", "//", "/*", "*/", "->", "=>", "::", "&&", "||",
    ];
    for m in &markers {
        if trimmed.contains(m) {
            return true;
        }
    }

    // Lines ending with common code punctuation
    if trimmed.ends_with(';')
        || trimmed.ends_with('{')
        || trimmed.ends_with('}')
        || trimmed.ends_with(')')
    {
        return true;
    }

    // 4-space or tab indentation is a strong code signal
    if line.starts_with("    ") || line.starts_with('\t') {
        return true;
    }

    false
}

/// Return the first 200 characters of `text` as a content hint.
pub fn extract_hint(text: &str) -> String {
    let chars: String = text.chars().take(200).collect();
    chars
}

/// Clone the tool_calls vec as-is.
pub fn extract_tools(tool_calls: &[String]) -> Vec<String> {
    tool_calls.to_vec()
}

/// Extract technical entities (CamelCase or snake_case identifiers) from text.
pub fn extract_entities(text: &str) -> Vec<String> {
    static RE: LazyLock<Regex> = LazyLock::new(|| {
        // Match CamelCase identifiers (at least two uppercase transitions)
        // or snake_case identifiers (word_word pattern, at least one underscore)
        Regex::new(r"\b(?:[A-Z][a-z]+(?:[A-Z][a-z0-9]*)+|[a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b")
            .expect("entity regex must compile")
    });

    let mut seen = std::collections::HashSet::new();
    let mut entities = Vec::new();
    for m in RE.find_iter(text) {
        let s = m.as_str().to_string();
        if seen.insert(s.clone()) {
            entities.push(s);
        }
    }
    entities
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

    // -- compute_code_ratio --------------------------------------------------

    #[test]
    fn test_code_ratio_empty() {
        assert!((compute_code_ratio("") - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_code_ratio_all_code() {
        let code = "fn main() {\n    let x = 1;\n    println!(\"hi\");\n}";
        let ratio = compute_code_ratio(code);
        assert!(ratio > 0.8, "expected high ratio, got {ratio}");
    }

    #[test]
    fn test_code_ratio_prose() {
        let prose = "This is a normal sentence.\nAnother sentence here.\nNothing special.";
        let ratio = compute_code_ratio(prose);
        assert!(ratio < 0.3, "expected low ratio, got {ratio}");
    }

    // -- is_code_line --------------------------------------------------------

    #[test]
    fn test_is_code_line_various() {
        assert!(is_code_line("fn main() {"));
        assert!(is_code_line("    indented line"));
        assert!(is_code_line("let x = 5;"));
        assert!(is_code_line("use std::io;"));
        assert!(is_code_line("```rust"));
        assert!(!is_code_line("This is just text"));
        assert!(!is_code_line(""));
    }

    // -- extract_hint --------------------------------------------------------

    #[test]
    fn test_extract_hint_short() {
        assert_eq!(extract_hint("hello"), "hello");
    }

    #[test]
    fn test_extract_hint_long() {
        let long = "a".repeat(300);
        assert_eq!(extract_hint(&long).len(), 200);
    }

    // -- extract_entities ----------------------------------------------------

    #[test]
    fn test_extract_entities_camel_case() {
        let entities = extract_entities("Check out MyService and FooBarBaz in the code");
        assert!(entities.contains(&"MyService".to_string()));
        assert!(entities.contains(&"FooBarBaz".to_string()));
    }

    #[test]
    fn test_extract_entities_snake_case() {
        let entities = extract_entities("use compute_code_ratio and my_var");
        assert!(entities.contains(&"compute_code_ratio".to_string()));
        assert!(entities.contains(&"my_var".to_string()));
    }

    #[test]
    fn test_extract_entities_dedup() {
        let entities = extract_entities("MyType and MyType again");
        assert_eq!(
            entities.iter().filter(|e| *e == "MyType").count(),
            1,
            "should deduplicate"
        );
    }

    // -- extract_tools -------------------------------------------------------

    #[test]
    fn test_extract_tools() {
        let tools = extract_tools(&["git".to_string(), "cargo".to_string()]);
        assert_eq!(tools, vec!["git", "cargo"]);
    }

    // -- RuleRegistry --------------------------------------------------------

    #[test]
    fn test_registry_default_has_five_rules() {
        let reg = RuleRegistry::default();
        assert_eq!(reg.rules.len(), 5);
    }

    #[test]
    fn test_registry_rejects_high_code_ratio() {
        let reg = RuleRegistry::default();
        let code_event = make_event(
            "fn main() {\n    let x = 1;\n    let y = 2;\n    println!(\"{}\", x+y);\n}",
            "fn helper() {\n    let a = 10;\n    return a;\n}",
            vec![],
        );
        let results = reg.detect(&code_event, &[]);
        assert!(results.is_empty(), "high code ratio should yield no patterns");
    }

    #[test]
    fn test_registry_detects_error_fix() {
        let reg = RuleRegistry::default();
        let event = make_event(
            "I got an error when running the build",
            "You can fix this by updating the config",
            vec![],
        );
        let results = reg.detect(&event, &[]);
        assert!(
            results.iter().any(|p| p.rule_name == "error_fix"),
            "should detect error_fix pattern"
        );
    }

    #[test]
    fn test_registry_empty_input() {
        let reg = RuleRegistry::default();
        let event = make_event("", "", vec![]);
        let results = reg.detect(&event, &[]);
        assert!(results.is_empty(), "empty input should yield no patterns");
    }

    #[test]
    fn test_registry_custom_rule() {
        struct AlwaysMatchRule;
        impl PatternRule for AlwaysMatchRule {
            fn name(&self) -> &str {
                "always_match"
            }
            fn check(
                &self,
                _event: &InteractionEvent,
                _history: &[InteractionEvent],
            ) -> Option<DetectedPattern> {
                Some(DetectedPattern {
                    rule_name: "always_match".to_string(),
                    knowledge_type: memorus_core::models::KnowledgeType::Knowledge,
                    base_score: 50,
                    content_hint: "test".to_string(),
                    code_ratio: 0.0,
                    related_tools: vec![],
                    key_entities: vec![],
                })
            }
        }

        let mut reg = RuleRegistry::default();
        reg.register(Box::new(AlwaysMatchRule));
        assert_eq!(reg.rules.len(), 6);

        let event = make_event("hello", "world", vec![]);
        let results = reg.detect(&event, &[]);
        assert!(results.iter().any(|p| p.rule_name == "always_match"));
    }

    #[test]
    fn test_registry_multiple_rules_match() {
        let reg = RuleRegistry::default();
        // Event that could match both error_fix and config_change
        let event = make_event(
            "I got an error in the config.toml settings",
            "Fix this by changing the config value",
            vec![],
        );
        let results = reg.detect(&event, &[]);
        let names: Vec<&str> = results.iter().map(|p| p.rule_name.as_str()).collect();
        assert!(names.contains(&"error_fix"), "should match error_fix");
        assert!(names.contains(&"config_change"), "should match config_change");
    }
}
