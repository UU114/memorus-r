//! ConfigChangeRule — detects interactions involving configuration changes.

use std::sync::LazyLock;

use memorus_core::models::KnowledgeType;
use regex::Regex;

use super::{DetectedPattern, InteractionEvent, PatternRule};
use crate::reflector::stage1_detect::{
    compute_code_ratio, extract_entities, extract_hint, extract_tools,
};

/// Matches when the combined text mentions configuration files or settings.
pub struct ConfigChangeRule;

static CONFIG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(config|settings|env|\.toml|\.yaml|\.yml|\.json|\.ini|\.conf|configuration|environment)\b")
        .expect("config regex must compile")
});

impl PatternRule for ConfigChangeRule {
    fn name(&self) -> &str {
        "config_change"
    }

    fn check(
        &self,
        event: &InteractionEvent,
        _history: &[InteractionEvent],
    ) -> Option<DetectedPattern> {
        let combined = format!("{}\n{}", event.user_message, event.assistant_response);
        let lower = combined.to_lowercase();

        if CONFIG_RE.is_match(&lower) {
            Some(DetectedPattern {
                rule_name: "config_change".to_string(),
                knowledge_type: KnowledgeType::Preference,
                base_score: 60,
                content_hint: extract_hint(&combined),
                code_ratio: compute_code_ratio(&combined),
                related_tools: extract_tools(&event.tool_calls),
                key_entities: extract_entities(&combined),
            })
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use chrono::Utc;

    use super::*;

    fn make_event(user: &str, assistant: &str) -> InteractionEvent {
        InteractionEvent {
            user_message: user.to_string(),
            assistant_response: assistant.to_string(),
            tool_calls: vec![],
            timestamp: Utc::now(),
            conversation_id: None,
            turn_offset: None,
        }
    }

    #[test]
    fn test_config_change_positive_toml() {
        let rule = ConfigChangeRule;
        let event = make_event(
            "I need to update Cargo.toml",
            "Add the dependency to your .toml file",
        );
        let result = rule.check(&event, &[]);
        assert!(result.is_some());
        let p = result.unwrap();
        assert_eq!(p.rule_name, "config_change");
        assert_eq!(p.knowledge_type, KnowledgeType::Preference);
        assert_eq!(p.base_score, 60);
    }

    #[test]
    fn test_config_change_positive_settings() {
        let rule = ConfigChangeRule;
        let event = make_event(
            "How do I change the settings?",
            "Go to the settings panel",
        );
        assert!(rule.check(&event, &[]).is_some());
    }

    #[test]
    fn test_config_change_positive_env() {
        let rule = ConfigChangeRule;
        let event = make_event("Set the env variable", "export MY_VAR=1");
        assert!(rule.check(&event, &[]).is_some());
    }

    #[test]
    fn test_config_change_negative() {
        let rule = ConfigChangeRule;
        let event = make_event(
            "How do I write a for loop?",
            "Use for i in 0..10 syntax",
        );
        assert!(rule.check(&event, &[]).is_none());
    }
}
