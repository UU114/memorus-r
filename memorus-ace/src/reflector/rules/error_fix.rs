//! ErrorFixRule — detects error-diagnosis-and-fix interaction patterns.

use std::sync::LazyLock;

use memorus_core::models::KnowledgeType;
use regex::Regex;

use super::{DetectedPattern, InteractionEvent, PatternRule};
use crate::reflector::stage1_detect::{
    compute_code_ratio, extract_entities, extract_hint, extract_tools,
};

/// Matches when the user message contains error-related keywords and the
/// assistant response contains fix-related keywords.
pub struct ErrorFixRule;

static ERROR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(error|fail|exception|panic|crash|bug|issue)\b")
        .expect("error regex must compile")
});

static FIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(fix|solve|resolv|workaround|solution|patch)\b")
        .expect("fix regex must compile")
});

impl PatternRule for ErrorFixRule {
    fn name(&self) -> &str {
        "error_fix"
    }

    fn check(
        &self,
        event: &InteractionEvent,
        _history: &[InteractionEvent],
    ) -> Option<DetectedPattern> {
        let user_lower = event.user_message.to_lowercase();
        let asst_lower = event.assistant_response.to_lowercase();

        if ERROR_RE.is_match(&user_lower) && FIX_RE.is_match(&asst_lower) {
            let combined = format!("{}\n{}", event.user_message, event.assistant_response);
            Some(DetectedPattern {
                rule_name: "error_fix".to_string(),
                knowledge_type: KnowledgeType::Method,
                base_score: 70,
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
    fn test_error_fix_positive() {
        let rule = ErrorFixRule;
        let event = make_event(
            "I got an error when compiling",
            "You can fix it by adding the missing import",
        );
        let result = rule.check(&event, &[]);
        assert!(result.is_some());
        let p = result.unwrap();
        assert_eq!(p.rule_name, "error_fix");
        assert_eq!(p.knowledge_type, KnowledgeType::Method);
        assert_eq!(p.base_score, 70);
    }

    #[test]
    fn test_error_fix_negative_no_error() {
        let rule = ErrorFixRule;
        let event = make_event(
            "How do I create a new project?",
            "You can fix it by running cargo init",
        );
        assert!(rule.check(&event, &[]).is_none());
    }

    #[test]
    fn test_error_fix_negative_no_fix() {
        let rule = ErrorFixRule;
        let event = make_event("I got an error in the code", "I see the problem in your code");
        assert!(rule.check(&event, &[]).is_none());
    }

    #[test]
    fn test_error_fix_case_insensitive() {
        let rule = ErrorFixRule;
        let event = make_event("I have a BUG", "Here is the SOLUTION");
        assert!(rule.check(&event, &[]).is_some());
    }
}
