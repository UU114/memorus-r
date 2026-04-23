//! RetrySuccessRule — detects patterns where a previously failing operation
//! was retried and succeeded.

use std::sync::LazyLock;

use memorus_core::models::KnowledgeType;
use regex::Regex;

use super::{DetectedPattern, InteractionEvent, PatternRule};
use crate::reflector::stage1_detect::{
    compute_code_ratio, extract_entities, extract_hint, extract_tools,
};

/// Matches when the current event's user message contains error keywords
/// AND the history contains at least one prior event with overlapping
/// error keywords (indicating repeated failure → eventual resolution).
pub struct RetrySuccessRule;

static FAIL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(error|fail|exception|panic|crash|bug|issue)\b")
        .expect("fail regex must compile")
});

impl PatternRule for RetrySuccessRule {
    fn name(&self) -> &str {
        "retry_success"
    }

    fn check(
        &self,
        event: &InteractionEvent,
        history: &[InteractionEvent],
    ) -> Option<DetectedPattern> {
        if !FAIL_RE.is_match(&event.user_message) {
            return None;
        }

        // Extract the specific failure keywords from the current event
        let current_keywords: Vec<String> = FAIL_RE
            .find_iter(&event.user_message.to_lowercase())
            .map(|m| m.as_str().to_string())
            .collect();

        // Count how many prior events share at least one failure keyword
        let prior_hits = history
            .iter()
            .filter(|h| {
                let h_lower = h.user_message.to_lowercase();
                current_keywords
                    .iter()
                    .any(|kw| h_lower.contains(kw.as_str()))
            })
            .count();

        // Need at least 2 prior occurrences of the same failure keyword
        if prior_hits >= 2 {
            let combined = format!("{}\n{}", event.user_message, event.assistant_response);
            Some(DetectedPattern {
                rule_name: "retry_success".to_string(),
                knowledge_type: KnowledgeType::Trick,
                base_score: 75,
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
    fn test_retry_success_positive() {
        let rule = RetrySuccessRule;
        let history = vec![
            make_event("got error on build", "try updating deps"),
            make_event("still error after update", "try clearing cache"),
        ];
        let event = make_event("error persists", "finally resolved by reinstalling");
        let result = rule.check(&event, &history);
        assert!(result.is_some());
        let p = result.unwrap();
        assert_eq!(p.rule_name, "retry_success");
        assert_eq!(p.knowledge_type, KnowledgeType::Trick);
        assert_eq!(p.base_score, 75);
    }

    #[test]
    fn test_retry_success_negative_no_history() {
        let rule = RetrySuccessRule;
        let event = make_event("I got an error", "here is the fix");
        assert!(rule.check(&event, &[]).is_none());
    }

    #[test]
    fn test_retry_success_negative_insufficient_history() {
        let rule = RetrySuccessRule;
        let history = vec![make_event("an error occurred", "try this")];
        let event = make_event("error again", "another attempt");
        // Only 1 prior hit, need >= 2
        assert!(rule.check(&event, &history).is_none());
    }

    #[test]
    fn test_retry_success_negative_no_failure_keyword() {
        let rule = RetrySuccessRule;
        let history = vec![
            make_event("error on build", "try X"),
            make_event("error again", "try Y"),
        ];
        let event = make_event("how to set up project?", "run cargo init");
        assert!(rule.check(&event, &history).is_none());
    }
}
