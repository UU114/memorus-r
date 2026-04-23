//! RepetitiveOpRule — detects repetitive operations that may be worth automating.

use std::collections::HashMap;

use memorus_core::models::KnowledgeType;

use super::{DetectedPattern, InteractionEvent, PatternRule};
use crate::reflector::stage1_detect::{
    compute_code_ratio, extract_entities, extract_hint, extract_tools,
};

/// Matches when the same tool_call appears 3 or more times across history
/// plus the current event. This signals a repetitive operation that could
/// benefit from automation or documentation.
pub struct RepetitiveOpRule;

impl PatternRule for RepetitiveOpRule {
    fn name(&self) -> &str {
        "repetitive_op"
    }

    fn check(
        &self,
        event: &InteractionEvent,
        history: &[InteractionEvent],
    ) -> Option<DetectedPattern> {
        if event.tool_calls.is_empty() {
            return None;
        }

        // Count tool occurrences across history + current event
        let mut tool_counts: HashMap<&str, usize> = HashMap::new();
        for h in history {
            for t in &h.tool_calls {
                *tool_counts.entry(t.as_str()).or_insert(0) += 1;
            }
        }
        for t in &event.tool_calls {
            *tool_counts.entry(t.as_str()).or_insert(0) += 1;
        }

        // Check if any tool used in the current event has count >= 3
        let has_repetitive = event
            .tool_calls
            .iter()
            .any(|t| tool_counts.get(t.as_str()).copied().unwrap_or(0) >= 3);

        if has_repetitive {
            let combined = format!("{}\n{}", event.user_message, event.assistant_response);
            Some(DetectedPattern {
                rule_name: "repetitive_op".to_string(),
                knowledge_type: KnowledgeType::Pitfall,
                base_score: 55,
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

    #[test]
    fn test_repetitive_op_positive() {
        let rule = RepetitiveOpRule;
        let history = vec![
            make_event("deploy v1", "done", vec!["kubectl"]),
            make_event("deploy v2", "done", vec!["kubectl"]),
        ];
        let event = make_event("deploy v3", "done", vec!["kubectl"]);
        let result = rule.check(&event, &history);
        assert!(result.is_some());
        let p = result.unwrap();
        assert_eq!(p.rule_name, "repetitive_op");
        assert_eq!(p.knowledge_type, KnowledgeType::Pitfall);
        assert_eq!(p.base_score, 55);
    }

    #[test]
    fn test_repetitive_op_negative_below_threshold() {
        let rule = RepetitiveOpRule;
        let history = vec![make_event("deploy v1", "done", vec!["kubectl"])];
        let event = make_event("deploy v2", "done", vec!["kubectl"]);
        // Only 2 occurrences, need >= 3
        assert!(rule.check(&event, &history).is_none());
    }

    #[test]
    fn test_repetitive_op_negative_no_tools() {
        let rule = RepetitiveOpRule;
        let event = make_event("hello", "world", vec![]);
        assert!(rule.check(&event, &[]).is_none());
    }

    #[test]
    fn test_repetitive_op_mixed_tools() {
        let rule = RepetitiveOpRule;
        let history = vec![
            make_event("a", "b", vec!["git", "cargo"]),
            make_event("c", "d", vec!["git"]),
        ];
        // "git" appears 3 times total, "docker" is new
        let event = make_event("e", "f", vec!["git", "docker"]);
        let result = rule.check(&event, &history);
        assert!(result.is_some());
    }
}
