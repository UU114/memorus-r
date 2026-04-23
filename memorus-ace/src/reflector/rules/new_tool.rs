//! NewToolRule — detects when a previously unseen tool is used.

use std::collections::HashSet;

use memorus_core::models::KnowledgeType;

use super::{DetectedPattern, InteractionEvent, PatternRule};
use crate::reflector::stage1_detect::{
    compute_code_ratio, extract_entities, extract_hint, extract_tools,
};

/// Matches when `event.tool_calls` contains at least one tool that does not
/// appear in any prior history event's tool_calls.
pub struct NewToolRule;

impl PatternRule for NewToolRule {
    fn name(&self) -> &str {
        "new_tool"
    }

    fn check(
        &self,
        event: &InteractionEvent,
        history: &[InteractionEvent],
    ) -> Option<DetectedPattern> {
        if event.tool_calls.is_empty() {
            return None;
        }

        // Collect all tools seen in history
        let historical_tools: HashSet<&str> = history
            .iter()
            .flat_map(|h| h.tool_calls.iter().map(|s| s.as_str()))
            .collect();

        // Find tools in the current event that have never appeared before
        let new_tools: Vec<&str> = event
            .tool_calls
            .iter()
            .filter(|t| !historical_tools.contains(t.as_str()))
            .map(|t| t.as_str())
            .collect();

        if new_tools.is_empty() {
            return None;
        }

        let combined = format!("{}\n{}", event.user_message, event.assistant_response);
        Some(DetectedPattern {
            rule_name: "new_tool".to_string(),
            knowledge_type: KnowledgeType::Knowledge,
            base_score: 65,
            content_hint: extract_hint(&combined),
            code_ratio: compute_code_ratio(&combined),
            related_tools: extract_tools(&event.tool_calls),
            key_entities: extract_entities(&combined),
        })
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
    fn test_new_tool_positive_no_history() {
        let rule = NewToolRule;
        let event = make_event("run docker", "done", vec!["docker"]);
        let result = rule.check(&event, &[]);
        assert!(result.is_some());
        let p = result.unwrap();
        assert_eq!(p.rule_name, "new_tool");
        assert_eq!(p.knowledge_type, KnowledgeType::Knowledge);
        assert_eq!(p.base_score, 65);
    }

    #[test]
    fn test_new_tool_positive_with_history() {
        let rule = NewToolRule;
        let history = vec![make_event("build", "ok", vec!["cargo"])];
        let event = make_event("deploy", "done", vec!["kubectl"]);
        assert!(rule.check(&event, &history).is_some());
    }

    #[test]
    fn test_new_tool_negative_already_seen() {
        let rule = NewToolRule;
        let history = vec![make_event("build", "ok", vec!["cargo"])];
        let event = make_event("build again", "ok", vec!["cargo"]);
        assert!(rule.check(&event, &history).is_none());
    }

    #[test]
    fn test_new_tool_negative_no_tools() {
        let rule = NewToolRule;
        let event = make_event("hello", "world", vec![]);
        assert!(rule.check(&event, &[]).is_none());
    }
}
