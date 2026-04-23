//! Stage 3 — Privacy sanitization of scored candidates.
//!
//! Takes [`ScoredCandidate`]s from Stage 2 and strips PII from
//! `content_hint` via the [`PrivacyEngine`], producing
//! [`SanitizedCandidate`]s.

use memorus_core::models::{KnowledgeType, Section, SourceRef};

use crate::privacy::types::FilteredItem;
use crate::privacy::PrivacyEngine;
use crate::reflector::stage2_score::ScoredCandidate;

/// A candidate that has passed through the privacy sanitization stage.
#[derive(Debug, Clone)]
pub struct SanitizedCandidate {
    pub knowledge_type: KnowledgeType,
    pub section: Section,
    pub instructivity_score: u8,
    /// The content hint after PII sanitization.
    pub content_hint: String,
    pub code_ratio: f64,
    pub related_tools: Vec<String>,
    pub key_entities: Vec<String>,
    pub rule_name: String,
    /// PII items that were redacted from the original content hint.
    pub filtered_items: Vec<FilteredItem>,
    /// Conversation-turn references carried forward from Stage 2.
    pub sources: Vec<SourceRef>,
}

/// Run Stage 3 on a batch of scored candidates, sanitizing PII in each
/// candidate's `content_hint`.
pub fn sanitize_candidates(
    candidates: Vec<ScoredCandidate>,
    engine: &PrivacyEngine,
) -> Vec<SanitizedCandidate> {
    candidates
        .into_iter()
        .map(|c| {
            let result = engine.sanitize(&c.content_hint);
            SanitizedCandidate {
                knowledge_type: c.knowledge_type,
                section: c.section,
                instructivity_score: c.instructivity_score,
                content_hint: result.clean,
                code_ratio: c.code_ratio,
                related_tools: c.related_tools,
                key_entities: c.key_entities,
                rule_name: c.rule_name,
                filtered_items: result.filtered,
                sources: c.sources,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_scored(content_hint: &str) -> ScoredCandidate {
        ScoredCandidate {
            knowledge_type: KnowledgeType::Knowledge,
            section: Section::General,
            instructivity_score: 70,
            content_hint: content_hint.to_string(),
            code_ratio: 0.1,
            related_tools: vec!["cargo".to_string()],
            key_entities: vec!["MyStruct".to_string()],
            rule_name: "test_rule".to_string(),
            sources: Vec::new(),
        }
    }

    #[test]
    fn test_sanitize_candidates_basic() {
        let engine = PrivacyEngine::new();
        let candidates = vec![make_scored("Contact user@example.com for help")];
        let results = sanitize_candidates(candidates, &engine);
        assert_eq!(results.len(), 1);
        assert!(results[0].content_hint.contains("[REDACTED:EMAIL]"));
        assert!(!results[0].content_hint.contains("user@example.com"));
        assert_eq!(results[0].filtered_items.len(), 1);
    }

    #[test]
    fn test_sanitize_candidates_preserves_fields() {
        let engine = PrivacyEngine::new();
        let candidates = vec![make_scored("clean text no pii")];
        let results = sanitize_candidates(candidates, &engine);
        assert_eq!(results.len(), 1);
        let r = &results[0];
        assert_eq!(r.content_hint, "clean text no pii");
        assert_eq!(r.knowledge_type, KnowledgeType::Knowledge);
        assert_eq!(r.section, Section::General);
        assert_eq!(r.instructivity_score, 70);
        assert!((r.code_ratio - 0.1).abs() < f64::EPSILON);
        assert_eq!(r.related_tools, vec!["cargo"]);
        assert_eq!(r.key_entities, vec!["MyStruct"]);
        assert_eq!(r.rule_name, "test_rule");
        assert!(r.filtered_items.is_empty());
    }

    #[test]
    fn test_sanitize_candidates_empty() {
        let engine = PrivacyEngine::new();
        let results = sanitize_candidates(vec![], &engine);
        assert!(results.is_empty());
    }

    #[test]
    fn test_sanitize_candidates_multiple() {
        let engine = PrivacyEngine::new();
        let candidates = vec![
            make_scored("key: sk-abc123def456ghi789jkl012mno345pqr678"),
            make_scored("just normal text"),
            make_scored("email: test@example.com, phone: +1-555-1234567"),
        ];
        let results = sanitize_candidates(candidates, &engine);
        assert_eq!(results.len(), 3);
        assert!(results[0].content_hint.contains("[REDACTED:API_KEY]"));
        assert_eq!(results[1].content_hint, "just normal text");
        assert!(results[2].content_hint.contains("[REDACTED:EMAIL]"));
        assert!(results[2].content_hint.contains("[REDACTED:PHONE]"));
    }

    #[test]
    fn test_sanitize_candidates_with_custom_engine() {
        use crate::privacy::types::CustomPattern;
        let mut engine = PrivacyEngine::new();
        engine.add_pattern(CustomPattern {
            name: "ticket".to_string(),
            regex_str: r"TICKET-\d+".to_string(),
            replacement: "[REDACTED:TICKET]".to_string(),
        });
        let candidates = vec![make_scored("See TICKET-42 for details")];
        let results = sanitize_candidates(candidates, &engine);
        assert!(results[0].content_hint.contains("[REDACTED:TICKET]"));
    }

    #[test]
    fn test_sanitize_candidates_mixed_pii_in_hint() {
        let engine = PrivacyEngine::new();
        let hint = "Config: postgres://user:pass@db/prod password=secret123";
        let candidates = vec![make_scored(hint)];
        let results = sanitize_candidates(candidates, &engine);
        let r = &results[0];
        assert!(r.content_hint.contains("[REDACTED:DB_CONNECTION]"));
        assert!(r.content_hint.contains("[REDACTED:SECRET]"));
        assert!(!r.content_hint.contains("postgres://"));
        assert!(!r.content_hint.contains("secret123"));
    }
}
