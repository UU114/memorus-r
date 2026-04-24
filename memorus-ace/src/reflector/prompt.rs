//! LLM prompt templates for the reflector's LLM-enhanced distillation mode.

use memorus_core::traits::Message;

use crate::reflector::stage4_distill::CandidateBullet;

/// System prompt instructing the LLM to extract actionable knowledge bullets.
pub const LLM_DISTILL_SYSTEM: &str = r#"You are a knowledge distillation engine. Given a conversation turn between a user and an AI assistant, extract actionable knowledge bullets that would be useful for future reference.

Output a JSON array of objects with the following schema:
[
  {
    "content": "When X, do Y because Z",
    "category": "method|trick|pitfall|preference|pattern",
    "tags": ["tag1", "tag2"],
    "confidence": 0.0-1.0
  }
]

Rules:
- Each bullet must be self-contained and actionable.
- Use concise "When X, do Y because Z" format when possible.
- Category must be one of: method, trick, pitfall, preference, pattern.
- Confidence should reflect how universally applicable the knowledge is.
- Output ONLY the JSON array, no markdown fences or extra text.
- If no useful knowledge can be extracted, output an empty array: []"#;

/// Build the message list for an LLM distillation call.
///
/// When `rules_bullets` is provided (hybrid mode), the rules-extracted bullets
/// are included as context for the LLM to refine and augment.
pub fn build_llm_prompt(
    raw_input: &str,
    rules_bullets: Option<&[CandidateBullet]>,
) -> Vec<Message> {
    let mut messages = vec![Message::system(LLM_DISTILL_SYSTEM)];

    let user_content = if let Some(bullets) = rules_bullets {
        if bullets.is_empty() {
            format!(
                "Extract knowledge from this conversation:\n\n{raw_input}"
            )
        } else {
            let existing: Vec<String> = bullets
                .iter()
                .enumerate()
                .map(|(i, b)| format!("{}. [{}] {}", i + 1, format!("{:?}", b.knowledge_type).to_lowercase(), b.content))
                .collect();
            format!(
                "Extract knowledge from this conversation. Rules-based extraction already found these bullets — refine, augment, or add new ones:\n\nExisting bullets:\n{}\n\nConversation:\n{raw_input}",
                existing.join("\n")
            )
        }
    } else {
        format!("Extract knowledge from this conversation:\n\n{raw_input}")
    };

    messages.push(Message::user(user_content));
    messages
}

#[cfg(test)]
mod tests {
    use super::*;
    use memorus_core::models::{KnowledgeType, MemoryCategory, Section, SourceType};
    use std::collections::HashMap;

    fn make_bullet(content: &str, kt: KnowledgeType) -> CandidateBullet {
        CandidateBullet {
            content: content.to_string(),
            code_content: None,
            knowledge_type: kt,
            section: Section::General,
            instructivity_score: 80,
            related_tools: vec![],
            related_files: vec![],
            key_entities: vec![],
            tags: vec![],
            distilled_rule: None,
            source_type: SourceType::Interaction,
            memory_category: MemoryCategory::General,
            metadata: HashMap::new(),
            embedding: None,
            sources: Vec::new(),
            anchors: Vec::new(),
        }
    }

    #[test]
    fn test_build_prompt_no_rules() {
        let msgs = build_llm_prompt("Hello world", None);
        assert_eq!(msgs.len(), 2);
    }

    #[test]
    fn test_build_prompt_with_empty_rules() {
        let msgs = build_llm_prompt("Hello world", Some(&[]));
        assert_eq!(msgs.len(), 2);
    }

    #[test]
    fn test_build_prompt_with_rules() {
        let bullets = vec![
            make_bullet("Use cargo check", KnowledgeType::Method),
        ];
        let msgs = build_llm_prompt("conversation text", Some(&bullets));
        assert_eq!(msgs.len(), 2);
        // The user message should mention existing bullets
        if let memorus_core::traits::MessageContent::Text(text) = &msgs[1].content {
            assert!(text.contains("Existing bullets"));
            assert!(text.contains("cargo check"));
        } else {
            panic!("expected text content");
        }
    }
}
