//! LLM-based distillation for the reflector pipeline.
//!
//! Builds a prompt from raw interaction text, calls the [`LlmProvider`], and
//! parses the JSON response into [`CandidateBullet`]s.

use std::collections::HashMap;

use memorus_core::error::Result;
use memorus_core::models::{KnowledgeType, Section, SourceType};
use memorus_core::traits::{LlmProvider, LlmResponse};

use crate::reflector::prompt::build_llm_prompt;
use crate::reflector::stage4_distill::CandidateBullet;
use crate::reflector::ReflectorConfig;

/// Perform LLM-only knowledge distillation on the given input text.
///
/// Returns parsed [`CandidateBullet`]s from the LLM response, or an error
/// if the LLM call or JSON parsing fails. The caller decides on fallback.
pub async fn llm_reflect(
    input: &str,
    llm: &dyn LlmProvider,
    config: &ReflectorConfig,
) -> Result<Vec<CandidateBullet>> {
    let messages = build_llm_prompt(input, None);

    let response = llm.generate_response(&messages, None, None).await?;

    let text = match response {
        LlmResponse::Text(t) => t,
        LlmResponse::ToolCalls(_) => {
            return Err(memorus_core::error::MemoryError::LlmError {
                source: None,
                message: "LLM returned tool calls instead of text".to_string(),
            });
        }
    };

    parse_llm_bullets(&text, config.max_bullets_per_llm)
}

/// Parse the LLM JSON response text into a vec of CandidateBullets.
///
/// Limits the output to `max_bullets` items.
pub(crate) fn parse_llm_bullets(
    text: &str,
    max_bullets: usize,
) -> Result<Vec<CandidateBullet>> {
    // Strip markdown code fences if present
    let trimmed = text.trim();
    let json_str = if trimmed.starts_with("```") {
        // Remove opening fence (with optional language tag) and closing fence
        let without_open = trimmed
            .strip_prefix("```json")
            .or_else(|| trimmed.strip_prefix("```"))
            .unwrap_or(trimmed);
        without_open
            .strip_suffix("```")
            .unwrap_or(without_open)
            .trim()
    } else {
        trimmed
    };

    let items: Vec<LlmBulletRaw> = serde_json::from_str(json_str)?;

    let bullets: Vec<CandidateBullet> = items
        .into_iter()
        .take(max_bullets)
        .map(|raw| raw.into_candidate())
        .collect();

    Ok(bullets)
}

/// Raw bullet structure as returned by the LLM.
#[derive(Debug, serde::Deserialize)]
struct LlmBulletRaw {
    content: String,
    #[serde(default = "default_category")]
    category: String,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default = "default_confidence")]
    confidence: f64,
}

fn default_category() -> String {
    "method".to_string()
}

fn default_confidence() -> f64 {
    0.5
}

impl LlmBulletRaw {
    /// Convert the raw LLM output into a CandidateBullet.
    fn into_candidate(self) -> CandidateBullet {
        let knowledge_type = match self.category.to_lowercase().as_str() {
            "method" => KnowledgeType::Method,
            "trick" => KnowledgeType::Trick,
            "pitfall" => KnowledgeType::Pitfall,
            "preference" => KnowledgeType::Preference,
            "pattern" | "knowledge" => KnowledgeType::Knowledge,
            _ => KnowledgeType::Method,
        };

        let score = (self.confidence * 100.0).clamp(0.0, 100.0) as u8;

        let mut metadata = HashMap::new();
        metadata.insert(
            "source".to_string(),
            serde_json::Value::String("llm".to_string()),
        );
        metadata.insert(
            "confidence".to_string(),
            serde_json::json!(self.confidence),
        );

        CandidateBullet {
            content: self.content,
            code_content: None,
            knowledge_type,
            section: Section::General,
            instructivity_score: score,
            related_tools: vec![],
            related_files: vec![],
            key_entities: vec![],
            tags: self.tags,
            distilled_rule: None,
            source_type: SourceType::Interaction,
            memory_category: memorus_core::models::MemoryCategory::General,
            metadata,
            embedding: None,
            sources: Vec::new(),
            // LLM-produced bullets don't carry per-turn anchor context —
            // the anchor extraction happens in the rules-stage distiller.
            anchors: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_llm_bullets_valid_json() {
        let json = r#"[
            {"content": "Use cargo check before build", "category": "trick", "tags": ["cargo"], "confidence": 0.9},
            {"content": "Avoid unwrap in production", "category": "pitfall", "tags": ["error-handling"], "confidence": 0.85}
        ]"#;
        let bullets = parse_llm_bullets(json, 10).unwrap();
        assert_eq!(bullets.len(), 2);
        assert_eq!(bullets[0].content, "Use cargo check before build");
        assert_eq!(bullets[0].knowledge_type, KnowledgeType::Trick);
        assert_eq!(bullets[0].instructivity_score, 90);
        assert_eq!(bullets[1].knowledge_type, KnowledgeType::Pitfall);
    }

    #[test]
    fn test_parse_llm_bullets_with_markdown_fences() {
        let json = "```json\n[{\"content\": \"test\", \"category\": \"method\", \"tags\": [], \"confidence\": 0.8}]\n```";
        let bullets = parse_llm_bullets(json, 10).unwrap();
        assert_eq!(bullets.len(), 1);
        assert_eq!(bullets[0].content, "test");
    }

    #[test]
    fn test_parse_llm_bullets_empty_array() {
        let bullets = parse_llm_bullets("[]", 10).unwrap();
        assert!(bullets.is_empty());
    }

    #[test]
    fn test_parse_llm_bullets_max_limit() {
        let json = r#"[
            {"content": "a", "category": "method", "tags": [], "confidence": 0.5},
            {"content": "b", "category": "method", "tags": [], "confidence": 0.5},
            {"content": "c", "category": "method", "tags": [], "confidence": 0.5}
        ]"#;
        let bullets = parse_llm_bullets(json, 2).unwrap();
        assert_eq!(bullets.len(), 2);
    }

    #[test]
    fn test_parse_llm_bullets_invalid_json() {
        let result = parse_llm_bullets("not json", 10);
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_llm_bullets_defaults() {
        // Missing optional fields should use defaults
        let json = r#"[{"content": "hello"}]"#;
        let bullets = parse_llm_bullets(json, 10).unwrap();
        assert_eq!(bullets.len(), 1);
        assert_eq!(bullets[0].knowledge_type, KnowledgeType::Method);
        assert_eq!(bullets[0].instructivity_score, 50);
    }

    #[test]
    fn test_category_mapping() {
        let cases = vec![
            ("method", KnowledgeType::Method),
            ("trick", KnowledgeType::Trick),
            ("pitfall", KnowledgeType::Pitfall),
            ("preference", KnowledgeType::Preference),
            ("pattern", KnowledgeType::Knowledge),
            ("knowledge", KnowledgeType::Knowledge),
            ("unknown", KnowledgeType::Method),
        ];
        for (cat, expected) in cases {
            let json = format!(
                r#"[{{"content": "test", "category": "{cat}", "tags": [], "confidence": 0.5}}]"#
            );
            let bullets = parse_llm_bullets(&json, 10).unwrap();
            assert_eq!(
                bullets[0].knowledge_type, expected,
                "category '{cat}' should map to {expected:?}"
            );
        }
    }

    #[test]
    fn test_confidence_clamping() {
        let json = r#"[{"content": "a", "confidence": 1.5}, {"content": "b", "confidence": -0.5}]"#;
        let bullets = parse_llm_bullets(json, 10).unwrap();
        assert_eq!(bullets[0].instructivity_score, 100);
        assert_eq!(bullets[1].instructivity_score, 0);
    }
}
