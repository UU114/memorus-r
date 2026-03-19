//! LLM-assisted entity and relation extraction from unstructured text.

use std::sync::Arc;

use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{GraphEntity, GraphRelation, LlmProvider, LlmResponse, Message};
use serde::Deserialize;

/// Result of extracting entities and relations from text.
#[derive(Debug, Clone, Default)]
pub struct ExtractionResult {
    pub entities: Vec<GraphEntity>,
    pub relations: Vec<GraphRelation>,
}

/// Prompt template for entity extraction.
const EXTRACTION_PROMPT: &str = r#"Extract all named entities and their relationships from the following text.

Return a JSON object with two arrays:
- "entities": each element has "name" (string), "entity_type" (string, e.g. "Person", "Organization", "Project", "Concept", "Location", "Technology"), and "properties" (object with string values)
- "relations": each element has "source" (string, entity name), "relation_type" (string, e.g. "WORKS_ON", "KNOWS", "USES", "BELONGS_TO", "LOCATED_IN", "DEPENDS_ON"), "target" (string, entity name), and "properties" (object with string values)

IMPORTANT: Return ONLY valid JSON, no markdown, no explanation.

Text:
"#;

/// Internal JSON shape returned by the LLM.
#[derive(Debug, Deserialize)]
struct LlmExtractionResponse {
    #[serde(default)]
    entities: Vec<LlmEntity>,
    #[serde(default)]
    relations: Vec<LlmRelation>,
}

#[derive(Debug, Deserialize)]
struct LlmEntity {
    name: String,
    entity_type: String,
    #[serde(default)]
    properties: std::collections::HashMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct LlmRelation {
    source: String,
    relation_type: String,
    target: String,
    #[serde(default)]
    properties: std::collections::HashMap<String, String>,
}

/// Extract entities and relations from text using an LLM provider.
///
/// If `llm` is `None`, returns an empty result (graceful degradation).
pub async fn extract_entities(
    llm: Option<&Arc<dyn LlmProvider>>,
    text: &str,
) -> Result<ExtractionResult> {
    let llm = match llm {
        Some(l) => l,
        None => {
            tracing::debug!("No LLM provider available, skipping entity extraction");
            return Ok(ExtractionResult::default());
        }
    };

    if text.trim().is_empty() {
        return Ok(ExtractionResult::default());
    }

    let prompt = format!("{EXTRACTION_PROMPT}{text}");
    let messages = vec![Message::user(prompt)];

    let response = llm
        .generate_response(&messages, None, None)
        .await
        .map_err(|e| MemoryError::GraphError {
            source: Some(Box::new(e)),
            message: "LLM entity extraction failed".to_string(),
        })?;

    let response_text = match response {
        LlmResponse::Text(t) => t,
        LlmResponse::ToolCalls(_) => {
            tracing::warn!("LLM returned tool calls instead of text for entity extraction");
            return Ok(ExtractionResult::default());
        }
    };

    parse_extraction_response(&response_text)
}

/// Parse the JSON response from the LLM into entities and relations.
fn parse_extraction_response(text: &str) -> Result<ExtractionResult> {
    // Try to extract JSON from possible markdown code blocks
    let json_text = extract_json_block(text);

    let parsed: LlmExtractionResponse =
        serde_json::from_str(json_text).map_err(|e| MemoryError::GraphError {
            source: Some(Box::new(e)),
            message: format!(
                "Failed to parse entity extraction response as JSON: {}",
                &json_text[..json_text.len().min(200)]
            ),
        })?;

    let entities = parsed
        .entities
        .into_iter()
        .filter(|e| !e.name.is_empty() && !e.entity_type.is_empty())
        .map(|e| GraphEntity {
            name: e.name,
            entity_type: e.entity_type,
            properties: e.properties,
        })
        .collect();

    let relations = parsed
        .relations
        .into_iter()
        .filter(|r| !r.source.is_empty() && !r.target.is_empty() && !r.relation_type.is_empty())
        .map(|r| GraphRelation {
            source: r.source,
            relation_type: r.relation_type,
            target: r.target,
            properties: r.properties,
        })
        .collect();

    Ok(ExtractionResult {
        entities,
        relations,
    })
}

/// Extract a JSON block from text that might be wrapped in markdown code fences.
fn extract_json_block(text: &str) -> &str {
    let trimmed = text.trim();

    // Try ```json ... ``` or ``` ... ```
    if let Some(start) = trimmed.find("```") {
        let after_fence = &trimmed[start + 3..];
        // Skip optional language tag (e.g., "json")
        let content_start = after_fence
            .find('\n')
            .map(|i| i + 1)
            .unwrap_or(0);
        let content = &after_fence[content_start..];
        if let Some(end) = content.find("```") {
            return content[..end].trim();
        }
    }

    trimmed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_json_block_plain() {
        let input = r#"{"entities":[],"relations":[]}"#;
        assert_eq!(extract_json_block(input), input);
    }

    #[test]
    fn test_extract_json_block_code_fence() {
        let input = "```json\n{\"entities\":[],\"relations\":[]}\n```";
        assert_eq!(
            extract_json_block(input),
            r#"{"entities":[],"relations":[]}"#
        );
    }

    #[test]
    fn test_extract_json_block_bare_fence() {
        let input = "```\n{\"entities\":[],\"relations\":[]}\n```";
        assert_eq!(
            extract_json_block(input),
            r#"{"entities":[],"relations":[]}"#
        );
    }

    #[test]
    fn test_parse_extraction_response_valid() {
        let json = r#"{
            "entities": [
                {"name": "Alice", "entity_type": "Person", "properties": {"role": "dev"}},
                {"name": "ProjectX", "entity_type": "Project", "properties": {}}
            ],
            "relations": [
                {"source": "Alice", "relation_type": "WORKS_ON", "target": "ProjectX", "properties": {}}
            ]
        }"#;

        let result = parse_extraction_response(json).unwrap();
        assert_eq!(result.entities.len(), 2);
        assert_eq!(result.entities[0].name, "Alice");
        assert_eq!(result.entities[1].name, "ProjectX");
        assert_eq!(result.relations.len(), 1);
        assert_eq!(result.relations[0].source, "Alice");
        assert_eq!(result.relations[0].relation_type, "WORKS_ON");
        assert_eq!(result.relations[0].target, "ProjectX");
    }

    #[test]
    fn test_parse_extraction_response_empty() {
        let json = r#"{"entities":[],"relations":[]}"#;
        let result = parse_extraction_response(json).unwrap();
        assert!(result.entities.is_empty());
        assert!(result.relations.is_empty());
    }

    #[test]
    fn test_parse_extraction_response_filters_empty_names() {
        let json = r#"{
            "entities": [
                {"name": "", "entity_type": "Person", "properties": {}},
                {"name": "Valid", "entity_type": "Thing", "properties": {}}
            ],
            "relations": [
                {"source": "", "relation_type": "REL", "target": "X", "properties": {}},
                {"source": "A", "relation_type": "REL", "target": "B", "properties": {}}
            ]
        }"#;

        let result = parse_extraction_response(json).unwrap();
        assert_eq!(result.entities.len(), 1);
        assert_eq!(result.entities[0].name, "Valid");
        assert_eq!(result.relations.len(), 1);
        assert_eq!(result.relations[0].source, "A");
    }

    #[test]
    fn test_parse_extraction_response_invalid_json() {
        let result = parse_extraction_response("not json at all");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_extraction_response_with_code_fence() {
        let input = "```json\n{\"entities\":[{\"name\":\"X\",\"entity_type\":\"T\",\"properties\":{}}],\"relations\":[]}\n```";
        let result = parse_extraction_response(input).unwrap();
        assert_eq!(result.entities.len(), 1);
        assert_eq!(result.entities[0].name, "X");
    }

    #[tokio::test]
    async fn test_extract_entities_no_llm() {
        let result = extract_entities(None, "Some text about Alice and Bob").await.unwrap();
        assert!(result.entities.is_empty());
        assert!(result.relations.is_empty());
    }

    #[tokio::test]
    async fn test_extract_entities_empty_text() {
        let result = extract_entities(None, "").await.unwrap();
        assert!(result.entities.is_empty());
    }

    #[test]
    fn test_extraction_result_default() {
        let result = ExtractionResult::default();
        assert!(result.entities.is_empty());
        assert!(result.relations.is_empty());
    }

    #[test]
    fn test_parse_with_properties() {
        let json = r#"{
            "entities": [
                {"name": "Alice", "entity_type": "Person", "properties": {"age": "30", "department": "Engineering"}}
            ],
            "relations": [
                {"source": "Alice", "relation_type": "WORKS_IN", "target": "Engineering", "properties": {"since": "2020"}}
            ]
        }"#;

        let result = parse_extraction_response(json).unwrap();
        assert_eq!(result.entities[0].properties.len(), 2);
        assert_eq!(result.entities[0].properties["age"], "30");
        assert_eq!(result.relations[0].properties.len(), 1);
        assert_eq!(result.relations[0].properties["since"], "2020");
    }
}
