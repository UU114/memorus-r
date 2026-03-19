//! L3 metadata matching: tools, entities, and tags.

/// Match query tokens against metadata fields.
///
/// Checks `related_tools`, `key_entities`, and `tags` for overlap with
/// query tokens (case-insensitive). Each hit adds `bonus` to the score.
pub fn match_metadata(
    query_tokens: &[String],
    related_tools: &[String],
    key_entities: &[String],
    tags: &[String],
    bonus: f64,
) -> f64 {
    let mut score = 0.0;
    for token in query_tokens {
        for tool in related_tools {
            if tool.to_lowercase().contains(token.as_str()) {
                score += bonus;
            }
        }
        for entity in key_entities {
            if entity.to_lowercase().contains(token.as_str()) {
                score += bonus;
            }
        }
        for tag in tags {
            if tag.to_lowercase().contains(token.as_str()) {
                score += bonus;
            }
        }
    }
    score
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_related_tools_match() {
        let tokens = vec!["cargo".to_string()];
        let score = match_metadata(
            &tokens,
            &["cargo".to_string(), "rustc".to_string()],
            &[],
            &[],
            10.0,
        );
        assert!((score - 10.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_key_entities_match() {
        let tokens = vec!["rust".to_string()];
        let score = match_metadata(
            &tokens,
            &[],
            &["rust".to_string(), "wasm".to_string()],
            &[],
            10.0,
        );
        assert!((score - 10.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_tags_match() {
        let tokens = vec!["testing".to_string()];
        let score = match_metadata(
            &tokens,
            &[],
            &[],
            &["testing".to_string(), "ci".to_string()],
            10.0,
        );
        assert!((score - 10.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_no_match_returns_zero() {
        let tokens = vec!["python".to_string()];
        let score = match_metadata(
            &tokens,
            &["cargo".to_string()],
            &["rust".to_string()],
            &["testing".to_string()],
            10.0,
        );
        assert!((score).abs() < f64::EPSILON);
    }

    #[test]
    fn test_multiple_matches_accumulate() {
        let tokens = vec!["cargo".to_string(), "rust".to_string()];
        let score = match_metadata(
            &tokens,
            &["cargo".to_string()],
            &["rust".to_string()],
            &["cargo".to_string(), "rust".to_string()],
            10.0,
        );
        // "cargo" matches: tools("cargo") + tags("cargo") = 20
        // "rust" matches: entities("rust") + tags("rust") = 20
        // total = 40
        assert!((score - 40.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_case_insensitive_metadata() {
        let tokens = vec!["cargo".to_string()];
        let score = match_metadata(
            &tokens,
            &["Cargo".to_string()],
            &[],
            &[],
            10.0,
        );
        assert!((score - 10.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_empty_tokens() {
        let tokens: Vec<String> = vec![];
        let score = match_metadata(
            &tokens,
            &["cargo".to_string()],
            &["rust".to_string()],
            &["testing".to_string()],
            10.0,
        );
        assert!((score).abs() < f64::EPSILON);
    }

    #[test]
    fn test_partial_match_in_tool_name() {
        // "docker" token should match "docker-compose" tool name
        let tokens = vec!["docker".to_string()];
        let score = match_metadata(
            &tokens,
            &["docker-compose".to_string()],
            &[],
            &[],
            10.0,
        );
        assert!((score - 10.0).abs() < f64::EPSILON);
    }
}
