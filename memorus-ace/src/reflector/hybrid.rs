//! Hybrid reflector mode — combines rules-based and LLM-based distillation.
//!
//! Runs the synchronous rules pipeline first, then calls the LLM for
//! augmented extraction, and merges the results with deduplication.
//! Falls back to rules-only results on LLM timeout or error.

use std::time::Duration;

use memorus_core::traits::LlmProvider;

use crate::reflector::prompt::build_llm_prompt;
use crate::reflector::rules::InteractionEvent;
use crate::reflector::stage4_distill::CandidateBullet;
use crate::reflector::Reflector;
use crate::reflector::ReflectorConfig;

/// Run hybrid reflection: rules first, then LLM refinement, merge results.
///
/// If the LLM call times out or returns an error, the rules-only bullets are
/// returned as a fallback (no error is propagated).
pub async fn hybrid_reflect(
    event: &InteractionEvent,
    history: &[InteractionEvent],
    rules_reflector: &Reflector,
    llm: &dyn LlmProvider,
    config: &ReflectorConfig,
) -> Vec<CandidateBullet> {
    // Step 1: Run rules pipeline synchronously
    let rules_bullets = rules_reflector.reflect(event, history);

    // Step 2: Call LLM with timeout, providing rules bullets as context
    let raw_input = format!(
        "User: {}\nAssistant: {}",
        event.user_message, event.assistant_response
    );
    let messages = build_llm_prompt(&raw_input, Some(&rules_bullets));

    let timeout_dur = Duration::from_millis(config.llm_timeout_ms);
    let llm_result = tokio::time::timeout(
        timeout_dur,
        llm.generate_response(&messages, None, None),
    )
    .await;

    let llm_bullets = match llm_result {
        Ok(Ok(memorus_core::traits::LlmResponse::Text(text))) => {
            match crate::reflector::llm::parse_llm_bullets(&text, config.max_bullets_per_llm) {
                Ok(bullets) => bullets,
                Err(e) => {
                    tracing::warn!("Hybrid: LLM response parse failed, falling back to rules: {e}");
                    return rules_bullets;
                }
            }
        }
        Ok(Ok(memorus_core::traits::LlmResponse::ToolCalls(_))) => {
            tracing::warn!("Hybrid: LLM returned tool calls instead of text, falling back to rules");
            return rules_bullets;
        }
        Ok(Err(e)) => {
            tracing::warn!("Hybrid: LLM call failed, falling back to rules: {e}");
            return rules_bullets;
        }
        Err(_) => {
            tracing::warn!(
                "Hybrid: LLM call timed out after {}ms, falling back to rules",
                config.llm_timeout_ms
            );
            return rules_bullets;
        }
    };

    // Step 3: Merge rules + LLM results with deduplication
    merge_bullets(rules_bullets, llm_bullets)
}

/// Merge two bullet lists, deduplicating by content similarity.
///
/// Rules bullets are kept first (higher trust), then LLM bullets that
/// don't have a near-duplicate in the rules set are appended.
fn merge_bullets(
    rules: Vec<CandidateBullet>,
    llm: Vec<CandidateBullet>,
) -> Vec<CandidateBullet> {
    let mut merged = rules;

    for llm_bullet in llm {
        let is_dup = merged.iter().any(|existing| {
            content_similar(&existing.content, &llm_bullet.content)
        });
        if !is_dup {
            merged.push(llm_bullet);
        }
    }

    merged
}

/// Simple content similarity check: two bullets are considered duplicates
/// if one content is a substring of the other (case-insensitive) or if
/// they share > 60% of their words.
fn content_similar(a: &str, b: &str) -> bool {
    let a_trimmed = a.trim();
    let b_trimmed = b.trim();

    // Empty strings are never similar
    if a_trimmed.is_empty() || b_trimmed.is_empty() {
        return false;
    }

    let a_lower = a_trimmed.to_lowercase();
    let b_lower = b_trimmed.to_lowercase();

    // Substring containment check
    if a_lower.contains(&b_lower) || b_lower.contains(&a_lower) {
        return true;
    }

    // Word overlap check
    let a_words: std::collections::HashSet<&str> = a_lower.split_whitespace().collect();
    let b_words: std::collections::HashSet<&str> = b_lower.split_whitespace().collect();

    let intersection = a_words.intersection(&b_words).count();
    let min_len = a_words.len().min(b_words.len());

    if min_len == 0 {
        return false;
    }

    (intersection as f64 / min_len as f64) >= 0.6
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_content_similar_substring() {
        assert!(content_similar("use cargo check", "Use Cargo Check"));
        assert!(content_similar("always use cargo check before commit", "cargo check"));
    }

    #[test]
    fn test_content_similar_word_overlap() {
        assert!(content_similar(
            "use cargo build to compile",
            "use cargo build for compilation"
        ));
    }

    #[test]
    fn test_content_not_similar() {
        assert!(!content_similar(
            "use cargo to build",
            "python virtual environments are useful"
        ));
    }

    #[test]
    fn test_content_similar_empty() {
        assert!(!content_similar("", ""));
        assert!(!content_similar("hello", ""));
    }

    #[test]
    fn test_merge_bullets_no_dups() {
        let rules = vec![make_test_bullet("Bullet A")];
        let llm = vec![make_test_bullet("Completely different bullet B")];
        let merged = merge_bullets(rules, llm);
        assert_eq!(merged.len(), 2);
    }

    #[test]
    fn test_merge_bullets_with_dup() {
        let rules = vec![make_test_bullet("Use cargo check before build")];
        let llm = vec![make_test_bullet("Use cargo check before build")];
        let merged = merge_bullets(rules, llm);
        assert_eq!(merged.len(), 1);
    }

    #[test]
    fn test_merge_bullets_both_empty() {
        let merged = merge_bullets(vec![], vec![]);
        assert!(merged.is_empty());
    }

    fn make_test_bullet(content: &str) -> CandidateBullet {
        use memorus_core::models::{KnowledgeType, MemoryCategory, Section, SourceType};
        use std::collections::HashMap;
        CandidateBullet {
            content: content.to_string(),
            code_content: None,
            knowledge_type: KnowledgeType::Method,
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
}
