//! Token budget control for Generator search results.
//!
//! Provides a simple token estimation (no external tokenizer dependency)
//! and budget-based truncation to keep retrieval output within LLM context limits.

use super::ScoredBullet;

/// Token budget configuration for controlling output size.
#[derive(Debug, Clone)]
pub struct TokenBudget {
    /// Maximum total tokens across all returned results, default 2000
    pub max_tokens: usize,
    /// Maximum number of results to return, default 5
    pub max_results: usize,
}

impl Default for TokenBudget {
    fn default() -> Self {
        Self {
            max_tokens: 2000,
            max_results: 5,
        }
    }
}

/// Estimate token count for text using a heuristic.
///
/// English/ASCII: ~4 chars per token.
/// Chinese/CJK and other non-ASCII: ~1.5 chars per token (modeled as 3 units per char, divided by 4).
///
/// Returns at least 1 token for any input.
pub fn estimate_tokens(text: &str) -> usize {
    let mut char_count = 0u64;
    for ch in text.chars() {
        if ch.is_ascii() {
            char_count += 1; // ASCII: 1 unit (will divide by 4)
        } else {
            char_count += 3; // CJK: 3 units (will divide by 4, gives ~0.75 per char)
        }
    }
    ((char_count / 4) as usize).max(1)
}

/// Apply token budget to pre-sorted results (must be sorted by `final_score` descending).
///
/// Returns truncated results with `token_count` populated.
/// Always includes at least the first result even if it exceeds the budget.
pub fn apply_budget(results: Vec<ScoredBullet>, budget: &TokenBudget) -> Vec<ScoredBullet> {
    let mut output = Vec::new();
    let mut total_tokens: usize = 0;

    for mut result in results {
        if output.len() >= budget.max_results {
            break;
        }
        let tokens = estimate_tokens(&result.bullet.content);
        result.token_count = tokens;

        // Always include the first result
        if !output.is_empty() && total_tokens + tokens > budget.max_tokens {
            break;
        }
        total_tokens += tokens;
        output.push(result);
    }
    output
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator::scorer::ScoreBreakdown;
    use crate::generator::SearchMode;
    use chrono::Utc;
    use memorus_core::models::bullet::BulletMetadata;

    /// Helper: create a ScoredBullet with the given content and score.
    fn make_scored(content: &str, score: f64) -> ScoredBullet {
        let bullet = BulletMetadata {
            content: content.to_string(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
            decay_weight: 1.0,
            ..BulletMetadata::default()
        };
        ScoredBullet {
            verification_hints: crate::generator::verification::generate_hints(&bullet.content),
            freshness: crate::generator::freshness::compute_freshness(&bullet),
            bullet,
            final_score: score,
            scores: ScoreBreakdown::default(),
            mode: SearchMode::Full,
            token_count: 0,
        }
    }

    #[test]
    fn test_estimate_tokens_english() {
        // "hello world" = 11 ASCII chars → 11 / 4 = 2
        let tokens = estimate_tokens("hello world");
        assert_eq!(tokens, 2);
    }

    #[test]
    fn test_estimate_tokens_chinese() {
        // "你好世界" = 4 CJK chars → 4*3 = 12 units → 12/4 = 3
        let tokens = estimate_tokens("你好世界");
        assert_eq!(tokens, 3);
    }

    #[test]
    fn test_estimate_tokens_mixed() {
        // "hello你好" = 5 ASCII (5 units) + 2 CJK (6 units) = 11 → 11/4 = 2
        let tokens = estimate_tokens("hello你好");
        assert_eq!(tokens, 2);
    }

    #[test]
    fn test_estimate_tokens_empty() {
        // Empty string → 0/4 = 0, but min is 1
        let tokens = estimate_tokens("");
        assert_eq!(tokens, 1);
    }

    #[test]
    fn test_apply_budget_max_results() {
        let results: Vec<ScoredBullet> = (0..10)
            .map(|i| make_scored(&format!("short {i}"), 1.0 - i as f64 * 0.1))
            .collect();
        let budget = TokenBudget {
            max_tokens: 100_000, // large enough not to limit
            max_results: 3,
        };
        let output = apply_budget(results, &budget);
        assert_eq!(output.len(), 3, "should truncate at max_results=3");
        // Verify token_count is populated
        for r in &output {
            assert!(r.token_count > 0, "token_count should be populated");
        }
    }

    #[test]
    fn test_apply_budget_max_tokens() {
        // Each "a".repeat(40) = 40 ASCII chars → 10 tokens
        let results: Vec<ScoredBullet> = (0..10)
            .map(|i| make_scored(&"a".repeat(40), 1.0 - i as f64 * 0.1))
            .collect();
        let budget = TokenBudget {
            max_tokens: 25, // fits 2 items (10+10=20), third would exceed (30>25)
            max_results: 100,
        };
        let output = apply_budget(results, &budget);
        assert_eq!(output.len(), 2, "should stop when tokens exceed budget");
    }

    #[test]
    fn test_apply_budget_first_result_always_included() {
        // Single very large result: 4000 ASCII chars → 1000 tokens
        let results = vec![make_scored(&"x".repeat(4000), 1.0)];
        let budget = TokenBudget {
            max_tokens: 10, // way below the first result's token count
            max_results: 5,
        };
        let output = apply_budget(results, &budget);
        assert_eq!(
            output.len(),
            1,
            "first result must always be included even if over budget"
        );
        assert_eq!(output[0].token_count, 1000);
    }

    #[test]
    fn test_apply_budget_both_limits() {
        // 5 items, each ~10 tokens (40 ASCII chars)
        let results: Vec<ScoredBullet> = (0..5)
            .map(|i| make_scored(&"b".repeat(40), 1.0 - i as f64 * 0.1))
            .collect();

        // max_results=4, max_tokens=25 → token limit hit first at 2 items
        let budget = TokenBudget {
            max_tokens: 25,
            max_results: 4,
        };
        let output = apply_budget(results, &budget);
        assert_eq!(
            output.len(),
            2,
            "token limit should take effect before max_results"
        );
    }

    #[test]
    fn test_token_budget_default() {
        let budget = TokenBudget::default();
        assert_eq!(budget.max_tokens, 2000);
        assert_eq!(budget.max_results, 5);
    }
}
