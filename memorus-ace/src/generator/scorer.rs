//! Final score calculation combining all four retrieval layers.

use super::{GeneratorConfig, SearchMode};

/// Breakdown of scores from each retrieval layer.
#[derive(Debug, Clone)]
pub struct ScoreBreakdown {
    /// L1: exact keyword match score
    pub keyword_score: f64,
    /// L2: fuzzy (stem) match score
    pub fuzzy_score: f64,
    /// L3: metadata match score
    pub metadata_score: f64,
    /// L4: semantic cosine similarity (0.0..1.0)
    pub semantic_score: f64,
    /// Decay weight from the bullet (0.0..1.0)
    pub decay_weight: f64,
    /// Recency boost multiplier (>= 1.0)
    pub recency_boost: f64,
    /// Scope boost multiplier (>= 1.0)
    pub scope_boost: f64,
}

impl Default for ScoreBreakdown {
    fn default() -> Self {
        Self {
            keyword_score: 0.0,
            fuzzy_score: 0.0,
            metadata_score: 0.0,
            semantic_score: 0.0,
            decay_weight: 1.0,
            recency_boost: 1.0,
            scope_boost: 1.0,
        }
    }
}

/// Calculate the final combined score.
///
/// Formula:
///   `max_kw = max(L1 + L2 + L3, 1.0)` (avoid division by zero)
///   `norm_keyword = min((L1 + L2 + L3) / max_keyword_score, 1.0)`
///   `score = (norm_keyword * kw_weight + semantic * sem_weight) * decay_weight * recency_boost`
///
/// `max_keyword_score` is derived from config as `l1_bonus + l2_bonus + l3_bonus`
/// (the theoretical score for a single-token query with hits on all layers).
pub fn calculate_final_score(
    scores: &ScoreBreakdown,
    config: &GeneratorConfig,
    mode: &SearchMode,
) -> f64 {
    let raw_keyword = scores.keyword_score + scores.fuzzy_score + scores.metadata_score;
    let max_keyword_score = (config.l1_bonus + config.l2_bonus + config.l3_bonus).max(1.0);
    let norm_keyword = (raw_keyword / max_keyword_score).min(1.0);

    let (kw_weight, sem_weight) = match mode {
        SearchMode::Full => (config.keyword_weight, config.semantic_weight),
        SearchMode::Degraded => (1.0, 0.0),
    };

    let blended =
        norm_keyword * kw_weight + scores.semantic_score.max(0.0) * sem_weight;

    // recency_boost/scope_boost are >1.0 multipliers; clamp to [0,1] so the
    // final score honors the documented score-normalization invariant.
    (blended * scores.decay_weight * scores.recency_boost * scores.scope_boost).clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn default_config() -> GeneratorConfig {
        GeneratorConfig::default()
    }

    #[test]
    fn test_basic_calculation() {
        let config = default_config();
        let scores = ScoreBreakdown {
            keyword_score: 15.0,
            fuzzy_score: 10.0,
            metadata_score: 10.0,
            semantic_score: 0.8,
            decay_weight: 1.0,
            recency_boost: 1.0,
            scope_boost: 1.0,
        };
        let result = calculate_final_score(&scores, &config, &SearchMode::Full);
        // norm_keyword = min((15+10+10) / 35, 1.0) = 1.0
        // blended = 1.0 * 0.6 + 0.8 * 0.4 = 0.6 + 0.32 = 0.92
        // final = 0.92 * 1.0 * 1.0 = 0.92
        assert!((result - 0.92).abs() < 1e-6, "expected 0.92, got {result}");
    }

    #[test]
    fn test_keyword_only() {
        let config = default_config();
        let scores = ScoreBreakdown {
            keyword_score: 15.0,
            fuzzy_score: 0.0,
            metadata_score: 0.0,
            semantic_score: 0.0,
            decay_weight: 1.0,
            recency_boost: 1.0,
            scope_boost: 1.0,
        };
        let result = calculate_final_score(&scores, &config, &SearchMode::Full);
        // norm_keyword = 15/35 = 0.4286
        // blended = 0.4286 * 0.6 + 0 = 0.2571
        let expected = (15.0 / 35.0) * 0.6;
        assert!(
            (result - expected).abs() < 1e-6,
            "expected {expected}, got {result}"
        );
    }

    #[test]
    fn test_semantic_only() {
        let config = default_config();
        let scores = ScoreBreakdown {
            keyword_score: 0.0,
            fuzzy_score: 0.0,
            metadata_score: 0.0,
            semantic_score: 0.95,
            decay_weight: 1.0,
            recency_boost: 1.0,
            scope_boost: 1.0,
        };
        let result = calculate_final_score(&scores, &config, &SearchMode::Full);
        // blended = 0 + 0.95 * 0.4 = 0.38
        assert!((result - 0.38).abs() < 1e-6, "expected 0.38, got {result}");
    }

    #[test]
    fn test_decay_weight_zero_gives_zero() {
        let config = default_config();
        let scores = ScoreBreakdown {
            keyword_score: 15.0,
            fuzzy_score: 10.0,
            metadata_score: 10.0,
            semantic_score: 0.9,
            decay_weight: 0.0,
            recency_boost: 1.0,
            scope_boost: 1.0,
        };
        let result = calculate_final_score(&scores, &config, &SearchMode::Full);
        assert!((result).abs() < f64::EPSILON, "expected 0, got {result}");
    }

    #[test]
    fn test_all_zeros() {
        let config = default_config();
        let scores = ScoreBreakdown::default();
        let result = calculate_final_score(
            &ScoreBreakdown {
                decay_weight: 0.0,
                ..scores
            },
            &config,
            &SearchMode::Full,
        );
        assert!((result).abs() < f64::EPSILON, "expected 0, got {result}");
    }

    #[test]
    fn test_recency_boost_multiplier() {
        let config = default_config();
        let base = ScoreBreakdown {
            keyword_score: 15.0,
            fuzzy_score: 0.0,
            metadata_score: 0.0,
            semantic_score: 0.5,
            decay_weight: 1.0,
            recency_boost: 1.0,
            scope_boost: 1.0,
        };
        let boosted = ScoreBreakdown {
            recency_boost: 1.2,
            ..base.clone()
        };
        let score_base = calculate_final_score(&base, &config, &SearchMode::Full);
        let score_boosted = calculate_final_score(&boosted, &config, &SearchMode::Full);
        assert!(
            (score_boosted - score_base * 1.2).abs() < 1e-6,
            "recency boost should multiply the score"
        );
    }

    #[test]
    fn test_final_score_degraded_mode() {
        let config = default_config();
        let scores = ScoreBreakdown {
            keyword_score: 15.0,
            fuzzy_score: 10.0,
            metadata_score: 10.0,
            semantic_score: 0.9,
            decay_weight: 1.0,
            recency_boost: 1.0,
            scope_boost: 1.0,
        };
        let result = calculate_final_score(&scores, &config, &SearchMode::Degraded);
        // In degraded mode: keyword_weight = 1.0, semantic_weight = 0.0
        // norm_keyword = min((15+10+10)/35, 1.0) = 1.0
        // blended = 1.0 * 1.0 + 0.9 * 0.0 = 1.0
        // final = 1.0 * 1.0 * 1.0 = 1.0
        assert!(
            (result - 1.0).abs() < 1e-6,
            "degraded mode should ignore semantic, expected 1.0, got {result}"
        );
    }

    #[test]
    fn test_final_score_full_vs_degraded() {
        let config = default_config();
        let scores = ScoreBreakdown {
            keyword_score: 15.0,
            fuzzy_score: 10.0,
            metadata_score: 0.0,
            semantic_score: 0.8,
            decay_weight: 1.0,
            recency_boost: 1.0,
            scope_boost: 1.0,
        };
        let full = calculate_final_score(&scores, &config, &SearchMode::Full);
        let degraded = calculate_final_score(&scores, &config, &SearchMode::Degraded);
        // Full: norm_keyword = 25/35 = 0.7143, blended = 0.7143*0.6 + 0.8*0.4 = 0.4286 + 0.32 = 0.7486
        // Degraded: norm_keyword = 25/35 = 0.7143, blended = 0.7143*1.0 + 0 = 0.7143
        assert!(
            (full - degraded).abs() > 1e-6,
            "full and degraded should give different scores: full={full}, degraded={degraded}"
        );
    }

    #[test]
    fn test_negative_semantic_clamped() {
        let config = default_config();
        let scores = ScoreBreakdown {
            keyword_score: 15.0,
            fuzzy_score: 0.0,
            metadata_score: 0.0,
            semantic_score: -0.5,
            decay_weight: 1.0,
            recency_boost: 1.0,
            scope_boost: 1.0,
        };
        let result = calculate_final_score(&scores, &config, &SearchMode::Full);
        // Negative semantic should be clamped to 0
        let expected = (15.0 / 35.0) * 0.6;
        assert!(
            (result - expected).abs() < 1e-6,
            "negative semantic should be clamped, expected {expected}, got {result}"
        );
    }
}
