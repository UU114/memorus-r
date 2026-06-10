//! Bridges memorus-core config structs (TOML/YAML/dict surface) into the
//! ace runtime engine structs. The core config is the single source of truth
//! for every value that exists on both sides; ace-only knobs keep local
//! defaults here so the two crates' constants cannot drift.

use memorus_core::config as core;

use crate::curator::CuratorConfig as AceCuratorConfig;
use crate::decay::DecayConfig as AceDecayConfig;
use crate::generator::budget::TokenBudget;
use crate::generator::scope::ScopeConfig;
use crate::generator::GeneratorConfig;
use crate::reflector::{ReflectorConfig as AceReflectorConfig, ReflectorMode};

impl From<&core::CuratorConfig> for AceCuratorConfig {
    fn from(c: &core::CuratorConfig) -> Self {
        Self {
            // SoT values flow in from the core config.
            dedup_threshold: c.dedup_threshold,
            conflict_detection: c.conflict_detection,
            conflict_similarity_min: c.conflict_similarity_min,
            conflict_similarity_max: c.conflict_similarity_max,
            // ace-only knobs keep local defaults.
            skip_threshold: 0.95,
            token_overlap_fallback: true,
        }
    }
}

impl From<&core::DecayConfig> for AceDecayConfig {
    fn from(d: &core::DecayConfig) -> Self {
        // The 6 shared decay parameters flow from the core config.
        // `sweep_interval_secs` and `sweep_on_session_end` are
        // scheduling-layer concerns and are intentionally dropped here.
        Self {
            half_life: d.half_life,
            boost_factor: d.boost_factor,
            protection_days: d.protection_days,
            permanent_threshold: d.permanent_threshold,
            archive_threshold: d.archive_threshold,
            recall_boost_enabled: d.recall_boost_enabled,
        }
    }
}

impl From<&core::ReflectorConfig> for AceReflectorConfig {
    fn from(r: &core::ReflectorConfig) -> Self {
        // mode string -> ReflectorMode enum. `validate()` on the core config
        // already guarantees membership in {rules, hybrid, llm}; an unexpected
        // value degrades safely to Rules.
        let mode = match r.mode.as_str() {
            "hybrid" => ReflectorMode::Hybrid,
            "llm" => ReflectorMode::Llm,
            _ => ReflectorMode::Rules,
        };
        // min_score (f64 0-100) -> score_threshold (u8): round + clamp.
        let score_threshold = r.min_score.round().clamp(0.0, 100.0) as u8;
        // ace-only fields (distill_bonus, llm_timeout_ms, max_bullets_per_llm,
        // exec_mode, custom_privacy_patterns, project_root) keep ace defaults;
        // project_root is bound from AceConfig.verification by callers.
        Self {
            mode,
            score_threshold,
            max_content_len: r.max_content_length,
            max_code_lines: r.max_code_lines,
            ..AceReflectorConfig::default()
        }
    }
}

/// Build a Generator config from the core retrieval config.
///
/// Mapping decision, field by field (only fields with a FAITHFUL semantic are
/// derived; everything else keeps the ace `GeneratorConfig::default()`):
///
/// * `scope_boost` -> `ScopeConfig.scope_boost` — direct 1:1 semantic (a
///   multiplier on scope-matching bullets), faithfully mapped.
/// * `token_budget` — a faithful 1:1 value, but it is NOT a `GeneratorConfig`
///   field; it lives on `TokenBudget`/`SearchConfig` and is derived separately
///   via [`token_budget_from`] (and consumed by `AceSearchPipeline`). Kept out
///   of this struct on purpose so the budget stays a per-search knob.
/// * `semantic_weight` / `recency_weight` / `frequency_weight` / `decay_weight`
///   (the core 4-way model) -> the Generator's 2-way `keyword_weight` /
///   `semantic_weight` split is INTENTIONALLY NOT derived. The two are
///   different retrieval abstractions (native vector-store scoring vs. the
///   keyword/semantic `ScoreMerger`); any name-based conversion would be lossy
///   and is explicitly forbidden by the CROSS-LANGUAGE NOTE on
///   `memorus_core::config::RetrievalConfig`. In particular `recency_weight`
///   (a weight in a normalized sum) has NO faithful mapping to the Generator's
///   multiplicative `recency_factor`/`recency_window`, so those keep defaults.
pub fn generator_config_from(r: &core::RetrievalConfig) -> GeneratorConfig {
    GeneratorConfig {
        scope_config: ScopeConfig {
            scope_boost: r.scope_boost,
        },
        // keyword_weight / semantic_weight / recency_factor / recency_window /
        // l1_l2_l3 bonuses / max_results: ace defaults — see the doc above for
        // why the core 4-weight model is not mechanically converted here.
        ..GeneratorConfig::default()
    }
}

/// Build a `TokenBudget` from the core retrieval config's `token_budget`.
pub fn token_budget_from(r: &core::RetrievalConfig) -> TokenBudget {
    TokenBudget {
        max_tokens: r.token_budget,
        ..TokenBudget::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_curator_default_parity() {
        let ace: AceCuratorConfig = (&core::CuratorConfig::default()).into();
        let core_default = core::CuratorConfig::default();
        assert!((ace.dedup_threshold - core_default.dedup_threshold).abs() < f64::EPSILON);
        // SoT convergence: dedup_threshold is 0.9.
        assert!((ace.dedup_threshold - 0.9).abs() < f64::EPSILON);
        assert_eq!(ace.conflict_detection, core_default.conflict_detection);
        assert!(
            (ace.conflict_similarity_min - core_default.conflict_similarity_min).abs()
                < f64::EPSILON
        );
        assert!(
            (ace.conflict_similarity_max - core_default.conflict_similarity_max).abs()
                < f64::EPSILON
        );
        // ace-only knobs.
        assert!((ace.skip_threshold - 0.95).abs() < f64::EPSILON);
        assert!(ace.token_overlap_fallback);
    }

    #[test]
    fn test_decay_default_parity() {
        let ace: AceDecayConfig = (&core::DecayConfig::default()).into();
        let c = core::DecayConfig::default();
        assert!((ace.half_life - c.half_life).abs() < f64::EPSILON);
        assert!((ace.boost_factor - c.boost_factor).abs() < f64::EPSILON);
        assert!((ace.protection_days - c.protection_days).abs() < f64::EPSILON);
        assert_eq!(ace.permanent_threshold, c.permanent_threshold);
        assert!((ace.archive_threshold - c.archive_threshold).abs() < f64::EPSILON);
        assert_eq!(ace.recall_boost_enabled, c.recall_boost_enabled);
    }

    #[test]
    fn test_reflector_min_score_to_threshold() {
        let mut r = core::ReflectorConfig::default();
        r.min_score = 30.0;
        let ace: AceReflectorConfig = (&r).into();
        assert_eq!(ace.score_threshold, 30);
        // Rounding behaviour.
        r.min_score = 49.6;
        let ace: AceReflectorConfig = (&r).into();
        assert_eq!(ace.score_threshold, 50);
        assert_eq!(ace.max_code_lines, r.max_code_lines);
        assert_eq!(ace.max_content_len, r.max_content_length);
    }

    #[test]
    fn test_reflector_mode_mapping() {
        for (s, expect_hybrid, expect_llm) in [
            ("rules", false, false),
            ("hybrid", true, false),
            ("llm", false, true),
        ] {
            let mut r = core::ReflectorConfig::default();
            r.mode = s.to_string();
            let ace: AceReflectorConfig = (&r).into();
            match ace.mode {
                ReflectorMode::Hybrid => assert!(expect_hybrid, "mode {s}"),
                ReflectorMode::Llm => assert!(expect_llm, "mode {s}"),
                ReflectorMode::Rules => {
                    assert!(!expect_hybrid && !expect_llm, "mode {s}")
                }
            }
        }
    }

    #[test]
    fn test_generator_config_scope_boost() {
        let mut r = core::RetrievalConfig::default();
        r.scope_boost = 1.5;
        let g = generator_config_from(&r);
        assert!((g.scope_config.scope_boost - 1.5).abs() < f64::EPSILON);

        r.scope_boost = 2.0;
        let g = generator_config_from(&r);
        assert!((g.scope_config.scope_boost - 2.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_token_budget_from() {
        let mut r = core::RetrievalConfig::default();
        r.token_budget = 4096;
        let tb = token_budget_from(&r);
        assert_eq!(tb.max_tokens, 4096);
    }
}
