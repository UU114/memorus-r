//! ACE implementations of the core `IngestPipeline` / `SearchPipeline` traits.
//!
//! These wire the Reflector + Curator + Privacy engines (ingest) and the
//! Generator + RecallBooster (search) into the seams that `memorus-core`
//! exposes. Each surface (bindings, server, CLI) constructs these from config
//! and injects them; when ACE is disabled they are simply never attached.

use std::sync::Arc;

use async_trait::async_trait;
use chrono::Utc;

use memorus_core::config::MemorusConfig;
use memorus_core::error::Result;
use memorus_core::models::{BulletMetadata, Scope};
use memorus_core::traits::pipeline::{
    IngestOutcome, IngestPipeline, MergeInstruction, RankOptions, RankedBullet, RecallSnapshot,
    RecallUpdate, SearchPipeline,
};
use memorus_core::traits::LlmProvider;

use crate::config_bridge::generator_config_from;
use crate::curator::{Curator, CuratorConfig};
use crate::decay::boost::RecallBooster;
use crate::decay::DecayConfig;
use crate::generator::budget::TokenBudget;
use crate::generator::{Generator, SearchConfig};
use crate::privacy::PrivacyEngine;
use crate::reflector::rules::InteractionEvent;
use crate::reflector::stage4_distill::CandidateBullet;
use crate::reflector::{AsyncReflector, ReflectorConfig};

// ---------------------------------------------------------------------------
// Config mapping helpers
// ---------------------------------------------------------------------------

/// Build an ace [`ReflectorConfig`] from the full config.
///
/// Delegates to the canonical `From<&core::ReflectorConfig>` bridge (which maps
/// `min_score -> score_threshold` and `max_code_lines`, the values pipeline.rs
/// previously dropped), then binds the two fields the bridge intentionally
/// leaves to callers: `max_bullets_per_llm` and `project_root` (sourced from
/// the verification config).
fn reflector_config_from_core(cfg: &MemorusConfig) -> ReflectorConfig {
    let mut reflector_cfg: ReflectorConfig = (&cfg.ace.reflector).into();
    reflector_cfg.max_bullets_per_llm = cfg.ace.reflector.max_bullets;
    reflector_cfg.project_root = cfg
        .ace
        .verification
        .project_root
        .as_ref()
        .map(std::path::PathBuf::from);
    reflector_cfg
}

/// Build an ace [`CuratorConfig`] from the core config.
///
/// Delegates to the canonical `From<&core::CuratorConfig>` bridge so the
/// `conflict_similarity_min`/`conflict_similarity_max` knobs reach the curator
/// (the previous partial mapping dropped both).
fn curator_config_from_core(cfg: &MemorusConfig) -> CuratorConfig {
    (&cfg.ace.curator).into()
}

/// Convert the core `config::DecayConfig` into the ace [`DecayConfig`].
///
/// Lives here (rather than in the python binding) so wave 2 can delete its
/// local copy and reuse this one.
pub fn decay_config_from_core(core: &memorus_core::config::DecayConfig) -> DecayConfig {
    DecayConfig {
        half_life: core.half_life,
        boost_factor: core.boost_factor,
        protection_days: core.protection_days,
        permanent_threshold: core.permanent_threshold,
        archive_threshold: core.archive_threshold,
        recall_boost_enabled: core.recall_boost_enabled,
    }
}

// ---------------------------------------------------------------------------
// candidate_to_bullet
// ---------------------------------------------------------------------------

/// Map a reflector [`CandidateBullet`] to a [`BulletMetadata`].
///
/// Code is folded into content per the distiller contract (the candidate's
/// `code_content` is appended). All knowledge fields and provenance are copied
/// through, and the requested `scope` is stamped onto the output.
pub fn candidate_to_bullet(c: CandidateBullet, scope: &Scope) -> BulletMetadata {
    let mut content = c.content;
    if let Some(code) = c.code_content {
        if !code.is_empty() {
            content.push_str("\n\n```\n");
            content.push_str(&code);
            content.push_str("\n```");
        }
    }

    let mut bullet = BulletMetadata::new(content);
    bullet.knowledge_type = c.knowledge_type;
    bullet.section = c.section;
    bullet.instructivity_score = c.instructivity_score;
    bullet.related_tools = c.related_tools;
    bullet.related_files = c.related_files;
    bullet.key_entities = c.key_entities;
    bullet.tags = c.tags;
    bullet.distilled_rule = c.distilled_rule;
    bullet.source_type = c.source_type;
    bullet.metadata = c.metadata;
    bullet.sources = c.sources;
    bullet.anchors = c.anchors;
    bullet.embedding = c.embedding;
    bullet.scope = scope.clone();
    bullet
}

// ---------------------------------------------------------------------------
// AceIngestPipeline
// ---------------------------------------------------------------------------

/// Sanitize -> Reflect -> Curate ingest pipeline.
pub struct AceIngestPipeline {
    reflector: AsyncReflector,
    curator: Option<Curator>,
    sanitizer: PrivacyEngine,
}

impl AceIngestPipeline {
    /// Build from config. `llm` is optional: Llm/Hybrid modes degrade to rules
    /// without it (the AsyncReflector already warns + falls back).
    pub fn from_config(cfg: &MemorusConfig, llm: Option<Arc<dyn LlmProvider>>) -> Self {
        let reflector_cfg = reflector_config_from_core(cfg);
        let reflector = AsyncReflector::new(reflector_cfg, llm);
        let curator = Some(Curator::new(curator_config_from_core(cfg)));
        Self {
            reflector,
            curator,
            sanitizer: PrivacyEngine::new(),
        }
    }
}

#[async_trait]
impl IngestPipeline for AceIngestPipeline {
    async fn process(
        &self,
        content: &str,
        existing: &[BulletMetadata],
        scope: &Scope,
    ) -> Result<IngestOutcome> {
        // 1. Sanitize FIRST (fail-closed boundary). PrivacyEngine::sanitize is
        //    infallible today; the Result contract still holds for future
        //    fallible sanitizers / custom-pattern engines.
        let clean = self.sanitizer.sanitize(content).clean;

        // 2. Reflect over the sanitized interaction.
        let event = InteractionEvent {
            user_message: clean.clone(),
            assistant_response: String::new(),
            tool_calls: Vec::new(),
            timestamp: Utc::now(),
            conversation_id: None,
            turn_offset: None,
        };
        let candidates = self.reflector.reflect(&event, &[]).await;
        if candidates.is_empty() {
            // No candidates ⇒ persist the SANITIZED content as a fallback.
            return Ok(IngestOutcome {
                raw_fallback: Some(clean),
                ..IngestOutcome::default()
            });
        }

        // 3. Curate (Curator::curate is infallible — failure tolerance is
        //    structural).
        let mut outcome = IngestOutcome::default();
        if let Some(curator) = &self.curator {
            let curated = curator.curate(candidates, existing);
            outcome.skipped = curated.to_skip.len();
            for c in curated.to_add {
                outcome.to_add.push(candidate_to_bullet(c, scope));
            }
            for m in curated.to_merge {
                outcome.to_merge.push(MergeInstruction {
                    existing_id: m.existing_id,
                    content: m.merged_bullet.content,
                });
            }
        } else {
            for c in candidates {
                outcome.to_add.push(candidate_to_bullet(c, scope));
            }
        }

        Ok(outcome)
    }
}

// ---------------------------------------------------------------------------
// AceSearchPipeline
// ---------------------------------------------------------------------------

/// Hybrid ranking + recall reinforcement search pipeline.
pub struct AceSearchPipeline {
    generator: Generator,
    booster: RecallBooster,
    /// Default token budget applied when `RankOptions.token_budget` is `None`.
    default_token_budget: usize,
}

impl AceSearchPipeline {
    /// Build from config. The Generator is built via `generator_config_from`
    /// so the documented `retrieval.scope_boost` knob reaches the generator's
    /// `ScopeConfig` (the core 4-way retrieval weights are intentionally NOT
    /// mapped onto the generator's keyword/semantic split — see the
    /// CROSS-LANGUAGE NOTE on `core::config::RetrievalConfig`).
    pub fn from_config(cfg: &MemorusConfig) -> Self {
        let booster = RecallBooster::new(decay_config_from_core(&cfg.ace.decay));
        Self {
            generator: Generator::new(generator_config_from(&cfg.ace.retrieval)),
            booster,
            default_token_budget: cfg.ace.retrieval.token_budget,
        }
    }
}

impl SearchPipeline for AceSearchPipeline {
    fn rank(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        candidates: &[BulletMetadata],
        opts: &RankOptions,
    ) -> Vec<RankedBullet> {
        let sc = SearchConfig {
            limit: opts.limit,
            min_score: opts.min_score,
            token_budget: Some(TokenBudget {
                max_tokens: opts.token_budget.unwrap_or(self.default_token_budget),
                max_results: opts.limit,
            }),
            scope: opts.scope.clone(),
            semantic_overrides: Some(opts.semantic_scores.clone()),
        };
        self.generator
            .search(query, query_embedding, candidates, &sc)
            .into_iter()
            .map(|sb| RankedBullet {
                id: sb.bullet.id,
                score: sb.final_score.clamp(0.0, 1.0),
                token_count: sb.token_count,
            })
            .collect()
    }

    fn reinforce(&self, recalled: &[RecallSnapshot]) -> Vec<RecallUpdate> {
        // RecallBooster::boost_many returns an empty result when
        // recall_boost_enabled=false — that IS the gate.
        let tuples: Vec<_> = recalled
            .iter()
            .map(|s| (s.id, s.recall_count, s.decay_weight, s.created_at))
            .collect();
        let now = Utc::now();
        self.booster
            .boost_many(&tuples)
            .details
            .into_iter()
            .map(|d| RecallUpdate {
                id: d.id,
                recall_count: d.new_recall_count,
                decay_weight: d.new_weight,
                last_recall: now,
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use memorus_core::models::{KnowledgeType, Section, SourceType};
    use std::collections::HashMap;

    fn make_candidate(content: &str) -> CandidateBullet {
        CandidateBullet {
            content: content.to_string(),
            code_content: None,
            knowledge_type: KnowledgeType::Method,
            section: Section::General,
            instructivity_score: 50,
            related_tools: vec!["cargo".to_string()],
            related_files: Vec::new(),
            key_entities: Vec::new(),
            tags: vec!["rust".to_string()],
            distilled_rule: None,
            source_type: SourceType::Interaction,
            metadata: HashMap::new(),
            memory_category: Default::default(),
            embedding: None,
            sources: Vec::new(),
            anchors: Vec::new(),
        }
    }

    #[test]
    fn test_candidate_to_bullet_maps_fields_and_scope() {
        let mut c = make_candidate("use cargo build");
        c.code_content = Some("cargo build --release".to_string());
        let bullet = candidate_to_bullet(c, &Scope::Project("demo".to_string()));
        assert!(bullet.content.contains("use cargo build"));
        assert!(bullet.content.contains("cargo build --release"));
        assert_eq!(bullet.related_tools, vec!["cargo".to_string()]);
        assert_eq!(bullet.tags, vec!["rust".to_string()]);
        assert_eq!(bullet.scope, Scope::Project("demo".to_string()));
    }

    #[test]
    fn test_reflector_config_bridges_min_score_and_max_code_lines() {
        // Regression: pipeline.rs previously dropped these two knobs. The
        // bridged ReflectorConfig must carry the user-set values.
        let mut cfg = MemorusConfig::default();
        cfg.ace.reflector.min_score = 72.0;
        cfg.ace.reflector.max_code_lines = 9;
        cfg.ace.reflector.max_bullets = 17;
        cfg.ace.verification.project_root = Some("src".to_string());
        let r = reflector_config_from_core(&cfg);
        assert_eq!(r.score_threshold, 72);
        assert_eq!(r.max_code_lines, 9);
        assert_eq!(r.max_bullets_per_llm, 17);
        assert_eq!(r.project_root.as_deref(), Some(std::path::Path::new("src")));
    }

    #[test]
    fn test_curator_config_bridges_conflict_similarity_bounds() {
        // Regression: pipeline.rs previously dropped both conflict-similarity
        // bounds, leaving them at the ace defaults.
        let mut cfg = MemorusConfig::default();
        cfg.ace.curator.conflict_similarity_min = 0.42;
        cfg.ace.curator.conflict_similarity_max = 0.77;
        let c = curator_config_from_core(&cfg);
        assert!((c.conflict_similarity_min - 0.42).abs() < f64::EPSILON);
        assert!((c.conflict_similarity_max - 0.77).abs() < f64::EPSILON);
    }

    #[test]
    fn test_search_pipeline_bridges_scope_boost() {
        // Regression: AceSearchPipeline::from_config previously used
        // GeneratorConfig::default(), dropping retrieval.scope_boost.
        let mut cfg = MemorusConfig::default();
        cfg.ace.retrieval.scope_boost = 2.5;
        let p = AceSearchPipeline::from_config(&cfg);
        assert!((p.generator.config().scope_config.scope_boost - 2.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_search_pipeline_rank_applies_default_budget() {
        let mut cfg = MemorusConfig::default();
        cfg.ace.retrieval.token_budget = 4096;
        let p = AceSearchPipeline::from_config(&cfg);
        let bullets = vec![
            BulletMetadata::new("cargo build for rust".to_string()),
            BulletMetadata::new("python tips".to_string()),
        ];
        let opts = RankOptions {
            limit: 10,
            min_score: 0.0,
            token_budget: None, // ⇒ default budget applies
            scope: None,
            semantic_scores: HashMap::new(),
        };
        let ranked = p.rank("cargo build", None, &bullets, &opts);
        assert!(!ranked.is_empty());
        for rb in &ranked {
            assert!(rb.score >= 0.0 && rb.score <= 1.0);
        }
    }

    #[test]
    fn test_reinforce_maps_boost_detail() {
        let cfg = MemorusConfig::default();
        let p = AceSearchPipeline::from_config(&cfg);
        let snap = RecallSnapshot {
            id: uuid::Uuid::new_v4(),
            recall_count: 2,
            decay_weight: 0.5,
            created_at: Utc::now(),
        };
        let updates = p.reinforce(&[snap.clone()]);
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].recall_count, 3);
        assert_eq!(updates[0].id, snap.id);
    }

    #[test]
    fn test_reinforce_empty_when_boost_disabled() {
        let mut cfg = MemorusConfig::default();
        cfg.ace.decay.recall_boost_enabled = false;
        let p = AceSearchPipeline::from_config(&cfg);
        let snap = RecallSnapshot {
            id: uuid::Uuid::new_v4(),
            recall_count: 1,
            decay_weight: 1.0,
            created_at: Utc::now(),
        };
        assert!(p.reinforce(&[snap]).is_empty());
    }

    #[tokio::test]
    async fn test_ingest_raw_fallback_when_no_candidates() {
        let cfg = MemorusConfig::default();
        let pipeline = AceIngestPipeline::from_config(&cfg, None);
        // A bland greeting yields no reflector candidates ⇒ raw fallback.
        let outcome = pipeline
            .process("hello there", &[], &Scope::Global)
            .await
            .unwrap();
        assert!(outcome.to_add.is_empty());
        assert!(outcome.raw_fallback.is_some());
    }
}
