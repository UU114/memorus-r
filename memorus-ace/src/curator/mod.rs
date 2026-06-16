//! Curator -- semantic deduplication of candidate bullets against existing memory.
//!
//! The Curator sits between the Reflector pipeline (which produces
//! [`CandidateBullet`]s) and the storage layer. It compares each candidate
//! against existing [`BulletMetadata`] records using cosine similarity on
//! embeddings (with Jaccard token overlap as a fallback) and classifies them
//! into three buckets: **add**, **merge**, or **skip**.

pub mod conflict;
pub mod dedup;
pub mod executor;
pub mod orchestrator;

use std::collections::HashSet;

use memorus_core::models::{merge_sources, BulletMetadata};
use uuid::Uuid;

use crate::reflector::stage4_distill::CandidateBullet;

use self::dedup::{cosine_similarity, token_overlap};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Thresholds and feature flags for the Curator.
#[derive(Debug, Clone)]
pub struct CuratorConfig {
    /// Similarity at or above which two bullets are considered duplicates
    /// and the candidate is merged into the existing one (default: 0.9 — the
    /// converged source-of-truth value bridged from the core config).
    pub dedup_threshold: f64,
    /// Similarity at or above which the candidate is skipped entirely because
    /// it adds no new information (default: 0.95).
    pub skip_threshold: f64,
    /// When true, fall back to Jaccard token overlap when embeddings are
    /// unavailable for either side of the comparison (default: true).
    pub token_overlap_fallback: bool,
    /// When true, run conflict detection on each candidate (default: true).
    pub conflict_detection: bool,
    /// Minimum similarity for conflict detection range (default: 0.5).
    pub conflict_similarity_min: f64,
    /// Maximum similarity for conflict detection range (default: 0.8).
    pub conflict_similarity_max: f64,
}

impl Default for CuratorConfig {
    /// Delegates to the core config default via the bridge so the ace and core
    /// constants cannot drift. `dedup_threshold` is therefore 0.9 (the
    /// converged source-of-truth value), not the old ace literal 0.8.
    fn default() -> Self {
        Self::from(&memorus_core::config::CuratorConfig::default())
    }
}

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

/// Aggregated outcome of a curation pass.
#[derive(Debug, Clone, Default)]
pub struct CurateResult {
    /// Candidates that are novel enough to be added as new bullets.
    pub to_add: Vec<CandidateBullet>,
    /// Candidates that overlap with an existing bullet and should replace it.
    pub to_merge: Vec<MergeAction>,
    /// Candidates that are near-duplicates and should be discarded.
    pub to_skip: Vec<SkipAction>,
    /// Detected conflicts (reserved -- always empty in this Story).
    pub conflicts: Vec<ConflictInfo>,
}

/// Describes a merge between a candidate and an existing bullet.
#[derive(Debug, Clone)]
pub struct MergeAction {
    /// UUID of the existing bullet to be replaced / updated.
    pub existing_id: Uuid,
    /// The merged bullet produced by combining the candidate and existing data.
    pub merged_bullet: CandidateBullet,
    /// The similarity score that triggered the merge.
    pub similarity: f64,
}

/// Describes why a candidate was skipped.
#[derive(Debug, Clone)]
pub struct SkipAction {
    /// UUID of the existing bullet that made the candidate redundant.
    pub existing_id: Uuid,
    /// The similarity score.
    pub similarity: f64,
    /// Human-readable reason.
    pub reason: String,
}

// Re-export conflict types for public API convenience.
pub use self::conflict::{ConflictInfo, ConflictType};

// ---------------------------------------------------------------------------
// Curator
// ---------------------------------------------------------------------------

/// Pure-computation curator -- no LLM calls, no async I/O.
pub struct Curator {
    config: CuratorConfig,
}

impl Curator {
    /// Create a new Curator with the given configuration.
    pub fn new(config: CuratorConfig) -> Self {
        Self { config }
    }

    /// Curate a batch of candidates against existing memory.
    ///
    /// For each candidate the best matching existing bullet is found and the
    /// candidate is classified as:
    /// - **skip** when similarity >= skip_threshold,
    /// - **merge** when similarity >= dedup_threshold (but below skip),
    /// - **add** otherwise.
    ///
    /// Additionally, when `conflict_detection` is enabled, each candidate is
    /// checked for semantic conflicts against existing bullets. Conflicts are
    /// **advisory only** and never affect the add/merge/skip classification.
    pub fn curate(
        &self,
        candidates: Vec<CandidateBullet>,
        existing: &[BulletMetadata],
    ) -> CurateResult {
        let mut result = CurateResult::default();

        for candidate in candidates {
            // --- Conflict detection (advisory) ---
            if self.config.conflict_detection {
                let conflicts = conflict::detect_conflicts(
                    &candidate,
                    existing,
                    |c, b| self.compute_similarity(c, b),
                    self.config.conflict_similarity_min,
                    self.config.conflict_similarity_max,
                );
                result.conflicts.extend(conflicts);
            }

            // --- Dedup classification ---
            match self.find_best_match(&candidate, existing) {
                Some((best, similarity)) if similarity >= self.config.skip_threshold => {
                    result.to_skip.push(SkipAction {
                        existing_id: best.id,
                        similarity,
                        reason: format!(
                            "Near-duplicate (similarity {similarity:.4}) of existing bullet {}",
                            best.id
                        ),
                    });
                }
                Some((best, similarity)) if similarity >= self.config.dedup_threshold => {
                    let merged = self.merge(&candidate, best);
                    result.to_merge.push(MergeAction {
                        existing_id: best.id,
                        merged_bullet: merged,
                        similarity,
                    });
                }
                _ => {
                    result.to_add.push(candidate);
                }
            }
        }

        result
    }

    /// Find the existing bullet most similar to the candidate.
    ///
    /// Returns None when existing is empty.
    fn find_best_match<'a>(
        &self,
        candidate: &CandidateBullet,
        existing: &'a [BulletMetadata],
    ) -> Option<(&'a BulletMetadata, f64)> {
        let mut best: Option<(&'a BulletMetadata, f64)> = None;

        for bullet in existing {
            let sim = self.compute_similarity(candidate, bullet);
            if let Some((_, best_sim)) = best {
                if sim > best_sim {
                    best = Some((bullet, sim));
                }
            } else {
                best = Some((bullet, sim));
            }
        }

        best
    }

    /// Compute similarity between a candidate and an existing bullet.
    ///
    /// Prefers cosine similarity on embeddings when both sides have them;
    /// falls back to Jaccard token overlap when configured.
    fn compute_similarity(&self, candidate: &CandidateBullet, existing: &BulletMetadata) -> f64 {
        if let (Some(emb_a), Some(emb_b)) = (&candidate.embedding, &existing.embedding) {
            return cosine_similarity(emb_a, emb_b);
        }

        if self.config.token_overlap_fallback {
            return token_overlap(&candidate.content, &existing.content);
        }

        0.0
    }

    /// Merge a candidate with an existing bullet, producing a new
    /// CandidateBullet that combines the best of both.
    ///
    /// Strategy:
    /// - content: keep the longer version.
    /// - instructivity_score: keep the higher value.
    /// - tags, related_tools, key_entities: union (deduplicated).
    /// - All other fields: keep the candidate values.
    fn merge(&self, candidate: &CandidateBullet, existing: &BulletMetadata) -> CandidateBullet {
        let content = if existing.content.len() > candidate.content.len() {
            existing.content.clone()
        } else {
            candidate.content.clone()
        };

        let instructivity_score =
            candidate.instructivity_score.max(existing.instructivity_score);

        let tags = merge_string_vecs(&candidate.tags, &existing.tags);
        let related_tools = merge_string_vecs(&candidate.related_tools, &existing.related_tools);
        let key_entities = merge_string_vecs(&candidate.key_entities, &existing.key_entities);
        let sources = merge_sources(&existing.sources, &candidate.sources);

        CandidateBullet {
            content,
            code_content: candidate.code_content.clone(),
            knowledge_type: candidate.knowledge_type.clone(),
            section: candidate.section.clone(),
            instructivity_score,
            related_tools,
            related_files: candidate.related_files.clone(),
            key_entities,
            tags,
            distilled_rule: candidate.distilled_rule.clone(),
            source_type: candidate.source_type.clone(),
            memory_category: candidate.memory_category.clone(),
            metadata: candidate.metadata.clone(),
            embedding: candidate.embedding.clone(),
            sources,
            // STORY-R100 — merge anchors from both sides; dedupe by
            // (file_path, anchor_hash) so repeated curations don't grow
            // the list unboundedly.
            anchors: merge_anchors(&existing.anchors, &candidate.anchors),
        }
    }
}

/// Union two anchor lists, deduping by `(file_path, anchor_hash)`.
/// First occurrence wins so existing anchors keep their original
/// `created_at`.
fn merge_anchors(
    existing: &[memorus_core::models::Anchor],
    new: &[memorus_core::models::Anchor],
) -> Vec<memorus_core::models::Anchor> {
    let mut out: Vec<memorus_core::models::Anchor> = Vec::new();
    let mut seen: std::collections::HashSet<(String, String)> = std::collections::HashSet::new();
    for anchor in existing.iter().chain(new.iter()) {
        let key = (anchor.file_path.clone(), anchor.anchor_hash.clone());
        if seen.insert(key) {
            out.push(anchor.clone());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Corpus consolidation
// ---------------------------------------------------------------------------

/// A group of bullets that should be merged together.
#[derive(Debug, Clone)]
pub struct MergeGroup {
    /// IDs of bullets in this group (the first is the "best" / survivor).
    pub bullet_ids: Vec<uuid::Uuid>,
    /// Maximum similarity within the group.
    pub max_similarity: f64,
}

/// Result of a corpus-wide consolidation pass.
#[derive(Debug, Clone, Default)]
pub struct ConsolidateResult {
    /// Groups of near-duplicate bullets that should be merged.
    pub merge_groups: Vec<MergeGroup>,
    /// IDs of bullets that are near-exact duplicates and can be removed.
    pub redundant_ids: Vec<uuid::Uuid>,
    /// Conflicts detected between bullets.
    pub conflicts: Vec<conflict::ConflictInfo>,
    /// Total bullet pairs compared.
    pub pairs_compared: usize,
}

impl Curator {
    /// Re-run deduplication across the entire corpus.
    ///
    /// Unlike [`curate`] which compares new candidates against existing bullets,
    /// this method compares all existing bullets against each other to find
    /// accumulated redundancy and conflicts.
    ///
    /// `max_per_pass` limits the number of bullets processed to avoid O(n^2)
    /// blowup on large corpora. Pass `usize::MAX` to process everything.
    pub fn consolidate_corpus(
        &self,
        bullets: &[BulletMetadata],
        max_per_pass: usize,
    ) -> ConsolidateResult {
        let mut result = ConsolidateResult::default();
        let n = bullets.len().min(max_per_pass);
        if n < 2 {
            return result;
        }

        let slice = &bullets[..n];

        // Track which bullets are already grouped to avoid double-merging
        let mut grouped: std::collections::HashSet<uuid::Uuid> = std::collections::HashSet::new();

        for i in 0..n {
            if grouped.contains(&slice[i].id) {
                continue;
            }
            let mut group_ids = vec![slice[i].id];
            let mut max_sim = 0.0_f64;

            for j in (i + 1)..n {
                if grouped.contains(&slice[j].id) {
                    continue;
                }
                result.pairs_compared += 1;

                let sim = self.compute_bullet_similarity(&slice[i], &slice[j]);

                if sim >= self.config.skip_threshold {
                    // Near-exact duplicate: mark for removal
                    result.redundant_ids.push(slice[j].id);
                    grouped.insert(slice[j].id);
                } else if sim >= self.config.dedup_threshold {
                    // Merge candidate
                    group_ids.push(slice[j].id);
                    grouped.insert(slice[j].id);
                    max_sim = max_sim.max(sim);
                }

                // Conflict detection
                if self.config.conflict_detection {
                    // STORY-R104: anchor-mismatch fires regardless of text
                    // similarity — gated only by shared anchor region +
                    // verified/stale split. Run it unconditionally.
                    if conflict::detect_anchor_mismatch(&slice[i], &slice[j]) {
                        result.conflicts.push(conflict::ConflictInfo {
                            candidate_content: slice[i].content.clone(),
                            candidate_id: Some(slice[i].id),
                            existing_id: slice[j].id,
                            existing_content: slice[j].content.clone(),
                            similarity: sim,
                            conflict_type: conflict::ConflictType::AnchorMismatch,
                            reason: "anchor_mismatch".to_string(),
                        });
                    } else if sim >= self.config.conflict_similarity_min
                        && sim < self.config.conflict_similarity_max
                    {
                        let conflicts = conflict::detect_bullet_conflicts(
                            &slice[i],
                            &slice[j],
                            sim,
                        );
                        result.conflicts.extend(conflicts);
                    }
                }
            }

            if group_ids.len() > 1 {
                grouped.insert(slice[i].id);
                result.merge_groups.push(MergeGroup {
                    bullet_ids: group_ids,
                    max_similarity: max_sim,
                });
            }
        }

        result
    }

    /// Compute similarity between two existing bullets.
    fn compute_bullet_similarity(&self, a: &BulletMetadata, b: &BulletMetadata) -> f64 {
        if let (Some(emb_a), Some(emb_b)) = (&a.embedding, &b.embedding) {
            return cosine_similarity(emb_a, emb_b);
        }

        if self.config.token_overlap_fallback {
            return token_overlap(&a.content, &b.content);
        }

        0.0
    }
}

impl Default for Curator {
    fn default() -> Self {
        Self::new(CuratorConfig::default())
    }
}

// ---------------------------------------------------------------------------
// Supersede edge hook (STORY-R096)
// ---------------------------------------------------------------------------

/// Describe a single Supersede action for edge-recording purposes.
///
/// The struct is intentionally decoupled from `MergeAction` so it can be
/// emitted by either the inline Curator flow OR R094's Idle Orchestrator
/// Curator executor. Callers write the actual edge into an `EdgeStore`
/// via `memorus_providers::edges::write_supersedes_edge`.
#[derive(Debug, Clone)]
pub struct SupersedeRecord {
    /// ID of the bullet being replaced (the "old" one).
    pub existing_id: Uuid,
    /// ID of the new/merged bullet that replaces it.
    pub new_id: Uuid,
}

impl SupersedeRecord {
    /// Construct a new record; caller guarantees `existing_id != new_id`.
    pub fn new(existing_id: Uuid, new_id: Uuid) -> Self {
        Self {
            existing_id,
            new_id,
        }
    }
}

/// Build `SupersedeRecord`s from a Curator `CurateResult.to_merge` list.
///
/// *new_ids* maps each existing bullet UUID to the replacement UUID.
/// Entries whose `existing_id == new_id` are dropped (they would become
/// self-loops in the edge graph).
pub fn supersedes_from_merges(
    merges: &[MergeAction],
    new_ids: &std::collections::HashMap<Uuid, Uuid>,
) -> Vec<SupersedeRecord> {
    merges
        .iter()
        .filter_map(|m| {
            let new_id = new_ids.get(&m.existing_id).copied()?;
            if new_id == m.existing_id {
                return None;
            }
            Some(SupersedeRecord::new(m.existing_id, new_id))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Merge two string vectors into one, preserving order (candidate first) and
/// removing duplicates.
fn merge_string_vecs(a: &[String], b: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut result = Vec::new();
    for item in a.iter().chain(b.iter()) {
        if seen.insert(item.clone()) {
            result.push(item.clone());
        }
    }
    result
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use memorus_core::models::{KnowledgeType, MemoryCategory, Section, SourceType};

    use super::*;

    // -- Test helpers --------------------------------------------------------

    /// Build a minimal CandidateBullet for testing.
    fn make_candidate(content: &str) -> CandidateBullet {
        CandidateBullet {
            content: content.to_string(),
            code_content: None,
            knowledge_type: KnowledgeType::Method,
            section: Section::Commands,
            instructivity_score: 70,
            related_tools: vec!["cargo".to_string()],
            related_files: vec![],
            key_entities: vec!["rust".to_string()],
            tags: vec!["type:method".to_string()],
            distilled_rule: None,
            source_type: SourceType::Interaction,
            memory_category: MemoryCategory::General,
            metadata: HashMap::new(),
            embedding: None,
            sources: Vec::new(),
            anchors: Vec::new(),
        }
    }

    /// Build a minimal BulletMetadata for testing.
    fn make_existing(content: &str) -> BulletMetadata {
        BulletMetadata {
            content: content.to_string(),
            ..BulletMetadata::default()
        }
    }

    /// Build a CandidateBullet with an embedding.
    fn make_candidate_with_embedding(content: &str, emb: Vec<f32>) -> CandidateBullet {
        let mut c = make_candidate(content);
        c.embedding = Some(emb);
        c
    }

    /// Build a BulletMetadata with an embedding.
    fn make_existing_with_embedding(content: &str, emb: Vec<f32>) -> BulletMetadata {
        let mut b = make_existing(content);
        b.embedding = Some(emb);
        b
    }

    // -- Novel knowledge -> to_add -------------------------------------------

    #[test]
    fn test_novel_knowledge_added() {
        let curator = Curator::default();
        let candidates = vec![make_candidate("brand new knowledge")];
        let existing = vec![make_existing("completely different topic")];

        let result = curator.curate(candidates, &existing);
        assert_eq!(result.to_add.len(), 1);
        assert!(result.to_merge.is_empty());
        assert!(result.to_skip.is_empty());
    }

    // -- High similarity -> to_skip ------------------------------------------

    #[test]
    fn test_high_similarity_skipped() {
        let curator = Curator::default();
        let candidates =
            vec![make_candidate_with_embedding("use cargo build", vec![1.0, 0.0, 0.0])];
        let existing =
            vec![make_existing_with_embedding("use cargo build", vec![1.0, 0.0, 0.0])];

        let result = curator.curate(candidates, &existing);
        assert!(result.to_add.is_empty());
        assert!(result.to_merge.is_empty());
        assert_eq!(result.to_skip.len(), 1);
        assert!((result.to_skip[0].similarity - 1.0).abs() < 1e-6);
    }

    // -- Medium similarity -> to_merge ---------------------------------------

    #[test]
    fn test_medium_similarity_merged() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.92, 0.3919, 0.0];

        let sim = dedup::cosine_similarity(&a, &b);
        assert!(
            (0.8..0.95).contains(&sim),
            "test setup: expected similarity in [0.8, 0.95), got {sim}"
        );

        let curator = Curator::default();
        let candidates = vec![make_candidate_with_embedding("use cargo build", a)];
        let existing = vec![make_existing_with_embedding("use cargo build --release", b)];

        let result = curator.curate(candidates, &existing);
        assert!(result.to_add.is_empty());
        assert_eq!(result.to_merge.len(), 1);
        assert!(result.to_skip.is_empty());
        assert!(result.to_merge[0].similarity >= 0.8);
        assert!(result.to_merge[0].similarity < 0.95);
    }

    // -- Low similarity -> to_add --------------------------------------------

    #[test]
    fn test_low_similarity_added() {
        let candidates = vec![make_candidate_with_embedding("topic A", vec![1.0, 0.0])];
        let existing = vec![make_existing_with_embedding("topic B", vec![0.0, 1.0])];

        let curator = Curator::default();
        let result = curator.curate(candidates, &existing);
        assert_eq!(result.to_add.len(), 1);
        assert!(result.to_merge.is_empty());
        assert!(result.to_skip.is_empty());
    }

    // -- Empty candidates ----------------------------------------------------

    #[test]
    fn test_empty_candidates() {
        let curator = Curator::default();
        let result = curator.curate(vec![], &[make_existing("something")]);
        assert!(result.to_add.is_empty());
        assert!(result.to_merge.is_empty());
        assert!(result.to_skip.is_empty());
    }

    // -- Empty existing memory -----------------------------------------------

    #[test]
    fn test_empty_existing() {
        let curator = Curator::default();
        let candidates = vec![make_candidate("knowledge A"), make_candidate("knowledge B")];
        let result = curator.curate(candidates, &[]);
        assert_eq!(result.to_add.len(), 2);
        assert!(result.to_merge.is_empty());
        assert!(result.to_skip.is_empty());
    }

    // -- Batch deduplication -------------------------------------------------

    #[test]
    fn test_batch_mixed_results() {
        let curator = Curator::default();

        let c1 = make_candidate_with_embedding("skip me", vec![1.0, 0.0, 0.0]);
        let c2 = make_candidate_with_embedding("add me", vec![0.0, 1.0, 0.0]);
        let c3 = make_candidate_with_embedding("merge me", vec![0.92, 0.3919, 0.0]);

        let existing = vec![make_existing_with_embedding("existing", vec![1.0, 0.0, 0.0])];

        let result = curator.curate(vec![c1, c2, c3], &existing);
        assert_eq!(result.to_skip.len(), 1, "one skip expected");
        assert_eq!(result.to_add.len(), 1, "one add expected");
        assert_eq!(result.to_merge.len(), 1, "one merge expected");
    }

    // -- Token overlap fallback ----------------------------------------------

    #[test]
    fn test_token_overlap_fallback_identical() {
        let curator = Curator::default();
        let candidates = vec![make_candidate("use cargo build")];
        let existing = vec![make_existing("use cargo build")];

        let result = curator.curate(candidates, &existing);
        assert_eq!(result.to_skip.len(), 1);
        assert!(result.to_add.is_empty());
    }

    #[test]
    fn test_token_overlap_fallback_partial() {
        let curator = Curator::default();
        let candidates = vec![make_candidate("use cargo build")];
        let existing = vec![make_existing("use cargo test")];

        let result = curator.curate(candidates, &existing);
        assert_eq!(result.to_add.len(), 1);
    }

    #[test]
    fn test_token_overlap_disabled() {
        let config = CuratorConfig {
            token_overlap_fallback: false,
            ..CuratorConfig::default()
        };
        let curator = Curator::new(config);
        let candidates = vec![make_candidate("use cargo build")];
        let existing = vec![make_existing("use cargo build")];

        let result = curator.curate(candidates, &existing);
        assert_eq!(result.to_add.len(), 1);
        assert!(result.to_skip.is_empty());
    }

    // -- Merge strategy ------------------------------------------------------

    #[test]
    fn test_merge_keeps_longer_content() {
        let curator = Curator::default();
        let mut candidate = make_candidate("short");
        candidate.embedding = Some(vec![0.92, 0.3919, 0.0]);

        let mut existing = make_existing("this is a much longer content string");
        existing.embedding = Some(vec![1.0, 0.0, 0.0]);

        let result = curator.curate(vec![candidate], &[existing.clone()]);
        assert_eq!(result.to_merge.len(), 1);
        assert_eq!(result.to_merge[0].merged_bullet.content, existing.content);
    }

    #[test]
    fn test_merge_keeps_higher_score() {
        let curator = Curator::default();
        let mut candidate = make_candidate("content");
        candidate.instructivity_score = 90;
        candidate.embedding = Some(vec![0.92, 0.3919, 0.0]);

        let mut existing = make_existing("content");
        existing.instructivity_score = 60;
        existing.embedding = Some(vec![1.0, 0.0, 0.0]);

        let result = curator.curate(vec![candidate], &[existing]);
        assert_eq!(result.to_merge.len(), 1);
        assert_eq!(result.to_merge[0].merged_bullet.instructivity_score, 90);
    }

    #[test]
    fn test_merge_keeps_higher_existing_score() {
        let curator = Curator::default();
        let mut candidate = make_candidate("content");
        candidate.instructivity_score = 50;
        candidate.embedding = Some(vec![0.92, 0.3919, 0.0]);

        let mut existing = make_existing("content");
        existing.instructivity_score = 85;
        existing.embedding = Some(vec![1.0, 0.0, 0.0]);

        let result = curator.curate(vec![candidate], &[existing]);
        assert_eq!(result.to_merge.len(), 1);
        assert_eq!(result.to_merge[0].merged_bullet.instructivity_score, 85);
    }

    #[test]
    fn test_merge_unions_tags() {
        let curator = Curator::default();
        let mut candidate = make_candidate("content");
        candidate.tags = vec!["a".to_string(), "b".to_string()];
        candidate.embedding = Some(vec![0.92, 0.3919, 0.0]);

        let mut existing = make_existing("content");
        existing.tags = vec!["b".to_string(), "c".to_string()];
        existing.embedding = Some(vec![1.0, 0.0, 0.0]);

        let result = curator.curate(vec![candidate], &[existing]);
        assert_eq!(result.to_merge.len(), 1);
        let merged_tags = &result.to_merge[0].merged_bullet.tags;
        assert!(merged_tags.contains(&"a".to_string()));
        assert!(merged_tags.contains(&"b".to_string()));
        assert!(merged_tags.contains(&"c".to_string()));
        assert_eq!(merged_tags.len(), 3, "no duplicates in merged tags");
    }

    #[test]
    fn test_merge_unions_tools() {
        let curator = Curator::default();
        let mut candidate = make_candidate("content");
        candidate.related_tools = vec!["cargo".to_string(), "rustc".to_string()];
        candidate.embedding = Some(vec![0.92, 0.3919, 0.0]);

        let mut existing = make_existing("content");
        existing.related_tools = vec!["rustc".to_string(), "clippy".to_string()];
        existing.embedding = Some(vec![1.0, 0.0, 0.0]);

        let result = curator.curate(vec![candidate], &[existing]);
        assert_eq!(result.to_merge.len(), 1);
        let merged_tools = &result.to_merge[0].merged_bullet.related_tools;
        assert!(merged_tools.contains(&"cargo".to_string()));
        assert!(merged_tools.contains(&"rustc".to_string()));
        assert!(merged_tools.contains(&"clippy".to_string()));
        assert_eq!(merged_tools.len(), 3);
    }

    #[test]
    fn test_merge_unions_entities() {
        let curator = Curator::default();
        let mut candidate = make_candidate("content");
        candidate.key_entities = vec!["rust".to_string(), "wasm".to_string()];
        candidate.embedding = Some(vec![0.92, 0.3919, 0.0]);

        let mut existing = make_existing("content");
        existing.key_entities = vec!["wasm".to_string(), "tokio".to_string()];
        existing.embedding = Some(vec![1.0, 0.0, 0.0]);

        let result = curator.curate(vec![candidate], &[existing]);
        assert_eq!(result.to_merge.len(), 1);
        let merged = &result.to_merge[0].merged_bullet.key_entities;
        assert!(merged.contains(&"rust".to_string()));
        assert!(merged.contains(&"wasm".to_string()));
        assert!(merged.contains(&"tokio".to_string()));
        assert_eq!(merged.len(), 3);
    }

    // -- Source tracking ------------------------------------------------------

    fn test_src(conv: &str, offset: u32, seconds: i64) -> memorus_core::models::SourceRef {
        use chrono::{TimeZone, Utc};
        memorus_core::models::SourceRef {
            conversation_id: conv.to_string(),
            turn_hash: memorus_core::models::SourceRef::compute_turn_hash(&format!(
                "{conv}:{offset}"
            )),
            turn_offset: offset,
            timestamp: Utc
                .with_ymd_and_hms(2026, 1, 1, 0, 0, 0)
                .unwrap()
                + chrono::Duration::seconds(seconds),
            role: "assistant".to_string(),
        }
    }

    #[test]
    fn test_merge_unions_sources_dedup_and_sort() {
        let curator = Curator::default();
        let mut candidate = make_candidate("content");
        candidate.sources = vec![
            test_src("c1", 0, 10),
            test_src("c1", 1, 20),
        ];
        candidate.embedding = Some(vec![0.92, 0.3919, 0.0]);

        let mut existing = make_existing("content");
        existing.sources = vec![
            test_src("c1", 0, 10), // duplicate of candidate
            test_src("c2", 0, 5),
        ];
        existing.embedding = Some(vec![1.0, 0.0, 0.0]);

        let result = curator.curate(vec![candidate], &[existing]);
        assert_eq!(result.to_merge.len(), 1);
        let merged = &result.to_merge[0].merged_bullet.sources;
        assert_eq!(merged.len(), 3);
        // Sorted ascending by timestamp
        let mut prev = merged[0].timestamp;
        for s in merged.iter().skip(1) {
            assert!(s.timestamp >= prev);
            prev = s.timestamp;
        }
    }

    #[test]
    fn test_merge_preserves_existing_sources_when_candidate_empty() {
        let curator = Curator::default();
        let mut candidate = make_candidate("content");
        candidate.embedding = Some(vec![0.92, 0.3919, 0.0]);

        let mut existing = make_existing("content");
        existing.sources = vec![test_src("c1", 0, 10)];
        existing.embedding = Some(vec![1.0, 0.0, 0.0]);

        let result = curator.curate(vec![candidate], &[existing]);
        assert_eq!(result.to_merge.len(), 1);
        assert_eq!(result.to_merge[0].merged_bullet.sources.len(), 1);
    }

    #[test]
    fn test_merge_caps_sources_at_50() {
        let curator = Curator::default();
        let mut candidate = make_candidate("content");
        candidate.sources = (0..30)
            .map(|i| test_src(&format!("c-{i:03}"), 0, i as i64))
            .collect();
        candidate.embedding = Some(vec![0.92, 0.3919, 0.0]);

        let mut existing = make_existing("content");
        existing.sources = (0..40)
            .map(|i| test_src(&format!("d-{i:03}"), 0, 1000 + i as i64))
            .collect();
        existing.embedding = Some(vec![1.0, 0.0, 0.0]);

        let result = curator.curate(vec![candidate], &[existing]);
        assert_eq!(result.to_merge.len(), 1);
        assert_eq!(
            result.to_merge[0].merged_bullet.sources.len(),
            memorus_core::models::SOURCES_CAP
        );
    }

    // -- Conflict detection integrated into curate ----------------------------

    #[test]
    fn test_no_conflicts_for_identical_content() {
        // Identical content has similarity 1.0, which is >= conflict_similarity_max,
        // so no conflict detection is attempted.
        let curator = Curator::default();
        let candidates = vec![make_candidate("anything")];
        let existing = vec![make_existing("anything")];

        let result = curator.curate(candidates, &existing);
        assert!(result.conflicts.is_empty());
    }

    #[test]
    fn test_conflict_detection_disabled() {
        let config = CuratorConfig {
            conflict_detection: false,
            ..CuratorConfig::default()
        };
        let curator = Curator::new(config);
        // Even with contradictory content, no conflicts when disabled
        let candidates = vec![make_candidate("do not use unwrap in production")];
        let existing = vec![make_existing("use unwrap in production")];

        let result = curator.curate(candidates, &existing);
        assert!(result.conflicts.is_empty());
    }

    #[test]
    fn test_conflict_detected_via_curate() {
        // Use embeddings to control the similarity score precisely.
        // We want similarity in [0.5, 0.8) to trigger conflict detection.
        // cos([1,0,0], [0.8,0.6,0]) = 0.8/1.0 = 0.8 -- that is at sim_max boundary.
        // cos([1,0,0], [0.7,0.7,0]) ≈ 0.7/0.9899 ≈ 0.707 -- in range [0.5, 0.8).
        let mut candidate = make_candidate("Do not use unwrap in production");
        candidate.embedding = Some(vec![1.0, 0.0, 0.0]);

        let mut existing = make_existing("Use unwrap in production");
        existing.embedding = Some(vec![0.7, 0.7, 0.0]);

        let curator = Curator::default();
        let result = curator.curate(vec![candidate], &[existing]);
        // The candidate should be added (similarity ~0.707 < dedup_threshold 0.8)
        assert_eq!(result.to_add.len(), 1);
        // And a conflict should be detected (negation difference)
        assert_eq!(result.conflicts.len(), 1);
        assert_eq!(result.conflicts[0].conflict_type, ConflictType::Negation);
    }

    // -- CuratorConfig default -----------------------------------------------

    #[test]
    fn test_config_defaults() {
        let config = CuratorConfig::default();
        // dedup_threshold is bridged from the core config SoT (0.9), not the
        // old ace literal 0.8.
        assert!((config.dedup_threshold - 0.9).abs() < 1e-6);
        assert!((config.skip_threshold - 0.95).abs() < 1e-6);
        assert!(config.token_overlap_fallback);
        assert!(config.conflict_detection);
        assert!((config.conflict_similarity_min - 0.5).abs() < 1e-6);
        assert!((config.conflict_similarity_max - 0.8).abs() < 1e-6);
    }

    // -- Curator::default ----------------------------------------------------

    #[test]
    fn test_curator_default() {
        let curator = Curator::default();
        // Converged source-of-truth dedup threshold.
        assert!((curator.config.dedup_threshold - 0.9).abs() < 1e-6);
    }

    // -- merge_string_vecs helper --------------------------------------------

    #[test]
    fn test_merge_string_vecs_basic() {
        let a = vec!["x".to_string(), "y".to_string()];
        let b = vec!["y".to_string(), "z".to_string()];
        let merged = super::merge_string_vecs(&a, &b);
        assert_eq!(merged, vec!["x", "y", "z"]);
    }

    #[test]
    fn test_merge_string_vecs_empty() {
        let merged = super::merge_string_vecs(&[], &[]);
        assert!(merged.is_empty());
    }

    // -- consolidate_corpus tests -------------------------------------------

    #[test]
    fn test_consolidate_empty_corpus() {
        let curator = Curator::default();
        let result = curator.consolidate_corpus(&[], usize::MAX);
        assert!(result.merge_groups.is_empty());
        assert!(result.redundant_ids.is_empty());
        assert_eq!(result.pairs_compared, 0);
    }

    #[test]
    fn test_consolidate_single_bullet() {
        let curator = Curator::default();
        let bullets = vec![make_existing("only one bullet")];
        let result = curator.consolidate_corpus(&bullets, usize::MAX);
        assert!(result.merge_groups.is_empty());
        assert!(result.redundant_ids.is_empty());
    }

    #[test]
    fn test_consolidate_finds_near_duplicates() {
        let curator = Curator::new(CuratorConfig {
            token_overlap_fallback: true,
            skip_threshold: 0.95,
            dedup_threshold: 0.5,
            ..CuratorConfig::default()
        });
        let bullets = vec![
            make_existing("use cargo build to compile the project"),
            make_existing("use cargo build to compile the project today"),
            make_existing("completely different topic about testing"),
        ];
        let result = curator.consolidate_corpus(&bullets, usize::MAX);
        // The first two are very similar — should be grouped
        assert!(
            !result.merge_groups.is_empty() || !result.redundant_ids.is_empty(),
            "should detect overlap between similar bullets"
        );
    }

    #[test]
    fn test_consolidate_respects_max_per_pass() {
        let curator = Curator::default();
        let bullets: Vec<BulletMetadata> = (0..10)
            .map(|i| make_existing(&format!("bullet number {i}")))
            .collect();
        let result = curator.consolidate_corpus(&bullets, 3);
        // Should only compare within the first 3 bullets
        assert!(result.pairs_compared <= 3); // C(3,2) = 3
    }
}
