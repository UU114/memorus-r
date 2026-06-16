//! Generator: four-layer hybrid retrieval engine.
//!
//! Combines L1 (exact keyword), L2 (fuzzy/stem), L3 (metadata), and L4 (semantic)
//! scoring layers with decay weighting and recency boost to rank memory bullets.

pub mod budget;
pub mod derivability;
pub mod freshness;
pub mod graph;
pub mod keyword;
pub mod metadata;
pub mod scope;
pub mod scorer;
pub mod semantic;
pub mod verification;

#[cfg(test)]
pub(crate) mod tests_helpers;

use chrono::Utc;
use memorus_core::config::GraphExpansionConfig;
use memorus_core::models::bullet::BulletMetadata;
use memorus_core::models::Scope;
use scope::ScopeConfig;
use scorer::ScoreBreakdown;
use std::collections::{HashMap, HashSet};
use tracing::debug;

use self::graph::{EdgeProvider, GraphNeighbor};

/// Search mode indicating whether the Generator operates with full or degraded capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchMode {
    /// All 4 layers (L1+L2+L3+L4)
    Full,
    /// Keyword only (L1+L2+L3), no semantic
    Degraded,
}

/// Configuration for the Generator scoring engine.
#[derive(Debug, Clone)]
pub struct GeneratorConfig {
    /// Weight for combined keyword score (L1+L2+L3), default 0.6
    pub keyword_weight: f64,
    /// Weight for semantic similarity (L4), default 0.4
    pub semantic_weight: f64,
    /// Maximum results before truncation, default 20
    pub max_results: usize,
    /// Recency boost factor, default 0.2
    pub recency_factor: f64,
    /// Recency window in days, default 7.0
    pub recency_window: f64,
    /// L1 exact match bonus per token hit, default 15.0
    pub l1_bonus: f64,
    /// L2 fuzzy match bonus per stem hit, default 10.0
    pub l2_bonus: f64,
    /// L3 metadata match bonus per hit, default 10.0
    pub l3_bonus: f64,
    /// Scope-related configuration (boost for matching scope)
    pub scope_config: ScopeConfig,
}

impl Default for GeneratorConfig {
    fn default() -> Self {
        Self {
            keyword_weight: 0.6,
            semantic_weight: 0.4,
            max_results: 20,
            recency_factor: 0.2,
            recency_window: 7.0,
            l1_bonus: 15.0,
            l2_bonus: 10.0,
            l3_bonus: 10.0,
            scope_config: ScopeConfig::default(),
        }
    }
}

/// Search configuration for a single query.
#[derive(Debug, Clone)]
pub struct SearchConfig {
    /// Maximum number of results to return, default 10
    pub limit: usize,
    /// Minimum final score threshold, default 0.0
    pub min_score: f64,
    /// Optional token budget to limit total output size
    pub token_budget: Option<budget::TokenBudget>,
    /// Optional scope filter: only include bullets matching this scope (Global always included)
    pub scope: Option<Scope>,
    /// Pre-computed semantic similarity per bullet UUID string. When present
    /// for a bullet, used as the L4 score instead of embedding cosine
    /// (payload-hydrated bullets carry no embedding to recompute from).
    pub semantic_overrides: Option<HashMap<String, f64>>,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            limit: 10,
            min_score: 0.0,
            token_budget: None,
            scope: None,
            semantic_overrides: None,
        }
    }
}

/// A bullet with its computed final score and layer breakdown.
#[derive(Debug, Clone)]
pub struct ScoredBullet {
    /// The original bullet metadata
    pub bullet: BulletMetadata,
    /// Combined final score
    pub final_score: f64,
    /// Per-layer score breakdown
    pub scores: ScoreBreakdown,
    /// Search mode used when scoring this bullet
    pub mode: SearchMode,
    /// Estimated token count (populated by [`budget::apply_budget`], default 0)
    pub token_count: usize,
    /// Advisory hints: what to verify before acting on this memory.
    pub verification_hints: Vec<verification::VerificationHint>,
    /// Age-based staleness information for consumer display.
    pub freshness: freshness::FreshnessInfo,
}

/// Four-layer hybrid retrieval engine.
///
/// Scores pre-fetched bullets against a query using keyword, fuzzy, metadata,
/// and semantic similarity layers, weighted by decay and recency.
pub struct Generator {
    config: GeneratorConfig,
}

impl Generator {
    /// Create a new Generator with the given configuration.
    pub fn new(config: GeneratorConfig) -> Self {
        Self { config }
    }

    /// Read-only access to the resolved generator configuration.
    pub fn config(&self) -> &GeneratorConfig {
        &self.config
    }

    /// Main search method: score bullets against a query.
    ///
    /// Takes pre-fetched bullets (the caller is responsible for fetching them
    /// from a VectorStore). This decoupled design improves testability.
    ///
    /// Callers wanting graph-aware retrieval (STORY-R096) should use
    /// [`Generator::search_with_graph`] instead, which layers an
    /// Adamic-Adar expansion stage on top of this method's output.
    pub fn search(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        bullets: &[BulletMetadata],
        search_config: &SearchConfig,
    ) -> Vec<ScoredBullet> {
        let mode = if query_embedding.is_some() {
            SearchMode::Full
        } else {
            SearchMode::Degraded
        };
        debug!(?mode, "generator search mode");

        let query_tokens = self.tokenize(query);
        let limit = search_config.limit.min(self.config.max_results);

        let mut results: Vec<ScoredBullet> = bullets
            .iter()
            // Filter by scope BEFORE scoring to avoid wasted computation
            .filter(|bullet| scope::should_include(&bullet.scope, &search_config.scope))
            .map(|bullet| {
                let (scores, final_score) = self.score_bullet(
                    query,
                    &query_tokens,
                    query_embedding,
                    bullet,
                    &mode,
                    &search_config.scope,
                    search_config.semantic_overrides.as_ref(),
                );
                // Apply derivability penalty, keeping the result within [0,1].
                let deriv = derivability::compute_derivability(&bullet.content);
                let adjusted_score = (final_score * deriv.weight_modifier).clamp(0.0, 1.0);

                ScoredBullet {
                    verification_hints: verification::generate_hints(&bullet.content),
                    freshness: freshness::compute_freshness(bullet),
                    bullet: bullet.clone(),
                    final_score: adjusted_score,
                    scores,
                    mode,
                    token_count: 0,
                }
            })
            .filter(|sb| sb.final_score >= search_config.min_score)
            .collect();

        // Sort by final_score descending (stable sort to preserve order for ties)
        results.sort_by(|a, b| {
            b.final_score
                .partial_cmp(&a.final_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        results.truncate(limit);

        // Apply token budget if configured
        if let Some(ref token_budget) = search_config.token_budget {
            budget::apply_budget(results, token_budget)
        } else {
            results
        }
    }

    /// Search + graph expansion (STORY-R096).
    ///
    /// Runs [`Self::search`] to produce the base top-K, then expands 1
    /// hop over *edges* using weighted Adamic-Adar. When
    /// `graph_config.enabled` is `false` this method is **byte-identical**
    /// to [`Self::search`] (same IDs, scores, and order).
    ///
    /// The final score of each bullet becomes
    /// `base_score + graph_config.graph_score_weight * graph_score`.
    /// New neighbors (not in the base top-K) are pulled in via
    /// *bullet_lookup* and inserted with `base_score = 0`.
    pub fn search_with_graph<P: EdgeProvider>(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        bullets: &[BulletMetadata],
        search_config: &SearchConfig,
        edges: &P,
        graph_config: &GraphExpansionConfig,
    ) -> Vec<ScoredBullet> {
        let mut base = self.search(query, query_embedding, bullets, search_config);
        if !graph_config.enabled || base.is_empty() {
            return base;
        }

        // Build a quick lookup for pulling in *new* neighbor bullets.
        let by_id: HashMap<String, &BulletMetadata> =
            bullets.iter().map(|b| (b.id.to_string(), b)).collect();

        let limit = search_config.limit.min(self.config.max_results);
        let seed_mode = if query_embedding.is_some() {
            SearchMode::Full
        } else {
            SearchMode::Degraded
        };

        let seeds: Vec<(String, f64)> = base
            .iter()
            .map(|sb| (sb.bullet.id.to_string(), sb.final_score))
            .collect();
        let excluded: HashSet<String> = seeds.iter().map(|(id, _)| id.clone()).collect();

        let neighbors: Vec<GraphNeighbor> = graph::expand_neighbors(
            &seeds,
            edges,
            graph_config.k_expand,
            &excluded,
        );

        if neighbors.is_empty() {
            return base;
        }

        // Boost scores of bullets already in base.
        base = graph::apply_graph_scores(
            &base,
            &neighbors,
            graph_config.graph_score_weight,
        );

        // Append new neighbors (those not in base).
        let existing_ids: HashSet<String> =
            base.iter().map(|sb| sb.bullet.id.to_string()).collect();
        for neigh in &neighbors {
            if existing_ids.contains(&neigh.bullet_id) {
                continue;
            }
            let Some(bullet) = by_id.get(neigh.bullet_id.as_str()) else {
                continue;
            };
            let stub = graph::scored_bullet_for_new_neighbor(
                (*bullet).clone(),
                neigh.graph_score,
                graph_config.graph_score_weight,
                seed_mode,
            );
            base.push(stub);
        }

        // Re-sort and re-truncate.
        base.sort_by(|a, b| {
            b.final_score
                .partial_cmp(&a.final_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        base.truncate(limit);
        base
    }

    /// Tokenize a query string into lowercase tokens.
    fn tokenize(&self, query: &str) -> Vec<String> {
        query
            .split_whitespace()
            .map(|w| w.to_lowercase())
            .filter(|w| !w.is_empty())
            .collect()
    }

    /// Score a single bullet against the query across all four layers.
    #[allow(clippy::too_many_arguments)]
    fn score_bullet(
        &self,
        query: &str,
        query_tokens: &[String],
        query_embedding: Option<&[f32]>,
        bullet: &BulletMetadata,
        mode: &SearchMode,
        search_scope: &Option<Scope>,
        semantic_overrides: Option<&HashMap<String, f64>>,
    ) -> (ScoreBreakdown, f64) {
        // L1: exact keyword match
        let keyword_score =
            keyword::exact_match(query_tokens, &bullet.content, self.config.l1_bonus);

        // L2: fuzzy stem match
        let fuzzy_score = keyword::fuzzy_match(query, &bullet.content, self.config.l2_bonus);

        // L3: metadata match
        let metadata_score = metadata::match_metadata(
            query_tokens,
            &bullet.related_tools,
            &bullet.key_entities,
            &bullet.tags,
            self.config.l3_bonus,
        );

        // L4: semantic similarity. Prefer a pre-computed override (payload-
        // hydrated bullets carry no embedding to recompute cosine from);
        // otherwise fall back to direct cosine when both embeddings exist.
        let semantic_score = semantic_overrides
            .and_then(|m| m.get(&bullet.id.to_string()).copied())
            .unwrap_or_else(|| match (query_embedding, bullet.embedding.as_deref()) {
                (Some(qe), Some(be)) => semantic::cosine_similarity(qe, be),
                _ => 0.0,
            });

        // Decay weight from bullet
        let decay_weight = bullet.decay_weight;

        // Recency boost: 1.0 + recency_factor * max(0, 1.0 - age_days / recency_window)
        // Guard against future-dated bullets (clock skew) producing negative age,
        // which would inflate the recency boost past its valid range.
        let age_days = (Utc::now() - bullet.created_at).num_seconds().max(0) as f64 / 86400.0;
        let recency_boost = 1.0
            + self.config.recency_factor
                * (1.0 - age_days / self.config.recency_window).max(0.0);

        // Scope boost: matching scope gets a boost, others get 1.0
        let scope_boost = scope::calculate_boost(
            &bullet.scope,
            search_scope,
            self.config.scope_config.scope_boost,
        );

        let breakdown = ScoreBreakdown {
            keyword_score,
            fuzzy_score,
            metadata_score,
            semantic_score,
            decay_weight,
            recency_boost,
            scope_boost,
        };

        let final_score = scorer::calculate_final_score(&breakdown, &self.config, mode);

        (breakdown, final_score)
    }

    /// Extend a completed search result with provisional hits from the
    /// inbox (STORY-R095).
    ///
    /// Each pending inbox entry whose `content + assistant_message` keyword-matches
    /// the query is scored by the L1 ExactMatcher, scaled by `provisional_factor`
    /// (typically 0.5), and inserted as a synthetic [`ScoredBullet`]. The
    /// synthetic bullet's metadata carries `provisional=true` and its bullet
    /// ID is a freshly-generated [`uuid::Uuid`] — callers differentiate
    /// provisional from stored bullets by inspecting the ``metadata``
    /// ``"provisional"`` flag inside ``BulletMetadata::metadata``.
    ///
    /// Consumed inbox entries are automatically skipped.
    pub fn search_with_pending(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        bullets: &[BulletMetadata],
        search_config: &SearchConfig,
        inbox: &crate::reflector::inbox::Inbox,
        provisional_factor: f64,
    ) -> Vec<ScoredBullet> {
        let mut base = self.search(query, query_embedding, bullets, search_config);

        let pending = match inbox.list_pending() {
            Ok(v) => v,
            Err(e) => {
                debug!("search_with_pending: inbox read failed: {}", e);
                return base;
            }
        };
        if pending.is_empty() {
            return base;
        }

        let query_tokens = self.tokenize(query);
        let factor = provisional_factor.clamp(0.0, 1.0);

        for entry in pending {
            let content_full = format!(
                "{}\n{}",
                entry.content,
                entry.assistant_message.as_deref().unwrap_or(""),
            );
            // Count the number of query tokens that appear literally in the
            // inbox text (matches the L1 ExactMatcher heuristic).
            let content_lc = content_full.to_ascii_lowercase();
            let hits = query_tokens
                .iter()
                .filter(|t| !t.is_empty() && content_lc.contains(t.as_str()))
                .count();
            if hits == 0 {
                continue;
            }
            let raw_score = hits as f64 * self.config.l1_bonus;
            let normalized = raw_score / 35.0; // align with Python provisional path
            let final_score = normalized * factor;
            if final_score < search_config.min_score {
                continue;
            }
            let mut meta = BulletMetadata {
                content: entry.content.clone(),
                ..Default::default()
            };
            meta.metadata.insert(
                "provisional".to_string(),
                serde_json::Value::Bool(true),
            );
            meta.metadata.insert(
                "inbox_id".to_string(),
                serde_json::Value::String(entry.id.clone()),
            );
            meta.metadata.insert(
                "conversation_id".to_string(),
                serde_json::Value::String(entry.conversation_id.clone()),
            );
            meta.metadata.insert(
                "turn_offset".to_string(),
                serde_json::Value::Number(entry.turn_offset.into()),
            );
            base.push(ScoredBullet {
                verification_hints: Vec::new(),
                freshness: freshness::FreshnessInfo {
                    age_days: 0,
                    last_verified_at: None,
                    staleness_warning: None,
                },
                bullet: meta,
                final_score,
                scores: scorer::ScoreBreakdown::default(),
                mode: SearchMode::Degraded,
                token_count: 0,
            });
        }
        base.sort_by(|a, b| {
            b.final_score
                .partial_cmp(&a.final_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let limit = search_config.limit.min(self.config.max_results);
        base.truncate(limit);
        base
    }

    /// Search with a TopicPage Stage A match prepended (STORY-R097).
    ///
    /// When `topics_config.enabled` is `false` this returns exactly what
    /// `self.search(...)` would — byte-identical behaviour.
    ///
    /// When enabled, the caller supplies a list of
    /// `(page_id, title_plus_summary, bullet_ids)` tuples representing
    /// persisted TopicPages. The Generator scores those entries via the
    /// usual keyword path; if the top match exceeds
    /// `topics_config.topic_match_threshold`, a synthetic topic head
    /// `ScoredBullet` is inserted at position 0 and its backing bullets
    /// follow.
    pub fn search_with_topics(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        bullets: &[BulletMetadata],
        search_config: &SearchConfig,
        topics_config: &memorus_core::config::TopicsConfig,
        pages: &[TopicPageSnapshot],
    ) -> Vec<ScoredBullet> {
        if !topics_config.enabled || pages.is_empty() {
            return self.search(query, query_embedding, bullets, search_config);
        }

        let query_tokens = self.tokenize(query);
        let mut best_idx: Option<usize> = None;
        let mut best_score = 0.0_f64;
        for (i, p) in pages.iter().enumerate() {
            let kw = keyword::exact_match(&query_tokens, &p.body, self.config.l1_bonus);
            let fz = keyword::fuzzy_match(query, &p.body, self.config.l2_bonus);
            // Same normalisation as the Python side — rough /70 cap.
            let normalized = ((kw + fz) / 70.0).clamp(0.0, 1.0);
            if normalized > best_score {
                best_score = normalized;
                best_idx = Some(i);
            }
        }

        let Some(idx) = best_idx else {
            return self.search(query, query_embedding, bullets, search_config);
        };
        if best_score < topics_config.topic_match_threshold {
            return self.search(query, query_embedding, bullets, search_config);
        }

        let page = &pages[idx];
        let id_set: HashSet<String> = page.bullet_ids.iter().cloned().collect();
        let backing: Vec<BulletMetadata> = bullets
            .iter()
            .filter(|b| id_set.contains(&b.id.to_string()))
            .cloned()
            .collect();
        if backing.is_empty() {
            return self.search(query, query_embedding, bullets, search_config);
        }

        let mut backing_cfg = search_config.clone();
        backing_cfg.limit = 3;
        let mut scored_backing =
            self.search(query, query_embedding, &backing, &backing_cfg);
        let backing_max = scored_backing.first().map(|sb| sb.final_score).unwrap_or(0.0);
        let final_score = topics_config.page_score_weight * best_score
            + topics_config.backing_score_weight * backing_max;

        let mut head_meta = BulletMetadata {
            content: page.body.clone(),
            ..Default::default()
        };
        head_meta
            .metadata
            .insert("topic_page".into(), serde_json::Value::Bool(true));
        head_meta
            .metadata
            .insert("topic_id".into(), serde_json::Value::String(page.id.clone()));
        head_meta.metadata.insert(
            "topic_slug".into(),
            serde_json::Value::String(page.slug.clone()),
        );
        head_meta.metadata.insert(
            "title".into(),
            serde_json::Value::String(page.title.clone()),
        );
        head_meta.metadata.insert(
            "bullet_ids".into(),
            serde_json::Value::Array(
                page.bullet_ids
                    .iter()
                    .cloned()
                    .map(serde_json::Value::String)
                    .collect(),
            ),
        );

        let head = ScoredBullet {
            verification_hints: Vec::new(),
            freshness: freshness::FreshnessInfo {
                age_days: 0,
                last_verified_at: None,
                staleness_warning: None,
            },
            bullet: head_meta,
            final_score,
            scores: scorer::ScoreBreakdown::default(),
            mode: SearchMode::Degraded,
            token_count: 0,
        };

        let mut results = Vec::with_capacity(1 + scored_backing.len());
        results.push(head);
        results.append(&mut scored_backing);
        let limit = search_config.limit.min(self.config.max_results);
        results.truncate(limit);
        results
    }
}

/// Minimal snapshot of a persisted `TopicPage` passed into
/// [`Generator::search_with_topics`] — decouples the Generator from the
/// `SqliteTopicStore` so unit tests can build inputs without SQLite.
#[derive(Debug, Clone)]
pub struct TopicPageSnapshot {
    pub id: String,
    pub slug: String,
    pub title: String,
    /// Concatenation of title + summary, scored against the query as a single blob.
    pub body: String,
    pub bullet_ids: Vec<String>,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{Duration, Utc};

    /// Helper: create a bullet with given content and optional embedding.
    fn make_bullet(content: &str) -> BulletMetadata {
        BulletMetadata {
            content: content.to_string(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
            decay_weight: 1.0,
            ..BulletMetadata::default()
        }
    }

    fn make_bullet_with_age(content: &str, age_days: i64) -> BulletMetadata {
        let created = Utc::now() - Duration::days(age_days);
        BulletMetadata {
            content: content.to_string(),
            created_at: created,
            updated_at: created,
            decay_weight: 1.0,
            ..BulletMetadata::default()
        }
    }

    fn make_bullet_with_embedding(content: &str, embedding: Vec<f32>) -> BulletMetadata {
        BulletMetadata {
            content: content.to_string(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
            decay_weight: 1.0,
            embedding: Some(embedding),
            ..BulletMetadata::default()
        }
    }

    fn make_bullet_with_metadata(
        content: &str,
        tools: Vec<String>,
        entities: Vec<String>,
        tags: Vec<String>,
    ) -> BulletMetadata {
        BulletMetadata {
            content: content.to_string(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
            decay_weight: 1.0,
            related_tools: tools,
            key_entities: entities,
            tags,
            ..BulletMetadata::default()
        }
    }

    // -- search with exact keyword match ------------------------------------

    #[test]
    fn test_search_exact_keyword_match_high_score() {
        let generator = Generator::new(GeneratorConfig::default());
        let bullets = vec![
            make_bullet("Use cargo build for Rust compilation"),
            make_bullet("Python is a great language"),
        ];
        let config = SearchConfig::default();
        let results = generator.search("cargo build", None, &bullets, &config);

        assert_eq!(results.len(), 2);
        // First result should be the cargo bullet (higher keyword match)
        assert!(
            results[0].bullet.content.contains("cargo"),
            "first result should be about cargo"
        );
        assert!(
            results[0].final_score > results[1].final_score,
            "cargo bullet should score higher"
        );
    }

    // -- search with semantic match -----------------------------------------

    #[test]
    fn test_search_with_semantic_match() {
        let generator = Generator::new(GeneratorConfig::default());
        // Use simple embeddings for testing
        let query_emb = vec![1.0, 0.0, 0.0];
        let bullets = vec![
            make_bullet_with_embedding("unrelated text", vec![1.0, 0.0, 0.0]), // identical vector
            make_bullet_with_embedding("also unrelated", vec![0.0, 1.0, 0.0]), // orthogonal
        ];
        let config = SearchConfig::default();
        let results = generator.search("anything", Some(&query_emb), &bullets, &config);

        assert_eq!(results.len(), 2);
        // First result should have higher semantic similarity
        assert!(
            results[0].scores.semantic_score > results[1].scores.semantic_score,
            "identical vector should have higher semantic score"
        );
    }

    // -- result ordering ----------------------------------------------------

    #[test]
    fn test_search_result_ordering() {
        let generator = Generator::new(GeneratorConfig::default());
        let bullets = vec![
            make_bullet("no match here"),
            make_bullet("cargo test is useful"),
            make_bullet("cargo build and cargo test together"),
        ];
        let config = SearchConfig::default();
        let results = generator.search("cargo test", None, &bullets, &config);

        // Results should be sorted by final_score descending
        for i in 1..results.len() {
            assert!(
                results[i - 1].final_score >= results[i].final_score,
                "results should be sorted descending"
            );
        }
    }

    // -- empty query --------------------------------------------------------

    #[test]
    fn test_search_empty_query() {
        let generator = Generator::new(GeneratorConfig::default());
        let bullets = vec![
            make_bullet_with_embedding("some content", vec![1.0, 0.0]),
            make_bullet("other content"),
        ];
        let config = SearchConfig::default();
        // Empty query: no keyword/fuzzy matches, may still have semantic matches
        let results = generator.search("", None, &bullets, &config);
        // All bullets should be returned (with low or zero scores)
        assert_eq!(results.len(), 2);
    }

    // -- min_score filtering ------------------------------------------------

    #[test]
    fn test_search_min_score_filtering() {
        let generator = Generator::new(GeneratorConfig::default());
        let bullets = vec![
            make_bullet("cargo build for Rust"),
            make_bullet("completely unrelated xyz"),
        ];
        let config = SearchConfig {
            limit: 10,
            min_score: 0.1,
            ..SearchConfig::default()
        };
        let results = generator.search("cargo", None, &bullets, &config);
        // Only the cargo bullet should pass the threshold
        assert!(
            results.len() <= 2,
            "some bullets should be filtered by min_score"
        );
        for r in &results {
            assert!(
                r.final_score >= 0.1,
                "all results should be >= min_score, got {}",
                r.final_score
            );
        }
    }

    // -- limit truncation ---------------------------------------------------

    #[test]
    fn test_search_limit_truncation() {
        let generator = Generator::new(GeneratorConfig::default());
        let bullets: Vec<BulletMetadata> = (0..20)
            .map(|i| make_bullet(&format!("cargo item number {i}")))
            .collect();
        let config = SearchConfig {
            limit: 5,
            min_score: 0.0,
            ..SearchConfig::default()
        };
        let results = generator.search("cargo", None, &bullets, &config);
        assert!(results.len() <= 5, "results should be truncated to limit=5");
    }

    // -- recency boost ------------------------------------------------------

    #[test]
    fn test_recency_boost_for_recent_bullets() {
        let generator = Generator::new(GeneratorConfig::default());
        let recent = make_bullet_with_age("cargo test recent", 0);
        let old = make_bullet_with_age("cargo test old", 30);
        let bullets = vec![recent, old];
        let config = SearchConfig::default();
        let results = generator.search("cargo test", None, &bullets, &config);

        assert_eq!(results.len(), 2);
        // Recent bullet should have a higher recency boost
        let recent_result = results
            .iter()
            .find(|r| r.bullet.content.contains("recent"))
            .unwrap();
        let old_result = results
            .iter()
            .find(|r| r.bullet.content.contains("old"))
            .unwrap();
        assert!(
            recent_result.scores.recency_boost > old_result.scores.recency_boost,
            "recent bullet should have higher recency boost: {} vs {}",
            recent_result.scores.recency_boost,
            old_result.scores.recency_boost
        );
    }

    // -- decay weight affects ordering --------------------------------------

    #[test]
    fn test_decay_weight_affects_ordering() {
        let generator = Generator::new(GeneratorConfig::default());
        let mut high_decay = make_bullet("cargo test high decay");
        high_decay.decay_weight = 1.0;
        let mut low_decay = make_bullet("cargo test low decay");
        low_decay.decay_weight = 0.1;
        let bullets = vec![low_decay, high_decay];
        let config = SearchConfig::default();
        let results = generator.search("cargo test", None, &bullets, &config);

        assert_eq!(results.len(), 2);
        assert!(
            results[0].bullet.content.contains("high decay"),
            "high decay bullet should rank first"
        );
    }

    // -- metadata match integration -----------------------------------------

    #[test]
    fn test_metadata_match_boosts_score() {
        let generator = Generator::new(GeneratorConfig::default());
        let with_meta = make_bullet_with_metadata(
            "some content about building",
            vec!["cargo".to_string()],
            vec!["rust".to_string()],
            vec!["build".to_string()],
        );
        let without_meta = make_bullet("some content about building");
        let bullets = vec![without_meta, with_meta];
        let config = SearchConfig::default();
        let results = generator.search("cargo rust build", None, &bullets, &config);

        assert_eq!(results.len(), 2);
        // Bullet with metadata should score higher
        let meta_result = results
            .iter()
            .find(|r| !r.bullet.related_tools.is_empty())
            .unwrap();
        let plain_result = results
            .iter()
            .find(|r| r.bullet.related_tools.is_empty())
            .unwrap();
        assert!(
            meta_result.final_score > plain_result.final_score,
            "metadata bullet should score higher: {} vs {}",
            meta_result.final_score,
            plain_result.final_score
        );
    }

    // -- tokenize -----------------------------------------------------------

    #[test]
    fn test_tokenize() {
        let generator = Generator::new(GeneratorConfig::default());
        let tokens = generator.tokenize("  Cargo  Build  ");
        assert_eq!(tokens, vec!["cargo", "build"]);
    }

    #[test]
    fn test_tokenize_empty() {
        let generator = Generator::new(GeneratorConfig::default());
        let tokens = generator.tokenize("");
        assert!(tokens.is_empty());
    }

    // -- max_results cap ----------------------------------------------------

    #[test]
    fn test_max_results_caps_limit() {
        let config = GeneratorConfig {
            max_results: 3,
            ..GeneratorConfig::default()
        };
        let generator = Generator::new(config);
        let bullets: Vec<BulletMetadata> = (0..10)
            .map(|i| make_bullet(&format!("cargo item {i}")))
            .collect();
        let search_config = SearchConfig {
            limit: 100,
            min_score: 0.0,
            ..SearchConfig::default()
        };
        let results = generator.search("cargo", None, &bullets, &search_config);
        assert!(
            results.len() <= 3,
            "max_results should cap the output to 3, got {}",
            results.len()
        );
    }

    // -- default configs ---------------------------------------------------

    #[test]
    fn test_generator_config_default() {
        let c = GeneratorConfig::default();
        assert!((c.keyword_weight - 0.6).abs() < f64::EPSILON);
        assert!((c.semantic_weight - 0.4).abs() < f64::EPSILON);
        assert_eq!(c.max_results, 20);
        assert!((c.recency_factor - 0.2).abs() < f64::EPSILON);
        assert!((c.recency_window - 7.0).abs() < f64::EPSILON);
        assert!((c.l1_bonus - 15.0).abs() < f64::EPSILON);
        assert!((c.l2_bonus - 10.0).abs() < f64::EPSILON);
        assert!((c.l3_bonus - 10.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_search_config_default() {
        let c = SearchConfig::default();
        assert_eq!(c.limit, 10);
        assert!((c.min_score).abs() < f64::EPSILON);
        assert!(c.token_budget.is_none());
        assert!(c.scope.is_none());
    }

    // -- degraded mode tests -----------------------------------------------

    #[test]
    fn test_search_full_mode() {
        let generator = Generator::new(GeneratorConfig::default());
        let query_emb = vec![1.0, 0.0, 0.0];
        let bullets = vec![make_bullet_with_embedding(
            "cargo build test",
            vec![1.0, 0.0, 0.0],
        )];
        let config = SearchConfig::default();
        let results = generator.search("cargo", Some(&query_emb), &bullets, &config);

        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].mode,
            SearchMode::Full,
            "with query_embedding should be Full mode"
        );
    }

    #[test]
    fn test_search_degraded_mode() {
        let generator = Generator::new(GeneratorConfig::default());
        let bullets = vec![make_bullet_with_embedding(
            "cargo build test",
            vec![1.0, 0.0, 0.0],
        )];
        let config = SearchConfig::default();
        // No query_embedding → Degraded mode
        let results = generator.search("cargo", None, &bullets, &config);

        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].mode,
            SearchMode::Degraded,
            "without query_embedding should be Degraded mode"
        );
        // In degraded mode, semantic_score should still be computed as 0.0
        // because query_embedding is None
        assert!(
            results[0].scores.semantic_score.abs() < f64::EPSILON,
            "semantic_score should be 0.0 in degraded mode, got {}",
            results[0].scores.semantic_score
        );
    }

    #[test]
    fn test_degraded_mode_keyword_only_weight() {
        let generator = Generator::new(GeneratorConfig::default());
        let bullets = vec![make_bullet("cargo build for Rust compilation")];
        let config = SearchConfig::default();
        let results = generator.search("cargo build", None, &bullets, &config);

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].mode, SearchMode::Degraded);

        // In degraded mode keyword_weight=1.0, so the score should be higher
        // than in full mode where keyword_weight=0.6
        let breakdown = &results[0].scores;
        let raw_keyword =
            breakdown.keyword_score + breakdown.fuzzy_score + breakdown.metadata_score;
        let gen_config = GeneratorConfig::default();
        let max_kw = (gen_config.l1_bonus + gen_config.l2_bonus + gen_config.l3_bonus).max(1.0);
        let norm_keyword = (raw_keyword / max_kw).min(1.0);

        // Degraded: keyword gets full weight (1.0). Clamp to [0,1] to match the
        // score-normalization invariant now enforced on final_score.
        let expected =
            (norm_keyword * 1.0 * breakdown.decay_weight * breakdown.recency_boost).min(1.0);
        assert!(
            (results[0].final_score - expected).abs() < 1e-6,
            "degraded mode should use keyword_weight=1.0, expected {expected}, got {}",
            results[0].final_score
        );
    }

    #[test]
    fn test_semantic_overrides_used_when_no_embedding() {
        // Bullets carry no embedding; the override map supplies L4 directly.
        // In Full mode (query_embedding present) the higher override must win.
        let generator = Generator::new(GeneratorConfig::default());
        let high = make_bullet("alpha");
        let low = make_bullet("beta");
        let mut overrides = HashMap::new();
        overrides.insert(high.id.to_string(), 0.9);
        overrides.insert(low.id.to_string(), 0.1);
        let bullets = vec![low.clone(), high.clone()];

        let query_emb = vec![1.0f32, 0.0, 0.0];
        let config = SearchConfig {
            semantic_overrides: Some(overrides),
            ..SearchConfig::default()
        };
        let results = generator.search("zzz", Some(&query_emb), &bullets, &config);
        assert_eq!(results.len(), 2);
        assert_eq!(
            results[0].bullet.id, high.id,
            "bullet with override 0.9 should outrank override 0.1"
        );
        assert!(
            (results[0].scores.semantic_score - 0.9).abs() < f64::EPSILON,
            "override value should be used as the semantic score"
        );
    }

    #[test]
    fn test_scored_bullet_has_mode() {
        let generator = Generator::new(GeneratorConfig::default());
        let query_emb = vec![1.0, 0.0];
        let bullets = vec![
            make_bullet("full mode bullet"),
            make_bullet("another bullet"),
        ];
        let config = SearchConfig::default();

        // Full mode
        let full_results =
            generator.search("full", Some(&query_emb), &bullets, &config);
        for r in &full_results {
            assert_eq!(r.mode, SearchMode::Full, "all results should be Full mode");
        }

        // Degraded mode
        let degraded_results = generator.search("full", None, &bullets, &config);
        for r in &degraded_results {
            assert_eq!(
                r.mode,
                SearchMode::Degraded,
                "all results should be Degraded mode"
            );
        }
    }

    // -- token budget integration ------------------------------------------

    #[test]
    fn test_search_with_token_budget() {
        let generator = Generator::new(GeneratorConfig::default());
        // Create 10 bullets, each with "cargo item N" content
        let bullets: Vec<BulletMetadata> = (0..10)
            .map(|i| make_bullet(&format!("cargo item number {i} with some extra text")))
            .collect();
        let config = SearchConfig {
            limit: 10,
            min_score: 0.0,
            token_budget: Some(budget::TokenBudget {
                max_tokens: 30, // small budget to force truncation
                max_results: 5,
            }),
            ..SearchConfig::default()
        };
        let results = generator.search("cargo", None, &bullets, &config);

        // Should be truncated by token budget (fewer than 10)
        assert!(
            results.len() <= 5,
            "token budget should limit results, got {}",
            results.len()
        );
        // token_count should be populated on all returned results
        for r in &results {
            assert!(
                r.token_count > 0,
                "token_count should be populated by budget"
            );
        }
        // At least one result should always be included
        assert!(
            !results.is_empty(),
            "at least one result should always be included"
        );
    }

    // -- scope filter integration ------------------------------------------

    #[test]
    fn test_search_with_scope_filter() {
        let generator = Generator::new(GeneratorConfig::default());

        let mut global_bullet = make_bullet("cargo global knowledge");
        global_bullet.scope = Scope::Global;

        let mut project_bullet = make_bullet("cargo project-specific tip");
        project_bullet.scope = Scope::Project("my-project".to_string());

        let mut other_project_bullet = make_bullet("cargo other-project tip");
        other_project_bullet.scope = Scope::Project("other-project".to_string());

        let mut team_bullet = make_bullet("cargo team knowledge");
        team_bullet.scope = Scope::Team("my-team".to_string());

        let bullets = vec![global_bullet, project_bullet, other_project_bullet, team_bullet];

        // Search with Project("my-project") scope
        let config = SearchConfig {
            scope: Some(Scope::Project("my-project".to_string())),
            ..SearchConfig::default()
        };
        let results = generator.search("cargo", None, &bullets, &config);

        // Should include: global + my-project. Should exclude: other-project, team
        assert_eq!(
            results.len(),
            2,
            "expected 2 results (global + matching project), got {}",
            results.len()
        );
        for r in &results {
            let is_global = r.bullet.scope == Scope::Global;
            let is_matching = r.bullet.scope == Scope::Project("my-project".to_string());
            assert!(
                is_global || is_matching,
                "unexpected scope in results: {:?}",
                r.bullet.scope
            );
        }
    }

    #[test]
    fn test_search_scope_boost_affects_score() {
        let generator = Generator::new(GeneratorConfig::default());

        // Keep both base scores well below saturation so the scope boost is
        // observable. final_score is now clamped to [0,1]; if the keyword base
        // already saturates (==1.0), the *1.5 scope multiplier would clamp back
        // to 1.0 and a stable sort would hide the ranking effect. A reduced
        // decay_weight leaves headroom for the boost to differentiate.
        let mut global_bullet = make_bullet("cargo build best practices");
        global_bullet.scope = Scope::Global;
        global_bullet.decay_weight = 0.3;

        let mut project_bullet = make_bullet("cargo build best practices");
        project_bullet.scope = Scope::Project("my-project".to_string());
        project_bullet.decay_weight = 0.3;

        let bullets = vec![global_bullet, project_bullet];

        // Search with Project("my-project") scope
        let config = SearchConfig {
            scope: Some(Scope::Project("my-project".to_string())),
            ..SearchConfig::default()
        };
        let results = generator.search("cargo build", None, &bullets, &config);

        assert_eq!(results.len(), 2);
        // The project-scoped bullet should rank higher due to scope boost
        assert_eq!(
            results[0].bullet.scope,
            Scope::Project("my-project".to_string()),
            "project-scoped bullet should rank first due to scope boost"
        );
        assert!(
            results[0].final_score > results[1].final_score,
            "project bullet should have higher score: {} vs {}",
            results[0].final_score,
            results[1].final_score
        );
        // Verify the scope_boost is applied
        assert!(
            (results[0].scores.scope_boost - 1.5).abs() < f64::EPSILON,
            "matching scope should have boost of 1.5, got {}",
            results[0].scores.scope_boost
        );
        assert!(
            (results[1].scores.scope_boost - 1.0).abs() < f64::EPSILON,
            "global scope should have boost of 1.0, got {}",
            results[1].scores.scope_boost
        );
    }

    // -----------------------------------------------------------------
    // STORY-R095 — provisional search tests
    // -----------------------------------------------------------------

    #[test]
    fn provisional_search_adds_inbox_hits() {
        use crate::reflector::inbox::{Inbox, InboxEntry};
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let inbox = Inbox::new(dir.path().join("inbox.jsonl"), 7 * 24 * 3600).unwrap();
        let entry = InboxEntry::new(
            "conv",
            0,
            "user",
            "how do I use git rebase interactively?",
            "use git rebase -i HEAD~N",
            false,
            None,
        );
        inbox.append(&entry).unwrap();

        let g = Generator::new(GeneratorConfig::default());
        let base_bullet = make_bullet("unrelated content here");
        let search_cfg = SearchConfig::default();
        let results = g.search_with_pending(
            "git rebase",
            None,
            &[base_bullet],
            &search_cfg,
            &inbox,
            0.5,
        );
        let provisional: Vec<_> = results
            .iter()
            .filter(|sb| {
                sb.bullet
                    .metadata
                    .get("provisional")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
            })
            .collect();
        assert_eq!(provisional.len(), 1);
        assert!(provisional[0].final_score > 0.0);
    }

    #[test]
    fn provisional_factor_applies() {
        use crate::reflector::inbox::{Inbox, InboxEntry};
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let inbox = Inbox::new(dir.path().join("inbox.jsonl"), 7 * 24 * 3600).unwrap();
        let entry = InboxEntry::new(
            "c",
            0,
            "user",
            "git rebase is hard",
            "not really",
            false,
            None,
        );
        inbox.append(&entry).unwrap();

        let g = Generator::new(GeneratorConfig::default());
        let search_cfg = SearchConfig::default();

        let full = g.search_with_pending(
            "git rebase",
            None,
            &[],
            &search_cfg,
            &inbox,
            1.0,
        );
        let half = g.search_with_pending(
            "git rebase",
            None,
            &[],
            &search_cfg,
            &inbox,
            0.5,
        );
        let f = full[0].final_score;
        let h = half[0].final_score;
        assert!((h * 2.0 - f).abs() < 1e-6, "expected halved score, full={f} half={h}");
    }
}

