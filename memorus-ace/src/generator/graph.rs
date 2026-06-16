//! Graph-aware retrieval expansion (STORY-R096).
//!
//! This module is the pure-compute counterpart of
//! `memorus-providers::edges::SqliteEdgeStore`: it consumes the seed
//! bullets returned by the base Generator pipeline plus a trait-typed
//! edge source, and produces 1-hop Adamic-Adar neighbor candidates.
//!
//! The `EdgeProvider` trait is deliberately tiny so the Generator stays
//! decoupled from the SQLite crate and from any particular provider —
//! tests inject an in-memory stub, production wires `SqliteEdgeStore`
//! through a thin adapter.

use std::collections::{HashMap, HashSet};

use super::{ScoredBullet, SearchMode};

// ---------------------------------------------------------------------------
// EdgeProvider trait
// ---------------------------------------------------------------------------

/// Minimal read-only view of a bullet-edge graph for expansion.
///
/// Implementations must return errors as empty vectors / zero rather
/// than panicking so transient backend failures degrade gracefully.
pub trait EdgeProvider {
    /// Every edge `(from_id → target, edge_type, weight)` leaving *from_id*.
    fn out_edges(&self, from_id: &str) -> Vec<(String, f64)>;
    /// Total number of incident edges for *bullet_id* (in + out).
    fn degree(&self, bullet_id: &str) -> u64;
}

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

/// Weighted Adamic-Adar term: `edge_weight / ln(degree + 2)`. Natural log.
pub fn adamic_adar_weight(edge_weight: f64, neighbor_degree: u64) -> f64 {
    let denom = (neighbor_degree as f64 + 2.0).ln();
    if denom <= 0.0 {
        0.0
    } else {
        edge_weight / denom
    }
}

/// Output of 1-hop expansion.
#[derive(Debug, Clone)]
pub struct GraphNeighbor {
    pub bullet_id: String,
    pub graph_score: f64,
}

// ---------------------------------------------------------------------------
// Expansion
// ---------------------------------------------------------------------------

/// Run 1-hop graph expansion over *seeds* using *provider*.
///
/// *seeds* are `(bullet_id, seed_score)` pairs (typically the top-K
/// ScoredBullet ids + final scores). Returns up to *k_expand* new
/// neighbors **plus** any seeds that accumulated graph_score > 0 (so
/// callers can re-rank existing results).
pub fn expand_neighbors<P: EdgeProvider>(
    seeds: &[(String, f64)],
    provider: &P,
    k_expand: usize,
    exclude_ids: &HashSet<String>,
) -> Vec<GraphNeighbor> {
    if k_expand == 0 && exclude_ids.is_empty() {
        return Vec::new();
    }
    let seed_ids: HashSet<String> = seeds.iter().map(|(id, _)| id.clone()).collect();
    let excluded_new: HashSet<&str> = seed_ids
        .iter()
        .map(|s| s.as_str())
        .chain(exclude_ids.iter().map(|s| s.as_str()))
        .collect();

    let mut accum: HashMap<String, f64> = HashMap::new();

    for (seed_id, seed_score) in seeds {
        let out = provider.out_edges(seed_id);
        for (n_id, edge_weight) in out {
            if n_id == *seed_id {
                continue; // defensive: skip self-loops
            }
            let degree = provider.degree(&n_id);
            let term = seed_score * adamic_adar_weight(edge_weight, degree);
            if term <= 0.0 {
                continue;
            }
            *accum.entry(n_id).or_insert(0.0) += term;
        }
    }

    if accum.is_empty() {
        return Vec::new();
    }

    // Split seed hits (kept always) from new hits (k_expand-capped).
    let mut seed_hits: Vec<(String, f64)> = Vec::new();
    let mut new_hits: Vec<(String, f64)> = Vec::new();
    for (id, score) in accum {
        if excluded_new.contains(id.as_str()) {
            seed_hits.push((id, score));
        } else {
            new_hits.push((id, score));
        }
    }
    new_hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    new_hits.truncate(k_expand);

    let mut combined = seed_hits;
    combined.extend(new_hits);
    combined.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    combined
        .into_iter()
        .map(|(bullet_id, graph_score)| GraphNeighbor {
            bullet_id,
            graph_score,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Score merge
// ---------------------------------------------------------------------------

/// Apply `final_score += graph_score_weight * graph_score` for every
/// neighbor in *neighbors* that is present in *results*.
///
/// Returns a re-sorted new `Vec<ScoredBullet>`. Original *results* is
/// not mutated.
///
/// Note: new *neighbors* (bullets not already in *results*) cannot be
/// lifted here because we don't have their BulletMetadata. The caller
/// (`Generator`) bolts new-neighbor bullets on using a lookup dict.
pub fn apply_graph_scores(
    results: &[ScoredBullet],
    neighbors: &[GraphNeighbor],
    graph_score_weight: f64,
) -> Vec<ScoredBullet> {
    if graph_score_weight <= 0.0 || neighbors.is_empty() {
        return results.to_vec();
    }
    let boosts: HashMap<&str, f64> = neighbors
        .iter()
        .map(|n| (n.bullet_id.as_str(), graph_score_weight * n.graph_score))
        .collect();

    let mut out: Vec<ScoredBullet> = results.to_vec();
    for sb in out.iter_mut() {
        let id = sb.bullet.id.to_string();
        if let Some(boost) = boosts.get(id.as_str()) {
            // Keep the score within the documented [0,1] invariant after the
            // graph-neighbour boost is added.
            sb.final_score = (sb.final_score + boost).clamp(0.0, 1.0);
        }
    }
    out.sort_by(|a, b| {
        b.final_score
            .partial_cmp(&a.final_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

/// Build a [`ScoredBullet`] stub for a *new* neighbor pulled in by graph
/// expansion. The caller must supply the underlying `BulletMetadata`.
pub fn scored_bullet_for_new_neighbor(
    bullet: memorus_core::models::bullet::BulletMetadata,
    graph_score: f64,
    graph_score_weight: f64,
    mode: SearchMode,
) -> ScoredBullet {
    use super::{derivability, freshness, scorer::ScoreBreakdown, verification};

    let scores = ScoreBreakdown {
        keyword_score: 0.0,
        fuzzy_score: 0.0,
        metadata_score: 0.0,
        semantic_score: 0.0,
        decay_weight: bullet.decay_weight,
        recency_boost: 1.0,
        scope_boost: 1.0,
    };
    let final_score = graph_score_weight * graph_score;
    let _ = derivability::compute_derivability(&bullet.content);
    ScoredBullet {
        verification_hints: verification::generate_hints(&bullet.content),
        freshness: freshness::compute_freshness(&bullet),
        bullet,
        final_score,
        scores,
        mode,
        token_count: 0,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// In-memory EdgeProvider stub for tests.
    struct InMemoryEdges {
        out: HashMap<String, Vec<(String, f64)>>,
        deg: HashMap<String, u64>,
    }

    impl InMemoryEdges {
        fn new() -> Self {
            Self {
                out: HashMap::new(),
                deg: HashMap::new(),
            }
        }

        fn add_edge(&mut self, from: &str, to: &str, weight: f64) {
            self.out
                .entry(from.to_string())
                .or_default()
                .push((to.to_string(), weight));
            *self.deg.entry(from.to_string()).or_insert(0) += 1;
            *self.deg.entry(to.to_string()).or_insert(0) += 1;
        }
    }

    impl EdgeProvider for InMemoryEdges {
        fn out_edges(&self, from_id: &str) -> Vec<(String, f64)> {
            self.out.get(from_id).cloned().unwrap_or_default()
        }

        fn degree(&self, bullet_id: &str) -> u64 {
            self.deg.get(bullet_id).copied().unwrap_or(0)
        }
    }

    #[test]
    fn empty_seeds_returns_empty() {
        let edges = InMemoryEdges::new();
        let out = expand_neighbors(&[], &edges, 5, &HashSet::new());
        assert!(out.is_empty());
    }

    #[test]
    fn isolated_seed_returns_empty() {
        let edges = InMemoryEdges::new();
        let out = expand_neighbors(
            &[("a".to_string(), 1.0)],
            &edges,
            5,
            &HashSet::new(),
        );
        assert!(out.is_empty());
    }

    #[test]
    fn adamic_adar_prefers_low_degree_neighbor() {
        let mut edges = InMemoryEdges::new();
        edges.add_edge("a", "low", 1.0);
        edges.add_edge("a", "high", 1.0);
        for i in 0..10 {
            edges.add_edge(&format!("x{i}"), "high", 0.1);
        }

        let out = expand_neighbors(
            &[("a".to_string(), 1.0)],
            &edges,
            5,
            &HashSet::new(),
        );
        let scores: HashMap<String, f64> =
            out.iter().map(|n| (n.bullet_id.clone(), n.graph_score)).collect();
        assert!(scores["low"] > scores["high"]);

        // degree(low) = 1 (a→low), degree(high) = 1 + 10 = 11.
        let expected_low = 1.0 * 1.0 / (1f64 + 2.0).ln();
        let expected_high = 1.0 * 1.0 / (11f64 + 2.0).ln();
        assert!((scores["low"] - expected_low).abs() < 1e-9);
        assert!((scores["high"] - expected_high).abs() < 1e-9);
    }

    #[test]
    fn k_expand_caps_new_neighbors() {
        let mut edges = InMemoryEdges::new();
        for i in 0..10 {
            edges.add_edge("a", &format!("n{i}"), 1.0);
        }
        let out = expand_neighbors(
            &[("a".to_string(), 1.0)],
            &edges,
            3,
            &HashSet::new(),
        );
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn exclude_ids_keeps_seeds_reranked_but_bypasses_k_cap() {
        let mut edges = InMemoryEdges::new();
        edges.add_edge("a", "b", 1.0);
        edges.add_edge("a", "c", 1.0);
        edges.add_edge("a", "d", 1.0);
        let excluded: HashSet<String> =
            ["b".to_string(), "c".to_string()].into_iter().collect();
        let out = expand_neighbors(
            &[("a".to_string(), 1.0)],
            &edges,
            1, // only 1 NEW neighbor allowed
            &excluded,
        );
        let ids: HashSet<String> = out.iter().map(|n| n.bullet_id.clone()).collect();
        // b + c present (excluded = already-in-top), plus 1 new (d).
        assert!(ids.contains("b"));
        assert!(ids.contains("c"));
        assert!(ids.contains("d"));
        assert_eq!(ids.len(), 3);
    }

    #[test]
    fn apply_graph_scores_boosts_existing() {
        use memorus_core::models::bullet::BulletMetadata;

        let mut bullet = BulletMetadata::default();
        bullet.content = "x".into();
        let id = bullet.id.to_string();
        // Base 0.5 so the boosted result stays inside the clamped [0,1] range
        // and the additive boost is observable (0.5 + 0.3*0.5 = 0.65).
        let sb = super::super::tests_helpers::make_scored(bullet, 0.5);

        let neighbors = vec![GraphNeighbor {
            bullet_id: id.clone(),
            graph_score: 0.5,
        }];
        let out = apply_graph_scores(&[sb], &neighbors, 0.3);
        assert_eq!(out.len(), 1);
        // 0.5 + 0.3 * 0.5 = 0.65
        assert!((out[0].final_score - 0.65).abs() < 1e-9);
    }

    #[test]
    fn apply_graph_scores_weight_zero_passes_through() {
        use memorus_core::models::bullet::BulletMetadata;

        let mut bullet = BulletMetadata::default();
        bullet.content = "x".into();
        let sb = super::super::tests_helpers::make_scored(bullet, 1.0);
        let neighbors = vec![GraphNeighbor {
            bullet_id: sb.bullet.id.to_string(),
            graph_score: 10.0,
        }];
        let out = apply_graph_scores(&[sb.clone()], &neighbors, 0.0);
        assert!((out[0].final_score - 1.0).abs() < 1e-9);
    }
}
