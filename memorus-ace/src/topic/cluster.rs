//! Similarity graph + deterministic Louvain community detection.
//!
//! Mirrors `memorus/core/engines/topic/clusterer.py`. The Louvain path
//! is a single-phase modularity optimisation — identical to the Python
//! side so the same adjacency produces the same partition in both
//! languages (given a deterministic node order).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use tracing::warn;

/// Minimal view of a bullet required for clustering.
#[derive(Debug, Clone, Default)]
pub struct BulletNode {
    pub bullet_id: String,
    pub content: String,
    pub decay_weight: f64,
    pub archived: bool,
    /// Optional embedding used by the cosine-similarity fallback path.
    pub embedding: Option<Vec<f32>>,
}

impl BulletNode {
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            bullet_id: id.into(),
            content: String::new(),
            decay_weight: 1.0,
            archived: false,
            embedding: None,
        }
    }
}

/// A Louvain community that survived the min-size filter.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Cluster {
    pub bullet_ids: Vec<String>,
    pub internal_edge_weight: f64,
}

// ---------------------------------------------------------------------------
// Trait abstracting the R096 edge store — decouples the clusterer from the
// providers crate so consumers can plug in their own adjacency source.
// ---------------------------------------------------------------------------

/// Undirected, weighted adjacency source (typically R096's
/// `SqliteEdgeStore`). Implementations must return weights in `[0, 1]`.
pub trait EdgeAdjacency {
    /// Out-edges from *from_id* as `(to_id, weight)` pairs. Self-loops are
    /// filtered by callers; implementations should return **all** stored
    /// edges regardless of type (the caller sums weights across types).
    fn out_edges(&self, from_id: &str) -> Vec<(String, f64)>;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Cosine similarity clamped to `[0, 1]` — negatives pulled to zero.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let n = a.len().min(b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na <= 0.0 || nb <= 0.0 {
        return 0.0;
    }
    let sim = dot / (na.sqrt() * nb.sqrt());
    sim.clamp(0.0, 1.0)
}

/// Build undirected adjacency from any `EdgeAdjacency` source.
pub fn build_adjacency_from_edges<E: EdgeAdjacency + ?Sized>(
    nodes: &[BulletNode],
    edge_store: &E,
    threshold: f64,
) -> BTreeMap<String, BTreeMap<String, f64>> {
    let id_set: HashSet<&str> = nodes.iter().map(|n| n.bullet_id.as_str()).collect();
    let mut raw: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    for n in nodes {
        raw.insert(n.bullet_id.clone(), BTreeMap::new());
    }
    for node in nodes {
        for (to_id, w) in edge_store.out_edges(&node.bullet_id) {
            if to_id == node.bullet_id {
                continue;
            }
            if !id_set.contains(to_id.as_str()) {
                continue;
            }
            if w <= threshold {
                continue;
            }
            let entry = raw.entry(node.bullet_id.clone()).or_default();
            let current = entry.get(&to_id).copied().unwrap_or(0.0);
            entry.insert(to_id, (current + w).min(1.0));
        }
    }
    // Symmetrise: take max(a→b, b→a).
    let snapshot = raw.clone();
    for (u, nbrs) in snapshot.iter() {
        for (v, w) in nbrs.iter() {
            let reverse = snapshot
                .get(v)
                .and_then(|m| m.get(u).copied())
                .unwrap_or(0.0);
            let sym = w.max(reverse);
            raw.entry(u.clone()).or_default().insert(v.clone(), sym);
            raw.entry(v.clone()).or_default().insert(u.clone(), sym);
        }
    }
    raw
}

/// Fallback path: pairwise cosine similarity over embeddings.
pub fn build_adjacency_from_embeddings(
    nodes: &[BulletNode],
    threshold: f64,
) -> BTreeMap<String, BTreeMap<String, f64>> {
    let mut adj: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    for n in nodes {
        adj.insert(n.bullet_id.clone(), BTreeMap::new());
    }
    let with_emb: Vec<&BulletNode> =
        nodes.iter().filter(|n| n.embedding.is_some()).collect();
    for i in 0..with_emb.len() {
        let a = with_emb[i];
        let a_emb = a.embedding.as_deref().unwrap();
        for b in with_emb.iter().skip(i + 1) {
            let b_emb = b.embedding.as_deref().unwrap();
            let sim = cosine_similarity(a_emb, b_emb);
            if sim <= threshold {
                continue;
            }
            adj.entry(a.bullet_id.clone())
                .or_default()
                .insert(b.bullet_id.clone(), sim);
            adj.entry(b.bullet_id.clone())
                .or_default()
                .insert(a.bullet_id.clone(), sim);
        }
    }
    adj
}

// ---------------------------------------------------------------------------
// Louvain — deterministic single-phase modularity optimisation.
// ---------------------------------------------------------------------------

/// Run Louvain on an undirected weighted graph; returns sorted clusters.
///
/// Nodes are iterated in sorted-id order, ties broken by sorted community
/// id — giving a stable partition across runs (and matching the Python
/// implementation given identical adjacency input).
pub fn louvain_communities(
    adj: &BTreeMap<String, BTreeMap<String, f64>>,
) -> Vec<Vec<String>> {
    louvain_with_params(adj, 20, 1.0e-7)
}

fn louvain_with_params(
    adj: &BTreeMap<String, BTreeMap<String, f64>>,
    max_passes: usize,
    tolerance: f64,
) -> Vec<Vec<String>> {
    if adj.is_empty() {
        return Vec::new();
    }
    // Canonical node order — BTreeMap iteration is sorted by key.
    let nodes: Vec<String> = adj.keys().cloned().collect();
    let node_set: HashSet<&str> = nodes.iter().map(|s| s.as_str()).collect();

    // Safe adjacency: only retain edges whose endpoints are in our node set.
    let mut safe_adj: HashMap<String, HashMap<String, f64>> = HashMap::new();
    for n in &nodes {
        let mut m: HashMap<String, f64> = HashMap::new();
        if let Some(nbrs) = adj.get(n) {
            for (k, v) in nbrs {
                if k != n && node_set.contains(k.as_str()) {
                    m.insert(k.clone(), *v);
                }
            }
        }
        safe_adj.insert(n.clone(), m);
    }

    let degree: HashMap<String, f64> = nodes
        .iter()
        .map(|n| (n.clone(), safe_adj[n].values().sum::<f64>()))
        .collect();
    let m2: f64 = degree.values().sum();
    if m2 <= 0.0 {
        // No edges — every node is its own singleton cluster.
        return nodes.into_iter().map(|n| vec![n]).collect();
    }

    // Initial partition — one community per node, cid = sorted index.
    let mut comm_id_of: HashMap<String, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), i))
        .collect();
    let mut members_of: HashMap<usize, BTreeSet<String>> = HashMap::new();
    let mut community_weight: HashMap<usize, f64> = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        let mut s = BTreeSet::new();
        s.insert(n.clone());
        members_of.insert(i, s);
        community_weight.insert(i, degree[n]);
    }

    for _pass in 0..max_passes {
        let mut moved = false;
        for n in &nodes {
            let current_cid = comm_id_of[n];
            let k_i = degree[n];
            // Candidate communities = own + every neighbour's.
            let mut candidates: BTreeMap<usize, f64> = BTreeMap::new();
            for (nbr, w) in &safe_adj[n] {
                let cid = comm_id_of[nbr];
                *candidates.entry(cid).or_insert(0.0) += w;
            }
            candidates.entry(current_cid).or_insert(0.0);

            let mut best_cid = current_cid;
            let mut best_gain = 0.0_f64;
            for (cid, k_i_in) in &candidates {
                let mut sigma_tot = *community_weight.get(cid).unwrap_or(&0.0);
                if comm_id_of[n] == *cid {
                    sigma_tot -= k_i;
                }
                let gain = (k_i_in / m2) - (sigma_tot * k_i) / (m2 * m2);
                if gain > best_gain + tolerance {
                    best_gain = gain;
                    best_cid = *cid;
                }
            }

            if best_cid != current_cid {
                moved = true;
                if let Some(set) = members_of.get_mut(&current_cid) {
                    set.remove(n);
                    if set.is_empty() {
                        members_of.remove(&current_cid);
                        community_weight.remove(&current_cid);
                    }
                }
                if let Some(weight) = community_weight.get_mut(&current_cid) {
                    *weight -= k_i;
                }
                members_of
                    .entry(best_cid)
                    .or_default()
                    .insert(n.clone());
                *community_weight.entry(best_cid).or_insert(0.0) += k_i;
                comm_id_of.insert(n.clone(), best_cid);
            }
        }
        if !moved {
            break;
        }
    }

    let mut clusters: Vec<Vec<String>> = members_of
        .into_values()
        .map(|set| set.into_iter().collect())
        .collect();
    // Sort: size desc, then first member asc (mirror Python).
    clusters.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));
    clusters
}

// ---------------------------------------------------------------------------
// TopicClusterer facade
// ---------------------------------------------------------------------------

/// Wraps graph-build + Louvain + min-size filter into one callable.
pub struct TopicClusterer<'a, E: EdgeAdjacency + ?Sized> {
    min_cluster_size: usize,
    threshold: f64,
    edge_store: Option<&'a E>,
}

impl<'a> TopicClusterer<'a, NoEdges> {
    /// Build a clusterer that falls back to embeddings (no edge store).
    pub fn embedding_only(min_cluster_size: usize, threshold: f64) -> Self {
        Self {
            min_cluster_size: min_cluster_size.max(1),
            threshold,
            edge_store: None,
        }
    }
}

impl<'a, E: EdgeAdjacency + ?Sized> TopicClusterer<'a, E> {
    pub fn with_edges(min_cluster_size: usize, threshold: f64, edges: &'a E) -> Self {
        Self {
            min_cluster_size: min_cluster_size.max(1),
            threshold,
            edge_store: Some(edges),
        }
    }

    pub fn cluster(&self, bullets: &[BulletNode]) -> Vec<Cluster> {
        let active: Vec<BulletNode> = bullets
            .iter()
            .filter(|b| !b.archived && b.decay_weight > 0.1)
            .cloned()
            .collect();
        if active.is_empty() {
            return Vec::new();
        }

        let mut adj = if let Some(store) = self.edge_store {
            let via_edges = build_adjacency_from_edges(&active, store, 0.0);
            if via_edges.values().any(|m| !m.is_empty()) {
                via_edges
            } else {
                build_adjacency_from_embeddings(&active, self.threshold)
            }
        } else {
            build_adjacency_from_embeddings(&active, self.threshold)
        };

        if adj.is_empty() {
            return Vec::new();
        }

        // Ensure every node appears so isolated nodes survive into Louvain.
        for n in &active {
            adj.entry(n.bullet_id.clone()).or_default();
        }

        let communities = louvain_communities(&adj);

        let mut clusters = Vec::new();
        for ids in communities {
            if ids.len() < self.min_cluster_size {
                continue;
            }
            let mut internal = 0.0;
            for i in 0..ids.len() {
                for j in (i + 1)..ids.len() {
                    internal += adj
                        .get(&ids[i])
                        .and_then(|m| m.get(&ids[j]))
                        .copied()
                        .unwrap_or(0.0);
                }
            }
            clusters.push(Cluster {
                bullet_ids: ids,
                internal_edge_weight: internal,
            });
        }
        clusters
    }
}

/// Zero-sized `EdgeAdjacency` placeholder used by
/// [`TopicClusterer::embedding_only`]. Never called at runtime.
pub struct NoEdges;

impl EdgeAdjacency for NoEdges {
    fn out_edges(&self, _from_id: &str) -> Vec<(String, f64)> {
        warn!("NoEdges::out_edges should never be called — use TopicClusterer::with_edges");
        Vec::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(id: &str, emb: Vec<f32>) -> BulletNode {
        BulletNode {
            bullet_id: id.to_string(),
            content: id.to_string(),
            decay_weight: 1.0,
            archived: false,
            embedding: Some(emb),
        }
    }

    #[test]
    fn cosine_basic() {
        assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-9);
        assert_eq!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]), 0.0);
        assert_eq!(cosine_similarity(&[], &[1.0]), 0.0);
        // negative clamped
        assert_eq!(cosine_similarity(&[1.0, 0.0], &[-1.0, 0.0]), 0.0);
    }

    #[test]
    fn louvain_empty_graph() {
        let adj: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        assert!(louvain_communities(&adj).is_empty());
    }

    #[test]
    fn louvain_singleton_graph() {
        let mut adj: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        adj.insert("a".into(), BTreeMap::new());
        adj.insert("b".into(), BTreeMap::new());
        adj.insert("c".into(), BTreeMap::new());
        let c = louvain_communities(&adj);
        // Three disconnected singletons.
        assert_eq!(c.len(), 3);
        for cluster in &c {
            assert_eq!(cluster.len(), 1);
        }
    }

    #[test]
    fn louvain_two_cliques() {
        let mut adj: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        let edges = [
            ("a", "b", 1.0),
            ("a", "c", 1.0),
            ("b", "c", 1.0),
            ("c", "d", 0.1),
            ("d", "e", 1.0),
            ("d", "f", 1.0),
            ("e", "f", 1.0),
        ];
        for (u, v, w) in edges {
            adj.entry(u.into()).or_default().insert(v.into(), w);
            adj.entry(v.into()).or_default().insert(u.into(), w);
        }
        let clusters = louvain_communities(&adj);
        let sizes: Vec<usize> = clusters.iter().map(|c| c.len()).collect();
        assert_eq!(sizes, vec![3, 3]);
    }

    #[test]
    fn louvain_is_deterministic() {
        let mut adj: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        for (u, v) in [("n1", "n2"), ("n1", "n3"), ("n2", "n3")] {
            adj.entry(u.into()).or_default().insert(v.into(), 1.0);
            adj.entry(v.into()).or_default().insert(u.into(), 1.0);
        }
        let a = louvain_communities(&adj);
        let b = louvain_communities(&adj);
        assert_eq!(a, b);
    }

    #[test]
    fn embedding_adjacency_threshold_applied() {
        let nodes = vec![
            mk("a", vec![1.0, 0.0]),
            mk("b", vec![0.95, 0.1]),
            mk("c", vec![0.0, 1.0]),
        ];
        let adj = build_adjacency_from_embeddings(&nodes, 0.6);
        assert!(adj.get("a").unwrap().contains_key("b"));
        assert!(!adj.get("a").unwrap().contains_key("c"));
    }

    #[test]
    fn clusterer_min_size_filter() {
        let clusterer = TopicClusterer::<NoEdges>::embedding_only(3, 0.1);
        let nodes = vec![mk("a", vec![1.0, 0.0]), mk("b", vec![1.0, 0.0])];
        let clusters = clusterer.cluster(&nodes);
        assert!(clusters.is_empty());
    }

    #[test]
    fn clusterer_detects_group() {
        let clusterer = TopicClusterer::<NoEdges>::embedding_only(3, 0.1);
        let nodes: Vec<BulletNode> = (0..5)
            .map(|i| mk(&format!("b{i}"), vec![1.0, 0.0]))
            .collect();
        let clusters = clusterer.cluster(&nodes);
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0].bullet_ids.len(), 5);
    }

    struct MockEdges(BTreeMap<String, Vec<(String, f64)>>);
    impl EdgeAdjacency for MockEdges {
        fn out_edges(&self, from_id: &str) -> Vec<(String, f64)> {
            self.0.get(from_id).cloned().unwrap_or_default()
        }
    }

    #[test]
    fn clusterer_uses_edge_store() {
        let mut edges: BTreeMap<String, Vec<(String, f64)>> = BTreeMap::new();
        edges.insert("x1".into(), vec![("x2".into(), 0.9), ("x3".into(), 0.9)]);
        edges.insert("x2".into(), vec![("x1".into(), 0.9), ("x3".into(), 0.9)]);
        edges.insert("x3".into(), vec![("x1".into(), 0.9), ("x2".into(), 0.9)]);
        let mock = MockEdges(edges);
        let nodes: Vec<BulletNode> = ["x1", "x2", "x3"]
            .iter()
            .map(|id| BulletNode {
                bullet_id: (*id).to_string(),
                decay_weight: 1.0,
                ..BulletNode::default()
            })
            .collect();
        let clusterer = TopicClusterer::with_edges(3, 0.1, &mock);
        let clusters = clusterer.cluster(&nodes);
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0].bullet_ids.len(), 3);
    }
}
