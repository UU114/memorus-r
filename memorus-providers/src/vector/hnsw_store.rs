//! HNSW (Hierarchical Navigable Small World) vector store — pure Rust implementation.
//!
//! Multi-layer graph structure for approximate nearest neighbor search.
//! - Lazy rebuild: pending inserts are accumulated, index is rebuilt on search
//! - Configurable ef_construction and ef_search via config.extra
//! - Cosine similarity as default distance metric
//! - FilterExpression evaluated as post-filter
//! - Optional persistence via bincode serialization

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::RwLock;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::{debug, warn};
use uuid::Uuid;

use memorus_core::config::VectorStoreConfig;
use memorus_core::error::{MemoryError, Result};
use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::traits::vector_store::{
    CollectionInfo, Payload, VectorRecord, VectorSearchResult, VectorStore,
};

// ---------------------------------------------------------------------------
// HNSW algorithm parameters
// ---------------------------------------------------------------------------

const DEFAULT_EF_CONSTRUCTION: usize = 128;
const DEFAULT_EF_SEARCH: usize = 64;
const DEFAULT_M: usize = 16;
/// Computed at runtime: 1/ln(M) where M=16 => ~0.3607
fn default_ml() -> f64 {
    1.0 / (16.0_f64).ln()
}

// ---------------------------------------------------------------------------
// Internal data structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredVector {
    id: String,
    vector: Vec<f32>,
    payload: Payload,
}

/// A node in the HNSW graph. Each node exists on layers [0..max_layer].
#[derive(Debug, Clone, Serialize, Deserialize)]
struct HnswNode {
    /// Index into the vectors array
    vec_idx: usize,
    /// Neighbors per layer: layer -> list of (vec_idx)
    neighbors: Vec<Vec<usize>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HnswGraph {
    nodes: Vec<HnswNode>,
    entry_point: Option<usize>,
    max_layer: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Collection {
    dimension: usize,
    vectors: Vec<StoredVector>,
    graph: Option<HnswGraph>,
    /// True if vectors have been added/removed since last graph build
    dirty: bool,
    /// Parameters
    ef_construction: usize,
    ef_search: usize,
    m: usize,
}

impl Collection {
    fn new(dimension: usize, ef_construction: usize, ef_search: usize, m: usize) -> Self {
        Self {
            dimension,
            vectors: Vec::new(),
            graph: None,
            dirty: false,
            ef_construction,
            ef_search,
            m,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct StoreState {
    collections: HashMap<String, Collection>,
}

// ---------------------------------------------------------------------------
// Public struct
// ---------------------------------------------------------------------------

pub struct HnswVectorStore {
    state: RwLock<StoreState>,
    persist_path: Option<PathBuf>,
    ef_construction: usize,
    ef_search: usize,
    m: usize,
}

impl HnswVectorStore {
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let ef_construction = config
            .extra
            .get("ef_construction")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_EF_CONSTRUCTION);
        let ef_search = config
            .extra
            .get("ef_search")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_EF_SEARCH);
        let m = config
            .extra
            .get("m")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_M);

        let persist_path = config.path.as_ref().map(PathBuf::from);

        let state = if let Some(ref path) = persist_path {
            Self::load_from_file(path).unwrap_or_else(|_| StoreState {
                collections: HashMap::new(),
            })
        } else {
            StoreState {
                collections: HashMap::new(),
            }
        };

        debug!(
            ef_construction,
            ef_search,
            m,
            path = ?persist_path,
            "HnswVectorStore initialized"
        );

        Ok(Self {
            state: RwLock::new(state),
            persist_path,
            ef_construction,
            ef_search,
            m,
        })
    }

    fn load_from_file(path: &PathBuf) -> Result<StoreState> {
        let data = std::fs::read(path).map_err(|e| MemoryError::StorageError {
            message: format!("Failed to read HNSW store file: {e}"),
            source: Box::new(e),
        })?;
        bincode::deserialize(&data).map_err(|e| MemoryError::StorageError {
            message: format!("Failed to deserialize HNSW store: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })
    }

    fn persist(&self) -> Result<()> {
        if let Some(ref path) = self.persist_path {
            let state = self.state.read().map_err(|e| MemoryError::StorageError {
                message: format!("Lock poisoned: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;
            let data =
                bincode::serialize(&*state).map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to serialize HNSW store: {e}"),
                    source: Box::new(std::io::Error::other(e.to_string())),
                })?;
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to create directory: {e}"),
                    source: Box::new(e),
                })?;
            }
            std::fs::write(path, data).map_err(|e| MemoryError::StorageError {
                message: format!("Failed to write HNSW store file: {e}"),
                source: Box::new(e),
            })?;
        }
        Ok(())
    }

    /// Build HNSW graph for the collection.
    fn build_graph(col: &mut Collection) {
        let n = col.vectors.len();
        if n == 0 {
            col.graph = None;
            col.dirty = false;
            return;
        }

        let m = col.m;
        let ef_construction = col.ef_construction;
        let ml = default_ml();

        // Assign layers to each node
        let mut rng_state: u64 = 42; // Simple deterministic PRNG for layer assignment
        let layers: Vec<usize> = (0..n)
            .map(|_| {
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let r = (rng_state >> 33) as f64 / (u32::MAX as f64);
                (-r.ln() * ml) as usize
            })
            .collect();

        let max_layer = layers.iter().copied().max().unwrap_or(0);

        // Initialize nodes
        let mut nodes: Vec<HnswNode> = layers
            .iter()
            .enumerate()
            .map(|(i, &layer)| HnswNode {
                vec_idx: i,
                neighbors: vec![Vec::new(); layer + 1],
            })
            .collect();

        // Build graph layer by layer
        let vectors = &col.vectors;
        let mut entry_point = 0;

        for idx in 1..n {
            let node_layer = layers[idx];

            // Greedy search from entry point to find nearest neighbor at highest layer
            let mut current = entry_point;

            // Traverse from top layer down to node_layer + 1
            let start_layer = if max_layer > node_layer {
                max_layer
            } else {
                node_layer
            };

            for layer in (node_layer + 1..=start_layer).rev() {
                // Greedy walk at this layer
                loop {
                    let mut improved = false;
                    let current_sim =
                        cosine_similarity(&vectors[idx].vector, &vectors[current].vector);
                    if layer < nodes[current].neighbors.len() {
                        for &neighbor in &nodes[current].neighbors[layer] {
                            let neighbor_sim = cosine_similarity(
                                &vectors[idx].vector,
                                &vectors[neighbor].vector,
                            );
                            if neighbor_sim > current_sim {
                                current = neighbor;
                                improved = true;
                                break;
                            }
                        }
                    }
                    if !improved {
                        break;
                    }
                }
            }

            // For layers [0..node_layer], find ef_construction nearest neighbors
            // and connect bidirectionally
            for layer in 0..=node_layer.min(start_layer) {
                let candidates = search_layer(
                    vectors,
                    &nodes,
                    &vectors[idx].vector,
                    current,
                    ef_construction,
                    layer,
                );

                // Select top M neighbors
                let max_neighbors = if layer == 0 { m * 2 } else { m };
                let selected: Vec<usize> = candidates
                    .into_iter()
                    .take(max_neighbors)
                    .map(|(node_idx, _)| node_idx)
                    .collect();

                // Connect idx -> selected
                if layer < nodes[idx].neighbors.len() {
                    nodes[idx].neighbors[layer] = selected.clone();
                }

                // Connect selected -> idx (bidirectional)
                for &sel in &selected {
                    if layer < nodes[sel].neighbors.len() {
                        nodes[sel].neighbors[layer].push(idx);
                        // Prune if too many neighbors
                        if nodes[sel].neighbors[layer].len() > max_neighbors {
                            // Keep only the closest
                            let sel_vec = &vectors[sel].vector;
                            nodes[sel].neighbors[layer].sort_by(|&a, &b| {
                                let sa = cosine_similarity(sel_vec, &vectors[a].vector);
                                let sb = cosine_similarity(sel_vec, &vectors[b].vector);
                                sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            nodes[sel].neighbors[layer].truncate(max_neighbors);
                        }
                    }
                }

                // Update entry point to search from for next layer
                if !selected.is_empty() {
                    current = selected[0];
                }
            }

            // Update global entry point if this node has a higher layer
            if node_layer > layers[entry_point] {
                entry_point = idx;
            }
        }

        col.graph = Some(HnswGraph {
            nodes,
            entry_point: Some(entry_point),
            max_layer,
        });
        col.dirty = false;
        debug!(n, max_layer, m, "HNSW graph built");
    }
}

/// Search a single layer for ef nearest neighbors starting from entry_node.
fn search_layer(
    vectors: &[StoredVector],
    nodes: &[HnswNode],
    query: &[f32],
    entry_node: usize,
    ef: usize,
    layer: usize,
) -> Vec<(usize, f32)> {
    use std::collections::{BinaryHeap, HashSet};

    // Min-heap candidate (negative score for min-heap behavior)
    #[derive(PartialEq)]
    struct Candidate {
        score: f32,
        idx: usize,
    }
    impl Eq for Candidate {}
    impl PartialOrd for Candidate {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Candidate {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            // Reversed for max-heap behavior (highest score first)
            self.score
                .partial_cmp(&other.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .reverse()
        }
    }

    let entry_sim = cosine_similarity(query, &vectors[entry_node].vector);
    let mut visited = HashSet::new();
    visited.insert(entry_node);

    // candidates: nodes to explore (sorted by worst first for easy pop)
    let mut candidates: BinaryHeap<std::cmp::Reverse<Candidate>> = BinaryHeap::new();
    candidates.push(std::cmp::Reverse(Candidate {
        score: entry_sim,
        idx: entry_node,
    }));

    // result: best ef results found so far
    let mut results: Vec<(usize, f32)> = vec![(entry_node, entry_sim)];

    while let Some(std::cmp::Reverse(current)) = candidates.pop() {
        // If current is worse than the worst in results and we have enough, stop
        if results.len() >= ef {
            let worst_result = results
                .iter()
                .map(|(_, s)| *s)
                .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or(f32::NEG_INFINITY);
            if current.score < worst_result {
                break;
            }
        }

        // Explore neighbors
        if layer < nodes[current.idx].neighbors.len() {
            for &neighbor in &nodes[current.idx].neighbors[layer] {
                if visited.contains(&neighbor) {
                    continue;
                }
                visited.insert(neighbor);

                let sim = cosine_similarity(query, &vectors[neighbor].vector);

                let should_add = results.len() < ef || {
                    let worst = results
                        .iter()
                        .map(|(_, s)| *s)
                        .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                        .unwrap_or(f32::NEG_INFINITY);
                    sim > worst
                };

                if should_add {
                    candidates.push(std::cmp::Reverse(Candidate {
                        score: sim,
                        idx: neighbor,
                    }));
                    results.push((neighbor, sim));
                    // Keep only best ef
                    if results.len() > ef {
                        // Remove the worst
                        let worst_idx = results
                            .iter()
                            .enumerate()
                            .min_by(|(_, a), (_, b)| {
                                a.1.partial_cmp(&b.1)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .map(|(i, _)| i)
                            .unwrap();
                        results.swap_remove(worst_idx);
                    }
                }
            }
        }
    }

    results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    results
}

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

// ---------------------------------------------------------------------------
// Filter evaluation
// ---------------------------------------------------------------------------

fn evaluate_filter(filter: &FilterExpression, payload: &Payload) -> bool {
    match filter {
        FilterExpression::And(exprs) => exprs.iter().all(|e| evaluate_filter(e, payload)),
        FilterExpression::Or(exprs) => exprs.iter().any(|e| evaluate_filter(e, payload)),
        FilterExpression::Not(expr) => !evaluate_filter(expr, payload),
        FilterExpression::Comparison { field, op, value } => {
            let field_value = payload.get(field.as_str()).cloned().unwrap_or(Value::Null);
            compare_values(&field_value, op, value)
        }
    }
}

fn compare_values(field_value: &Value, op: &CompareOp, target: &Value) -> bool {
    match op {
        CompareOp::Eq => field_value == target,
        CompareOp::Ne => field_value != target,
        CompareOp::Gt => compare_ord(field_value, target, |a, b| a > b, |a, b| a > b),
        CompareOp::Gte => compare_ord(field_value, target, |a, b| a >= b, |a, b| a >= b),
        CompareOp::Lt => compare_ord(field_value, target, |a, b| a < b, |a, b| a < b),
        CompareOp::Lte => compare_ord(field_value, target, |a, b| a <= b, |a, b| a <= b),
        CompareOp::In => {
            if let Value::Array(arr) = target {
                arr.contains(field_value)
            } else {
                false
            }
        }
        CompareOp::Nin => {
            if let Value::Array(arr) = target {
                !arr.contains(field_value)
            } else {
                true
            }
        }
        CompareOp::Contains => match (field_value, target) {
            (Value::Array(arr), _) => arr.contains(target),
            (Value::String(s), Value::String(t)) => s.contains(t.as_str()),
            _ => false,
        },
        CompareOp::IContains => match (field_value, target) {
            (Value::Array(arr), Value::String(t)) => {
                let t_lower = t.to_lowercase();
                arr.iter().any(|v| {
                    if let Value::String(s) = v {
                        s.to_lowercase() == t_lower
                    } else {
                        false
                    }
                })
            }
            (Value::String(s), Value::String(t)) => {
                s.to_lowercase().contains(&t.to_lowercase())
            }
            _ => false,
        },
    }
}

fn compare_ord(
    a: &Value,
    b: &Value,
    f64_cmp: impl Fn(f64, f64) -> bool,
    str_cmp: impl Fn(&str, &str) -> bool,
) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => match (a.as_f64(), b.as_f64()) {
            (Some(a), Some(b)) => f64_cmp(a, b),
            _ => false,
        },
        (Value::String(a), Value::String(b)) => str_cmp(a.as_str(), b.as_str()),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// VectorStore trait implementation
// ---------------------------------------------------------------------------

#[async_trait]
impl VectorStore for HnswVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        let mut state = self.state.write().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        state
            .collections
            .entry(name.to_string())
            .or_insert_with(|| {
                Collection::new(dimension, self.ef_construction, self.ef_search, self.m)
            });
        drop(state);
        self.persist()?;
        debug!(name, dimension, "Collection created (hnsw)");
        Ok(())
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let mut state = self.state.write().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        let collection =
            state
                .collections
                .get_mut(col)
                .ok_or_else(|| MemoryError::NotFound {
                    id: col.to_string(),
                })?;

        let mut ids = Vec::with_capacity(vectors.len());
        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = Uuid::new_v4().to_string();
            collection.vectors.push(StoredVector {
                id: id.clone(),
                vector: vec.clone(),
                payload: payload.clone(),
            });
            ids.push(id);
        }

        // Mark as dirty: graph needs rebuild before next search
        collection.dirty = true;

        drop(state);
        self.persist()?;
        debug!(col, count = ids.len(), "Vectors inserted (hnsw)");
        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let mut state = self.state.write().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        let collection =
            state
                .collections
                .get_mut(col)
                .ok_or_else(|| MemoryError::NotFound {
                    id: col.to_string(),
                })?;

        let n = collection.vectors.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        // Lazy rebuild: if dirty or no graph, rebuild
        if collection.dirty || collection.graph.is_none() {
            Self::build_graph(collection);
        }

        // Over-fetch for post-filtering
        let ef = if filters.is_some() {
            (collection.ef_search * 2).max(limit * 4).min(n)
        } else {
            collection.ef_search.max(limit).min(n)
        };

        let results = if let Some(ref graph) = collection.graph {
            if let Some(entry_point) = graph.entry_point {
                // Navigate from top layer to layer 0
                let mut current = entry_point;

                for layer in (1..=graph.max_layer).rev() {
                    // Greedy walk at this layer
                    loop {
                        let mut improved = false;
                        let current_sim = cosine_similarity(
                            query,
                            &collection.vectors[current].vector,
                        );
                        if layer < graph.nodes[current].neighbors.len() {
                            for &neighbor in &graph.nodes[current].neighbors[layer] {
                                let sim = cosine_similarity(
                                    query,
                                    &collection.vectors[neighbor].vector,
                                );
                                if sim > current_sim {
                                    current = neighbor;
                                    improved = true;
                                    break;
                                }
                            }
                        }
                        if !improved {
                            break;
                        }
                    }
                }

                // Search at layer 0 with ef
                let candidates = search_layer(
                    &collection.vectors,
                    &graph.nodes,
                    query,
                    current,
                    ef,
                    0,
                );

                // Post-filter and take limit
                candidates
                    .into_iter()
                    .filter(|(idx, _)| {
                        filters.is_none_or(|f| {
                            evaluate_filter(f, &collection.vectors[*idx].payload)
                        })
                    })
                    .take(limit)
                    .map(|(idx, score)| VectorSearchResult {
                        id: collection.vectors[idx].id.clone(),
                        score: score as f64,
                        payload: collection.vectors[idx].payload.clone(),
                    })
                    .collect()
            } else {
                Vec::new()
            }
        } else {
            // Fallback: brute-force if graph somehow not built
            let mut scored: Vec<(usize, f32)> = collection
                .vectors
                .iter()
                .enumerate()
                .map(|(i, sv)| (i, cosine_similarity(query, &sv.vector)))
                .collect();
            scored.sort_by(|a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            scored
                .into_iter()
                .filter(|(idx, _)| {
                    filters.is_none_or(|f| {
                        evaluate_filter(f, &collection.vectors[*idx].payload)
                    })
                })
                .take(limit)
                .map(|(idx, score)| VectorSearchResult {
                    id: collection.vectors[idx].id.clone(),
                    score: score as f64,
                    payload: collection.vectors[idx].payload.clone(),
                })
                .collect()
        };

        debug!(
            col,
            results = results.len(),
            "Search completed (hnsw)"
        );
        Ok(results)
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        let mut state = self.state.write().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        if let Some(collection) = state.collections.get_mut(col) {
            let before = collection.vectors.len();
            collection.vectors.retain(|sv| !ids.contains(&sv.id));
            if collection.vectors.len() != before {
                collection.dirty = true;
            }
        }
        drop(state);
        self.persist()?;
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        let mut state = self.state.write().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        let collection =
            state
                .collections
                .get_mut(col)
                .ok_or_else(|| MemoryError::NotFound {
                    id: col.to_string(),
                })?;
        if let Some(sv) = collection.vectors.iter_mut().find(|sv| sv.id == id) {
            if let Some(v) = vector {
                sv.vector = v.to_vec();
                collection.dirty = true;
            }
            if let Some(p) = payload {
                sv.payload = p.clone();
            }
        } else {
            warn!(col, id, "Vector not found for update (hnsw)");
        }
        drop(state);
        self.persist()?;
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let state = self.state.read().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        let collection =
            state
                .collections
                .get(col)
                .ok_or_else(|| MemoryError::NotFound {
                    id: col.to_string(),
                })?;
        Ok(collection.vectors.iter().find(|sv| sv.id == id).map(|sv| {
            VectorRecord {
                id: sv.id.clone(),
                vector: Some(sv.vector.clone()),
                payload: sv.payload.clone(),
            }
        }))
    }

    async fn list(
        &self,
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        let state = self.state.read().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        let collection =
            state
                .collections
                .get(col)
                .ok_or_else(|| MemoryError::NotFound {
                    id: col.to_string(),
                })?;

        let iter = collection.vectors.iter().filter(|sv| {
            filters.is_none_or(|f| evaluate_filter(f, &sv.payload))
        });

        let records: Vec<VectorRecord> = match limit {
            Some(l) => iter.take(l),
            None => iter.take(usize::MAX),
        }
        .map(|sv| VectorRecord {
            id: sv.id.clone(),
            vector: Some(sv.vector.clone()),
            payload: sv.payload.clone(),
        })
        .collect();

        Ok(records)
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        let state = self.state.read().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        Ok(state.collections.keys().cloned().collect())
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let mut state = self.state.write().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        state.collections.remove(name);
        drop(state);
        self.persist()?;
        debug!(name, "Collection deleted (hnsw)");
        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let state = self.state.read().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        let collection =
            state
                .collections
                .get(name)
                .ok_or_else(|| MemoryError::NotFound {
                    id: name.to_string(),
                })?;
        Ok(CollectionInfo {
            name: name.to_string(),
            dimension: collection.dimension,
            count: collection.vectors.len() as u64,
        })
    }

    async fn reset(&self) -> Result<()> {
        let mut state = self.state.write().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        state.collections.clear();
        drop(state);
        self.persist()?;
        debug!("Store reset (hnsw)");
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn make_config(path: Option<String>) -> VectorStoreConfig {
        VectorStoreConfig {
            provider: "hnsw".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: None,
            path,
            embedding_dims: Some(3),
            extra: HashMap::new(),
        }
    }

    #[tokio::test]
    async fn test_create_and_insert() {
        let store = HnswVectorStore::new(&make_config(None)).unwrap();
        store.create_col("test", 3).await.unwrap();

        let vecs = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let payloads = vec![Payload::new(), Payload::new()];
        let ids = store.insert("test", &vecs, &payloads).await.unwrap();
        assert_eq!(ids.len(), 2);

        let info = store.col_info("test").await.unwrap();
        assert_eq!(info.count, 2);
        assert_eq!(info.dimension, 3);
    }

    #[tokio::test]
    async fn test_search_cosine() {
        let store = HnswVectorStore::new(&make_config(None)).unwrap();
        store.create_col("test", 3).await.unwrap();

        let vecs = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.6, 0.8, 0.0],
        ];
        let payloads = vec![
            {
                let mut p = Payload::new();
                p.insert("label".to_string(), Value::String("x".to_string()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("label".to_string(), Value::String("y".to_string()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("label".to_string(), Value::String("xy".to_string()));
                p
            },
        ];
        store.insert("test", &vecs, &payloads).await.unwrap();

        let results = store
            .search("test", &[1.0, 0.0, 0.0], 2, None)
            .await
            .unwrap();
        assert_eq!(results.len(), 2);
        // First result should be the exact match or close
        assert!(results[0].score > 0.99);
    }

    #[tokio::test]
    async fn test_search_with_filter() {
        let store = HnswVectorStore::new(&make_config(None)).unwrap();
        store.create_col("test", 3).await.unwrap();

        let vecs = vec![vec![1.0, 0.0, 0.0], vec![0.9, 0.1, 0.0]];
        let payloads = vec![
            {
                let mut p = Payload::new();
                p.insert("category".to_string(), Value::String("a".to_string()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("category".to_string(), Value::String("b".to_string()));
                p
            },
        ];
        store.insert("test", &vecs, &payloads).await.unwrap();

        let filter = FilterExpression::Comparison {
            field: "category".to_string(),
            op: CompareOp::Eq,
            value: Value::String("b".to_string()),
        };
        let results = store
            .search("test", &[1.0, 0.0, 0.0], 10, Some(&filter))
            .await
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].payload.get("category").unwrap(),
            &Value::String("b".to_string())
        );
    }

    #[tokio::test]
    async fn test_lazy_rebuild() {
        let store = HnswVectorStore::new(&make_config(None)).unwrap();
        store.create_col("test", 3).await.unwrap();

        // Insert first batch
        store
            .insert(
                "test",
                &[vec![1.0, 0.0, 0.0]],
                &[{
                    let mut p = Payload::new();
                    p.insert("batch".to_string(), Value::Number(1.into()));
                    p
                }],
            )
            .await
            .unwrap();

        // Search triggers build
        let results = store
            .search("test", &[1.0, 0.0, 0.0], 1, None)
            .await
            .unwrap();
        assert_eq!(results.len(), 1);

        // Insert second batch (marks dirty)
        store
            .insert(
                "test",
                &[vec![0.0, 1.0, 0.0]],
                &[{
                    let mut p = Payload::new();
                    p.insert("batch".to_string(), Value::Number(2.into()));
                    p
                }],
            )
            .await
            .unwrap();

        // Search triggers rebuild
        let results = store
            .search("test", &[0.0, 1.0, 0.0], 1, None)
            .await
            .unwrap();
        assert_eq!(results.len(), 1);
        assert!(results[0].score > 0.99);
    }

    #[tokio::test]
    async fn test_get_update_delete() {
        let store = HnswVectorStore::new(&make_config(None)).unwrap();
        store.create_col("test", 2).await.unwrap();

        let ids = store
            .insert("test", &[vec![1.0, 0.0]], &[Payload::new()])
            .await
            .unwrap();

        // Get
        let record = store.get("test", &ids[0]).await.unwrap().unwrap();
        assert_eq!(record.vector.unwrap(), vec![1.0, 0.0]);

        // Update payload
        let mut new_payload = Payload::new();
        new_payload.insert("updated".to_string(), Value::Bool(true));
        store
            .update("test", &ids[0], None, Some(&new_payload))
            .await
            .unwrap();
        let record = store.get("test", &ids[0]).await.unwrap().unwrap();
        assert!(record.payload.contains_key("updated"));

        // Update vector
        store
            .update("test", &ids[0], Some(&[0.0, 1.0]), None)
            .await
            .unwrap();
        let record = store.get("test", &ids[0]).await.unwrap().unwrap();
        assert_eq!(record.vector.unwrap(), vec![0.0, 1.0]);

        // Delete
        store.delete("test", &ids).await.unwrap();
        let record = store.get("test", &ids[0]).await.unwrap();
        assert!(record.is_none());
    }

    #[tokio::test]
    async fn test_list_with_filter() {
        let store = HnswVectorStore::new(&make_config(None)).unwrap();
        store.create_col("test", 2).await.unwrap();

        let vecs = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
        let payloads = vec![
            {
                let mut p = Payload::new();
                p.insert("type".to_string(), Value::String("a".to_string()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("type".to_string(), Value::String("b".to_string()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("type".to_string(), Value::String("a".to_string()));
                p
            },
        ];
        store.insert("test", &vecs, &payloads).await.unwrap();

        let filter = FilterExpression::Comparison {
            field: "type".to_string(),
            op: CompareOp::Eq,
            value: Value::String("a".to_string()),
        };
        let records = store.list("test", Some(&filter), None).await.unwrap();
        assert_eq!(records.len(), 2);

        let records = store.list("test", None, Some(2)).await.unwrap();
        assert_eq!(records.len(), 2);
    }

    #[tokio::test]
    async fn test_collections_management() {
        let store = HnswVectorStore::new(&make_config(None)).unwrap();
        store.create_col("col1", 3).await.unwrap();
        store.create_col("col2", 3).await.unwrap();

        let mut cols = store.list_cols().await.unwrap();
        cols.sort();
        assert_eq!(cols.len(), 2);

        store.delete_col("col1").await.unwrap();
        let cols = store.list_cols().await.unwrap();
        assert_eq!(cols.len(), 1);
    }

    #[tokio::test]
    async fn test_reset() {
        let store = HnswVectorStore::new(&make_config(None)).unwrap();
        store.create_col("col1", 3).await.unwrap();
        store.create_col("col2", 3).await.unwrap();
        store.reset().await.unwrap();
        let cols = store.list_cols().await.unwrap();
        assert!(cols.is_empty());
    }

    #[tokio::test]
    async fn test_persistence() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hnsw_test.bin");
        let path_str = path.to_str().unwrap().to_string();

        // Create and insert
        {
            let store =
                HnswVectorStore::new(&make_config(Some(path_str.clone()))).unwrap();
            store.create_col("test", 3).await.unwrap();
            store
                .insert("test", &[vec![1.0, 0.0, 0.0]], &[Payload::new()])
                .await
                .unwrap();
        }

        // Reload and verify
        {
            let store =
                HnswVectorStore::new(&make_config(Some(path_str))).unwrap();
            let info = store.col_info("test").await.unwrap();
            assert_eq!(info.count, 1);
        }
    }

    #[tokio::test]
    async fn test_col_info_not_found() {
        let store = HnswVectorStore::new(&make_config(None)).unwrap();
        let result = store.col_info("nonexistent").await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_insert_into_nonexistent_col() {
        let store = HnswVectorStore::new(&make_config(None)).unwrap();
        let result = store
            .insert("nonexistent", &[vec![1.0, 0.0]], &[Payload::new()])
            .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_empty_search() {
        let store = HnswVectorStore::new(&make_config(None)).unwrap();
        store.create_col("test", 3).await.unwrap();
        let results = store
            .search("test", &[1.0, 0.0, 0.0], 10, None)
            .await
            .unwrap();
        assert!(results.is_empty());
    }

    #[tokio::test]
    async fn test_larger_dataset() {
        let store = HnswVectorStore::new(&make_config(None)).unwrap();
        store.create_col("test", 8).await.unwrap();

        // Insert 100 random-ish vectors
        let mut vecs = Vec::new();
        let mut payloads = Vec::new();
        for i in 0..100 {
            let mut v = vec![0.0f32; 8];
            v[i % 8] = 1.0;
            v[(i + 1) % 8] = 0.5;
            vecs.push(v);
            let mut p = Payload::new();
            p.insert("idx".to_string(), Value::Number(i.into()));
            payloads.push(p);
        }
        store.insert("test", &vecs, &payloads).await.unwrap();

        // Search should return results
        let query = vec![1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let results = store.search("test", &query, 5, None).await.unwrap();
        assert_eq!(results.len(), 5);
        // Best match should have a high score
        assert!(results[0].score > 0.5);
    }
}
