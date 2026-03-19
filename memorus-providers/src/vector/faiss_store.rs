//! FAISS-like local vector store using pure Rust.
//!
//! - < 10K vectors: brute-force exact search (flat scan)
//! - >= 10K vectors: IVF partitioned index (coarse + fine search)
//! - Cosine similarity as default distance metric
//! - Persistence via bincode serialization to local file
//! - FilterExpression evaluated as post-filter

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
// Internal data structures
// ---------------------------------------------------------------------------

/// Number of vectors before switching from brute-force to IVF.
const IVF_THRESHOLD: usize = 10_000;
/// Default number of IVF partitions (centroids).
const DEFAULT_NLIST: usize = 64;
/// Default number of partitions to probe during search.
const DEFAULT_NPROBE: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredVector {
    id: String,
    vector: Vec<f32>,
    payload: Payload,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct IvfIndex {
    centroids: Vec<Vec<f32>>,
    /// partition_id -> list of indices into `vectors`
    inverted_lists: Vec<Vec<usize>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Collection {
    dimension: usize,
    vectors: Vec<StoredVector>,
    /// IVF index, built lazily when count >= IVF_THRESHOLD
    ivf: Option<IvfIndex>,
    /// Tracks whether the IVF index is stale
    ivf_dirty: bool,
}

impl Collection {
    fn new(dimension: usize) -> Self {
        Self {
            dimension,
            vectors: Vec::new(),
            ivf: None,
            ivf_dirty: false,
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

pub struct FaissVectorStore {
    state: RwLock<StoreState>,
    persist_path: Option<PathBuf>,
    nlist: usize,
    nprobe: usize,
}

impl FaissVectorStore {
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let nlist = config
            .extra
            .get("nlist")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_NLIST);
        let nprobe = config
            .extra
            .get("nprobe")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_NPROBE);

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
            nlist,
            nprobe,
            path = ?persist_path,
            "FaissVectorStore initialized"
        );

        Ok(Self {
            state: RwLock::new(state),
            persist_path,
            nlist,
            nprobe,
        })
    }

    fn load_from_file(path: &PathBuf) -> Result<StoreState> {
        let data = std::fs::read(path).map_err(|e| MemoryError::StorageError {
            message: format!("Failed to read FAISS store file: {e}"),
            source: Box::new(e),
        })?;
        bincode::deserialize(&data).map_err(|e| MemoryError::StorageError {
            message: format!("Failed to deserialize FAISS store: {e}"),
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
                    message: format!("Failed to serialize FAISS store: {e}"),
                    source: Box::new(std::io::Error::other(e.to_string())),
                })?;
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to create directory: {e}"),
                    source: Box::new(e),
                })?;
            }
            std::fs::write(path, data).map_err(|e| MemoryError::StorageError {
                message: format!("Failed to write FAISS store file: {e}"),
                source: Box::new(e),
            })?;
        }
        Ok(())
    }

    /// Build IVF index for a collection using k-means-like clustering.
    fn build_ivf(col: &mut Collection, nlist: usize) {
        let n = col.vectors.len();
        if n == 0 {
            col.ivf = None;
            col.ivf_dirty = false;
            return;
        }

        let actual_nlist = nlist.min(n);
        let dim = col.dimension;

        // Initialize centroids: pick evenly spaced vectors
        let step = n / actual_nlist;
        let mut centroids: Vec<Vec<f32>> = (0..actual_nlist)
            .map(|i| col.vectors[i * step].vector.clone())
            .collect();

        // Run a few iterations of k-means assignment + update
        let iterations = 10;
        let mut assignments = vec![0usize; n];

        for _ in 0..iterations {
            // Assignment step
            for (idx, sv) in col.vectors.iter().enumerate() {
                let mut best_c = 0;
                let mut best_sim = f32::NEG_INFINITY;
                for (ci, centroid) in centroids.iter().enumerate() {
                    let sim = cosine_similarity(&sv.vector, centroid);
                    if sim > best_sim {
                        best_sim = sim;
                        best_c = ci;
                    }
                }
                assignments[idx] = best_c;
            }

            // Update step
            let mut sums = vec![vec![0.0f64; dim]; actual_nlist];
            let mut counts = vec![0usize; actual_nlist];
            for (idx, &c) in assignments.iter().enumerate() {
                counts[c] += 1;
                for (d, val) in col.vectors[idx].vector.iter().enumerate() {
                    sums[c][d] += *val as f64;
                }
            }
            for ci in 0..actual_nlist {
                if counts[ci] > 0 {
                    centroids[ci] = sums[ci]
                        .iter()
                        .map(|s| (*s / counts[ci] as f64) as f32)
                        .collect();
                }
            }
        }

        // Build inverted lists
        let mut inverted_lists = vec![Vec::new(); actual_nlist];
        for (idx, &c) in assignments.iter().enumerate() {
            inverted_lists[c].push(idx);
        }

        col.ivf = Some(IvfIndex {
            centroids,
            inverted_lists,
        });
        col.ivf_dirty = false;
        debug!(nlist = actual_nlist, total = n, "IVF index built");
    }
}

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f32]) -> f32 {
    dot_product(a, a).sqrt()
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let na = norm(a);
    let nb = norm(b);
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot_product(a, b) / (na * nb)
}

// ---------------------------------------------------------------------------
// Filter evaluation for Payload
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
impl VectorStore for FaissVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        let mut state = self.state.write().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        state
            .collections
            .entry(name.to_string())
            .or_insert_with(|| Collection::new(dimension));
        drop(state);
        self.persist()?;
        debug!(name, dimension, "Collection created (faiss)");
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

        // Mark IVF as dirty if it exists
        if collection.ivf.is_some() {
            collection.ivf_dirty = true;
        }

        drop(state);
        self.persist()?;
        debug!(col, count = ids.len(), "Vectors inserted (faiss)");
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
        let nlist = self.nlist;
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

        // Over-fetch factor for post-filtering
        let fetch_limit = if filters.is_some() {
            (limit * 4).min(n)
        } else {
            limit.min(n)
        };

        let candidates: Vec<(usize, f32)> = if n < IVF_THRESHOLD {
            // Brute-force search
            let mut scored: Vec<(usize, f32)> = collection
                .vectors
                .iter()
                .enumerate()
                .map(|(i, sv)| (i, cosine_similarity(query, &sv.vector)))
                .collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            scored.truncate(fetch_limit);
            scored
        } else {
            // IVF search: rebuild if dirty or missing
            if collection.ivf.is_none() || collection.ivf_dirty {
                Self::build_ivf(collection, nlist);
            }

            if let Some(ref ivf) = collection.ivf {
                // Find top nprobe partitions
                let nprobe = self.nprobe.min(ivf.centroids.len());
                let mut centroid_scores: Vec<(usize, f32)> = ivf
                    .centroids
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (i, cosine_similarity(query, c)))
                    .collect();
                centroid_scores.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });

                let mut scored = Vec::new();
                for &(ci, _) in centroid_scores.iter().take(nprobe) {
                    for &vec_idx in &ivf.inverted_lists[ci] {
                        let sim =
                            cosine_similarity(query, &collection.vectors[vec_idx].vector);
                        scored.push((vec_idx, sim));
                    }
                }
                scored.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });
                scored.truncate(fetch_limit);
                scored
            } else {
                Vec::new()
            }
        };

        // Post-filter and build results
        let results: Vec<VectorSearchResult> = candidates
            .into_iter()
            .filter(|(idx, _)| {
                filters.is_none_or(|f| evaluate_filter(f, &collection.vectors[*idx].payload))
            })
            .take(limit)
            .map(|(idx, score)| VectorSearchResult {
                id: collection.vectors[idx].id.clone(),
                score: score as f64,
                payload: collection.vectors[idx].payload.clone(),
            })
            .collect();

        debug!(col, results = results.len(), "Search completed (faiss)");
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
            if collection.vectors.len() != before && collection.ivf.is_some() {
                collection.ivf_dirty = true;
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
                if collection.ivf.is_some() {
                    collection.ivf_dirty = true;
                }
            }
            if let Some(p) = payload {
                sv.payload = p.clone();
            }
        } else {
            warn!(col, id, "Vector not found for update (faiss)");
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
        debug!(name, "Collection deleted (faiss)");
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
        debug!("Store reset (faiss)");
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
            provider: "faiss".to_string(),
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
        let store = FaissVectorStore::new(&make_config(None)).unwrap();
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
        let store = FaissVectorStore::new(&make_config(None)).unwrap();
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

        // Query for x-axis direction
        let results = store
            .search("test", &[1.0, 0.0, 0.0], 2, None)
            .await
            .unwrap();
        assert_eq!(results.len(), 2);
        // First result should be the exact match
        assert!(results[0].score > 0.99);
        assert_eq!(
            results[0].payload.get("label").unwrap(),
            &Value::String("x".to_string())
        );
    }

    #[tokio::test]
    async fn test_search_with_filter() {
        let store = FaissVectorStore::new(&make_config(None)).unwrap();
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
    async fn test_get_update_delete() {
        let store = FaissVectorStore::new(&make_config(None)).unwrap();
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
        let store = FaissVectorStore::new(&make_config(None)).unwrap();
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

        // With limit
        let records = store.list("test", None, Some(2)).await.unwrap();
        assert_eq!(records.len(), 2);
    }

    #[tokio::test]
    async fn test_collections_management() {
        let store = FaissVectorStore::new(&make_config(None)).unwrap();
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
        let store = FaissVectorStore::new(&make_config(None)).unwrap();
        store.create_col("col1", 3).await.unwrap();
        store.create_col("col2", 3).await.unwrap();
        store.reset().await.unwrap();
        let cols = store.list_cols().await.unwrap();
        assert!(cols.is_empty());
    }

    #[tokio::test]
    async fn test_persistence() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("faiss_test.bin");
        let path_str = path.to_str().unwrap().to_string();

        // Create and insert
        {
            let store =
                FaissVectorStore::new(&make_config(Some(path_str.clone()))).unwrap();
            store.create_col("test", 3).await.unwrap();
            store
                .insert("test", &[vec![1.0, 0.0, 0.0]], &[Payload::new()])
                .await
                .unwrap();
        }

        // Reload and verify
        {
            let store =
                FaissVectorStore::new(&make_config(Some(path_str))).unwrap();
            let info = store.col_info("test").await.unwrap();
            assert_eq!(info.count, 1);
        }
    }

    #[tokio::test]
    async fn test_col_info_not_found() {
        let store = FaissVectorStore::new(&make_config(None)).unwrap();
        let result = store.col_info("nonexistent").await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_insert_into_nonexistent_col() {
        let store = FaissVectorStore::new(&make_config(None)).unwrap();
        let result = store
            .insert("nonexistent", &[vec![1.0, 0.0]], &[Payload::new()])
            .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_empty_search() {
        let store = FaissVectorStore::new(&make_config(None)).unwrap();
        store.create_col("test", 3).await.unwrap();
        let results = store
            .search("test", &[1.0, 0.0, 0.0], 10, None)
            .await
            .unwrap();
        assert!(results.is_empty());
    }
}
