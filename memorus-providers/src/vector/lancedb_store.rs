//! LanceDB-inspired local vector store using pure Rust.
//!
//! Implements a file-backed columnar vector store with ANN search.
//! Uses a local directory as the database path, with each collection stored
//! as a separate bincode file.
//!
//! - Cosine similarity as default distance metric
//! - FilterExpression translated to in-memory filter evaluation
//! - Automatic persistence to Lance-like directory structure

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

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredRecord {
    id: String,
    vector: Vec<f32>,
    payload: Payload,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TableData {
    dimension: usize,
    records: Vec<StoredRecord>,
}

impl TableData {
    fn new(dimension: usize) -> Self {
        Self {
            dimension,
            records: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Public struct
// ---------------------------------------------------------------------------

pub struct LanceDbVectorStore {
    tables: RwLock<HashMap<String, TableData>>,
    db_path: Option<PathBuf>,
}

impl LanceDbVectorStore {
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let db_path = config.path.as_ref().map(PathBuf::from);

        let tables = if let Some(ref path) = db_path {
            Self::load_all_tables(path).unwrap_or_default()
        } else {
            HashMap::new()
        };

        debug!(
            path = ?db_path,
            tables = tables.len(),
            "LanceDbVectorStore initialized"
        );

        Ok(Self {
            tables: RwLock::new(tables),
            db_path,
        })
    }

    /// Load all collection files from the database directory.
    fn load_all_tables(db_path: &PathBuf) -> Result<HashMap<String, TableData>> {
        let mut tables = HashMap::new();
        if !db_path.exists() {
            return Ok(tables);
        }
        let entries = std::fs::read_dir(db_path).map_err(|e| MemoryError::StorageError {
            message: format!("Failed to read LanceDB directory: {e}"),
            source: Box::new(e),
        })?;
        for entry in entries {
            let entry = entry.map_err(|e| MemoryError::StorageError {
                message: format!("Failed to read directory entry: {e}"),
                source: Box::new(e),
            })?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("lance") {
                if let Some(name) = path.file_stem().and_then(|s| s.to_str()) {
                    match Self::load_table(&path) {
                        Ok(table) => {
                            tables.insert(name.to_string(), table);
                        }
                        Err(e) => {
                            warn!(
                                name,
                                error = %e,
                                "Failed to load LanceDB table, skipping"
                            );
                        }
                    }
                }
            }
        }
        Ok(tables)
    }

    fn load_table(path: &PathBuf) -> Result<TableData> {
        let data = std::fs::read(path).map_err(|e| MemoryError::StorageError {
            message: format!("Failed to read table file: {e}"),
            source: Box::new(e),
        })?;
        bincode::deserialize(&data).map_err(|e| MemoryError::StorageError {
            message: format!("Failed to deserialize table: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })
    }

    fn persist_table(&self, name: &str, table: &TableData) -> Result<()> {
        if let Some(ref db_path) = self.db_path {
            std::fs::create_dir_all(db_path).map_err(|e| MemoryError::StorageError {
                message: format!("Failed to create LanceDB directory: {e}"),
                source: Box::new(e),
            })?;
            let file_path = db_path.join(format!("{name}.lance"));
            let data = bincode::serialize(table).map_err(|e| MemoryError::StorageError {
                message: format!("Failed to serialize table: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;
            std::fs::write(&file_path, data).map_err(|e| MemoryError::StorageError {
                message: format!("Failed to write table file: {e}"),
                source: Box::new(e),
            })?;
        }
        Ok(())
    }

    fn remove_table_file(&self, name: &str) -> Result<()> {
        if let Some(ref db_path) = self.db_path {
            let file_path = db_path.join(format!("{name}.lance"));
            if file_path.exists() {
                std::fs::remove_file(&file_path).map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to remove table file: {e}"),
                    source: Box::new(e),
                })?;
            }
        }
        Ok(())
    }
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
impl VectorStore for LanceDbVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        let mut tables = self.tables.write().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        let table = tables
            .entry(name.to_string())
            .or_insert_with(|| TableData::new(dimension));
        let table_clone = table.clone();
        drop(tables);
        self.persist_table(name, &table_clone)?;
        debug!(name, dimension, "Collection created (lancedb)");
        Ok(())
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let mut tables = self.tables.write().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        let table =
            tables
                .get_mut(col)
                .ok_or_else(|| MemoryError::NotFound {
                    id: col.to_string(),
                })?;

        let mut ids = Vec::with_capacity(vectors.len());
        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = Uuid::new_v4().to_string();
            table.records.push(StoredRecord {
                id: id.clone(),
                vector: vec.clone(),
                payload: payload.clone(),
            });
            ids.push(id);
        }

        let table_clone = table.clone();
        drop(tables);
        self.persist_table(col, &table_clone)?;
        debug!(col, count = ids.len(), "Vectors inserted (lancedb)");
        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let tables = self.tables.read().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        let table = tables.get(col).ok_or_else(|| MemoryError::NotFound {
            id: col.to_string(),
        })?;

        if table.records.is_empty() {
            return Ok(Vec::new());
        }

        // Score all vectors, then post-filter
        let mut scored: Vec<(usize, f32)> = table
            .records
            .iter()
            .enumerate()
            .map(|(i, r)| (i, cosine_similarity(query, &r.vector)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let results: Vec<VectorSearchResult> = scored
            .into_iter()
            .filter(|(idx, _)| {
                filters.is_none_or(|f| evaluate_filter(f, &table.records[*idx].payload))
            })
            .take(limit)
            .map(|(idx, score)| VectorSearchResult {
                id: table.records[idx].id.clone(),
                score: score as f64,
                payload: table.records[idx].payload.clone(),
            })
            .collect();

        debug!(col, results = results.len(), "Search completed (lancedb)");
        Ok(results)
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        let mut tables = self.tables.write().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        if let Some(table) = tables.get_mut(col) {
            table.records.retain(|r| !ids.contains(&r.id));
            let table_clone = table.clone();
            drop(tables);
            self.persist_table(col, &table_clone)?;
        }
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        let mut tables = self.tables.write().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        let table =
            tables
                .get_mut(col)
                .ok_or_else(|| MemoryError::NotFound {
                    id: col.to_string(),
                })?;
        if let Some(record) = table.records.iter_mut().find(|r| r.id == id) {
            if let Some(v) = vector {
                record.vector = v.to_vec();
            }
            if let Some(p) = payload {
                record.payload = p.clone();
            }
        } else {
            warn!(col, id, "Record not found for update (lancedb)");
        }
        let table_clone = table.clone();
        drop(tables);
        self.persist_table(col, &table_clone)?;
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let tables = self.tables.read().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        let table = tables.get(col).ok_or_else(|| MemoryError::NotFound {
            id: col.to_string(),
        })?;
        Ok(table.records.iter().find(|r| r.id == id).map(|r| {
            VectorRecord {
                id: r.id.clone(),
                vector: Some(r.vector.clone()),
                payload: r.payload.clone(),
            }
        }))
    }

    async fn list(
        &self,
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        let tables = self.tables.read().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        let table = tables.get(col).ok_or_else(|| MemoryError::NotFound {
            id: col.to_string(),
        })?;

        let iter = table.records.iter().filter(|r| {
            filters.is_none_or(|f| evaluate_filter(f, &r.payload))
        });

        let records: Vec<VectorRecord> = match limit {
            Some(l) => iter.take(l),
            None => iter.take(usize::MAX),
        }
        .map(|r| VectorRecord {
            id: r.id.clone(),
            vector: Some(r.vector.clone()),
            payload: r.payload.clone(),
        })
        .collect();

        Ok(records)
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        let tables = self.tables.read().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        Ok(tables.keys().cloned().collect())
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let mut tables = self.tables.write().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        tables.remove(name);
        drop(tables);
        self.remove_table_file(name)?;
        debug!(name, "Collection deleted (lancedb)");
        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let tables = self.tables.read().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        let table = tables.get(name).ok_or_else(|| MemoryError::NotFound {
            id: name.to_string(),
        })?;
        Ok(CollectionInfo {
            name: name.to_string(),
            dimension: table.dimension,
            count: table.records.len() as u64,
        })
    }

    async fn reset(&self) -> Result<()> {
        let mut tables = self.tables.write().map_err(|e| MemoryError::StorageError {
            message: format!("Lock poisoned: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;
        let names: Vec<String> = tables.keys().cloned().collect();
        tables.clear();
        drop(tables);

        // Remove all table files
        for name in &names {
            self.remove_table_file(name)?;
        }
        debug!("Store reset (lancedb)");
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
            provider: "lancedb".to_string(),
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
        let store = LanceDbVectorStore::new(&make_config(None)).unwrap();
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
        let store = LanceDbVectorStore::new(&make_config(None)).unwrap();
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
        assert!(results[0].score > 0.99);
        assert_eq!(
            results[0].payload.get("label").unwrap(),
            &Value::String("x".to_string())
        );
    }

    #[tokio::test]
    async fn test_search_with_filter() {
        let store = LanceDbVectorStore::new(&make_config(None)).unwrap();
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
        let store = LanceDbVectorStore::new(&make_config(None)).unwrap();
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
        let store = LanceDbVectorStore::new(&make_config(None)).unwrap();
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
        let store = LanceDbVectorStore::new(&make_config(None)).unwrap();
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
        let store = LanceDbVectorStore::new(&make_config(None)).unwrap();
        store.create_col("col1", 3).await.unwrap();
        store.create_col("col2", 3).await.unwrap();
        store.reset().await.unwrap();
        let cols = store.list_cols().await.unwrap();
        assert!(cols.is_empty());
    }

    #[tokio::test]
    async fn test_persistence() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lancedb_test");
        let path_str = path.to_str().unwrap().to_string();

        // Create and insert
        {
            let store =
                LanceDbVectorStore::new(&make_config(Some(path_str.clone()))).unwrap();
            store.create_col("test", 3).await.unwrap();
            store
                .insert("test", &[vec![1.0, 0.0, 0.0]], &[Payload::new()])
                .await
                .unwrap();
        }

        // Reload and verify
        {
            let store =
                LanceDbVectorStore::new(&make_config(Some(path_str))).unwrap();
            let info = store.col_info("test").await.unwrap();
            assert_eq!(info.count, 1);
        }
    }

    #[tokio::test]
    async fn test_col_info_not_found() {
        let store = LanceDbVectorStore::new(&make_config(None)).unwrap();
        let result = store.col_info("nonexistent").await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_insert_into_nonexistent_col() {
        let store = LanceDbVectorStore::new(&make_config(None)).unwrap();
        let result = store
            .insert("nonexistent", &[vec![1.0, 0.0]], &[Payload::new()])
            .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_empty_search() {
        let store = LanceDbVectorStore::new(&make_config(None)).unwrap();
        store.create_col("test", 3).await.unwrap();
        let results = store
            .search("test", &[1.0, 0.0, 0.0], 10, None)
            .await
            .unwrap();
        assert!(results.is_empty());
    }

    #[tokio::test]
    async fn test_and_or_not_filters() {
        let store = LanceDbVectorStore::new(&make_config(None)).unwrap();
        store.create_col("test", 2).await.unwrap();

        let vecs = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let payloads = vec![
            {
                let mut p = Payload::new();
                p.insert("a".to_string(), Value::Number(1.into()));
                p.insert("b".to_string(), Value::String("x".to_string()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("a".to_string(), Value::Number(2.into()));
                p.insert("b".to_string(), Value::String("y".to_string()));
                p
            },
        ];
        store.insert("test", &vecs, &payloads).await.unwrap();

        // And filter
        let filter = FilterExpression::And(vec![
            FilterExpression::Comparison {
                field: "a".to_string(),
                op: CompareOp::Eq,
                value: Value::Number(1.into()),
            },
            FilterExpression::Comparison {
                field: "b".to_string(),
                op: CompareOp::Eq,
                value: Value::String("x".to_string()),
            },
        ]);
        let records = store.list("test", Some(&filter), None).await.unwrap();
        assert_eq!(records.len(), 1);

        // Or filter
        let filter = FilterExpression::Or(vec![
            FilterExpression::Comparison {
                field: "a".to_string(),
                op: CompareOp::Eq,
                value: Value::Number(1.into()),
            },
            FilterExpression::Comparison {
                field: "a".to_string(),
                op: CompareOp::Eq,
                value: Value::Number(2.into()),
            },
        ]);
        let records = store.list("test", Some(&filter), None).await.unwrap();
        assert_eq!(records.len(), 2);

        // Not filter
        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "a".to_string(),
            op: CompareOp::Eq,
            value: Value::Number(1.into()),
        }));
        let records = store.list("test", Some(&filter), None).await.unwrap();
        assert_eq!(records.len(), 1);
    }
}
