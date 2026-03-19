use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

use crate::error::Result;
use crate::filter::FilterExpression;

/// Payload type alias for vector metadata
pub type Payload = HashMap<String, Value>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorSearchResult {
    pub id: String,
    pub score: f64,
    pub payload: Payload,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorRecord {
    pub id: String,
    pub vector: Option<Vec<f32>>,
    pub payload: Payload,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollectionInfo {
    pub name: String,
    pub dimension: usize,
    pub count: u64,
}

/// Unified vector store abstraction.
/// All 25+ backends implement this trait.
#[async_trait]
pub trait VectorStore: Send + Sync {
    /// Create a new collection with given dimension
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()>;

    /// Insert vectors with payloads, returns generated IDs
    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>>;

    /// Search for similar vectors
    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>>;

    /// Delete vectors by IDs
    async fn delete(&self, col: &str, ids: &[String]) -> Result<()>;

    /// Update a vector and/or its payload
    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()>;

    /// Get a single record by ID
    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>>;

    /// List records with optional filters
    async fn list(
        &self,
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>>;

    /// List all collection names
    async fn list_cols(&self) -> Result<Vec<String>>;

    /// Delete a collection
    async fn delete_col(&self, name: &str) -> Result<()>;

    /// Get collection info
    async fn col_info(&self, name: &str) -> Result<CollectionInfo>;

    /// Reset all data (delete all collections)
    async fn reset(&self) -> Result<()>;
}

/// In-memory vector store for testing and zero-config defaults.
pub mod mock {
    use super::*;
    use crate::filter::CompareOp;
    use std::sync::RwLock;

    /// In-memory VectorStore backed by a HashMap + RwLock.
    /// Used for testing and as the default backend when no external store is configured.
    pub struct MockVectorStore {
        collections: RwLock<HashMap<String, Vec<VectorRecord>>>,
    }

    impl Default for MockVectorStore {
        fn default() -> Self {
            Self::new()
        }
    }

    impl MockVectorStore {
        pub fn new() -> Self {
            Self {
                collections: RwLock::new(HashMap::new()),
            }
        }
    }

    /// Evaluate a FilterExpression against a vector store payload.
    fn evaluate_filter(filter: &FilterExpression, payload: &Payload) -> bool {
        match filter {
            FilterExpression::And(exprs) => exprs.iter().all(|e| evaluate_filter(e, payload)),
            FilterExpression::Or(exprs) => exprs.iter().any(|e| evaluate_filter(e, payload)),
            FilterExpression::Not(expr) => !evaluate_filter(expr, payload),
            FilterExpression::Comparison { field, op, value } => {
                let field_value = payload.get(field.as_str()).cloned().unwrap_or(Value::Null);
                match op {
                    CompareOp::Eq => field_value == *value,
                    CompareOp::Ne => field_value != *value,
                    CompareOp::Contains => match (&field_value, value) {
                        (Value::Array(arr), _) => arr.contains(value),
                        (Value::String(s), Value::String(t)) => s.contains(t.as_str()),
                        _ => false,
                    },
                    _ => true, // Permissive for unsupported ops in mock
                }
            }
        }
    }

    #[async_trait]
    impl VectorStore for MockVectorStore {
        async fn create_col(&self, name: &str, _dimension: usize) -> Result<()> {
            self.collections
                .write()
                .unwrap()
                .insert(name.to_string(), Vec::new());
            Ok(())
        }

        async fn insert(
            &self,
            col: &str,
            vectors: &[Vec<f32>],
            payloads: &[Payload],
        ) -> Result<Vec<String>> {
            let mut cols = self.collections.write().unwrap();
            let collection = cols.entry(col.to_string()).or_default();
            let mut ids = Vec::new();
            for (i, (vec, payload)) in vectors.iter().zip(payloads.iter()).enumerate() {
                let id = format!("{}-{}", col, collection.len() + i);
                collection.push(VectorRecord {
                    id: id.clone(),
                    vector: Some(vec.clone()),
                    payload: payload.clone(),
                });
                ids.push(id);
            }
            Ok(ids)
        }

        async fn search(
            &self,
            col: &str,
            _query: &[f32],
            limit: usize,
            filters: Option<&FilterExpression>,
        ) -> Result<Vec<VectorSearchResult>> {
            let cols = self.collections.read().unwrap();
            let results = cols
                .get(col)
                .map(|records| {
                    records
                        .iter()
                        .filter(|r| {
                            filters.is_none_or(|f| evaluate_filter(f, &r.payload))
                        })
                        .take(limit)
                        .map(|r| VectorSearchResult {
                            id: r.id.clone(),
                            score: 1.0,
                            payload: r.payload.clone(),
                        })
                        .collect()
                })
                .unwrap_or_default();
            Ok(results)
        }

        async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
            let mut cols = self.collections.write().unwrap();
            if let Some(records) = cols.get_mut(col) {
                records.retain(|r| !ids.contains(&r.id));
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
            let mut cols = self.collections.write().unwrap();
            if let Some(records) = cols.get_mut(col) {
                if let Some(record) = records.iter_mut().find(|r| r.id == id) {
                    if let Some(v) = vector {
                        record.vector = Some(v.to_vec());
                    }
                    if let Some(p) = payload {
                        record.payload = p.clone();
                    }
                }
            }
            Ok(())
        }

        async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
            let cols = self.collections.read().unwrap();
            Ok(cols
                .get(col)
                .and_then(|records| records.iter().find(|r| r.id == id).cloned()))
        }

        async fn list(
            &self,
            col: &str,
            filters: Option<&FilterExpression>,
            limit: Option<usize>,
        ) -> Result<Vec<VectorRecord>> {
            let cols = self.collections.read().unwrap();
            Ok(cols
                .get(col)
                .map(|records| {
                    let iter = records.iter().filter(|r| {
                        filters.is_none_or(|f| evaluate_filter(f, &r.payload))
                    }).cloned();
                    match limit {
                        Some(l) => iter.take(l).collect(),
                        None => iter.collect(),
                    }
                })
                .unwrap_or_default())
        }

        async fn list_cols(&self) -> Result<Vec<String>> {
            Ok(self.collections.read().unwrap().keys().cloned().collect())
        }

        async fn delete_col(&self, name: &str) -> Result<()> {
            self.collections.write().unwrap().remove(name);
            Ok(())
        }

        async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
            let cols = self.collections.read().unwrap();
            let records = cols.get(name).ok_or_else(|| crate::error::MemoryError::NotFound {
                id: name.to_string(),
            })?;
            Ok(CollectionInfo {
                name: name.to_string(),
                dimension: records
                    .first()
                    .and_then(|r| r.vector.as_ref())
                    .map(|v| v.len())
                    .unwrap_or(0),
                count: records.len() as u64,
            })
        }

        async fn reset(&self) -> Result<()> {
            self.collections.write().unwrap().clear();
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::mock::MockVectorStore;

    fn _assert_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<Box<dyn VectorStore>>();
        assert_sync::<Box<dyn VectorStore>>();
    }

    #[tokio::test]
    async fn test_mock_create_and_insert() {
        let store = MockVectorStore::new();
        store.create_col("test", 3).await.unwrap();

        let vecs = vec![vec![1.0, 0.0, 0.0]];
        let payloads = vec![{
            let mut p = Payload::new();
            p.insert("key".to_string(), Value::String("value".to_string()));
            p
        }];

        let ids = store.insert("test", &vecs, &payloads).await.unwrap();
        assert_eq!(ids.len(), 1);
    }

    #[tokio::test]
    async fn test_mock_search() {
        let store = MockVectorStore::new();
        store.create_col("test", 3).await.unwrap();

        let vecs = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let payloads = vec![Payload::new(), Payload::new()];
        store.insert("test", &vecs, &payloads).await.unwrap();

        let results = store
            .search("test", &[1.0, 0.0, 0.0], 1, None)
            .await
            .unwrap();
        assert_eq!(results.len(), 1);
    }

    #[tokio::test]
    async fn test_mock_crud() {
        let store = MockVectorStore::new();
        store.create_col("test", 2).await.unwrap();

        // Insert
        let ids = store
            .insert("test", &[vec![1.0, 0.0]], &[Payload::new()])
            .await
            .unwrap();

        // Get
        let record = store.get("test", &ids[0]).await.unwrap();
        assert!(record.is_some());

        // Update
        let mut new_payload = Payload::new();
        new_payload.insert("updated".to_string(), Value::Bool(true));
        store
            .update("test", &ids[0], None, Some(&new_payload))
            .await
            .unwrap();

        let updated = store.get("test", &ids[0]).await.unwrap().unwrap();
        assert!(updated.payload.contains_key("updated"));

        // Delete
        store.delete("test", &ids).await.unwrap();
        let deleted = store.get("test", &ids[0]).await.unwrap();
        assert!(deleted.is_none());
    }

    #[tokio::test]
    async fn test_mock_collections() {
        let store = MockVectorStore::new();
        store.create_col("col1", 3).await.unwrap();
        store.create_col("col2", 3).await.unwrap();

        let cols = store.list_cols().await.unwrap();
        assert_eq!(cols.len(), 2);

        store.delete_col("col1").await.unwrap();
        let cols = store.list_cols().await.unwrap();
        assert_eq!(cols.len(), 1);
    }

    #[tokio::test]
    async fn test_mock_reset() {
        let store = MockVectorStore::new();
        store.create_col("col1", 3).await.unwrap();
        store.create_col("col2", 3).await.unwrap();

        store.reset().await.unwrap();
        let cols = store.list_cols().await.unwrap();
        assert!(cols.is_empty());
    }

    #[tokio::test]
    async fn test_mock_col_info() {
        let store = MockVectorStore::new();
        store.create_col("test", 3).await.unwrap();
        store
            .insert("test", &[vec![1.0, 0.0, 0.0]], &[Payload::new()])
            .await
            .unwrap();

        let info = store.col_info("test").await.unwrap();
        assert_eq!(info.name, "test");
        assert_eq!(info.count, 1);
        assert_eq!(info.dimension, 3);
    }
}
