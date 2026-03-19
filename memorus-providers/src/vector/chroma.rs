//! ChromaDB VectorStore implementation via REST API.

use async_trait::async_trait;
use reqwest::Client;
use serde_json::{json, Value};
use tracing::{debug, warn};

use memorus_core::config::VectorStoreConfig;
use memorus_core::error::{MemoryError, Result};
use memorus_core::filter::FilterExpression;
use memorus_core::traits::vector_store::{
    CollectionInfo, Payload, VectorRecord, VectorSearchResult, VectorStore,
};

use super::rest_utils::{check_response, default_http_client};

const DEFAULT_CHROMA_URL: &str = "http://localhost:8000";

/// ChromaDB-backed VectorStore communicating via REST API.
pub struct ChromaVectorStore {
    client: Client,
    base_url: String,
    /// Optional tenant/database context (v1 API defaults)
    tenant: String,
    database: String,
}

impl ChromaVectorStore {
    /// Create a new ChromaVectorStore from the given config.
    /// `config.url` is the Chroma server URL (default: `http://localhost:8000`).
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let base_url = config
            .url
            .clone()
            .unwrap_or_else(|| DEFAULT_CHROMA_URL.to_string())
            .trim_end_matches('/')
            .to_string();

        let tenant = config
            .extra
            .get("tenant")
            .and_then(|v| v.as_str())
            .unwrap_or("default_tenant")
            .to_string();

        let database = config
            .extra
            .get("database")
            .and_then(|v| v.as_str())
            .unwrap_or("default_database")
            .to_string();

        let client = default_http_client()?;

        Ok(Self {
            client,
            base_url,
            tenant,
            database,
        })
    }

    /// Get collection UUID by name. Returns None if not found.
    async fn get_collection_id(&self, name: &str) -> Result<Option<String>> {
        let url = format!(
            "{}/api/v1/collections/{}?tenant={}&database={}",
            self.base_url, name, self.tenant, self.database
        );
        let resp = self.client.get(&url).send().await.map_err(|e| {
            MemoryError::StorageError {
                message: format!("ChromaDB request failed: {e}"),
                source: Box::new(e),
            }
        })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }

        let resp = check_response(resp).await?;
        let body: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("ChromaDB JSON parse error: {e}"),
            source: Box::new(e),
        })?;

        Ok(body.get("id").and_then(|v| v.as_str()).map(String::from))
    }

    /// Get collection UUID by name, returning an error if not found.
    async fn require_collection_id(&self, name: &str) -> Result<String> {
        self.get_collection_id(name).await?.ok_or_else(|| {
            MemoryError::NotFound {
                id: format!("collection:{name}"),
            }
        })
    }
}

#[async_trait]
impl VectorStore for ChromaVectorStore {
    async fn create_col(&self, name: &str, _dimension: usize) -> Result<()> {
        let url = format!(
            "{}/api/v1/collections?tenant={}&database={}",
            self.base_url, self.tenant, self.database
        );
        let body = json!({
            "name": name,
            "get_or_create": true
        });

        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("ChromaDB create collection failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("ChromaDB: created/ensured collection '{name}'");
        Ok(())
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let col_id = self.require_collection_id(col).await?;

        // Generate UUIDs for each vector
        let ids: Vec<String> = (0..vectors.len())
            .map(|_| uuid::Uuid::new_v4().to_string())
            .collect();

        // ChromaDB expects embeddings as Vec<Vec<f64>> but accepts f32 in JSON
        let embeddings: Vec<Vec<f64>> = vectors
            .iter()
            .map(|v| v.iter().map(|&x| x as f64).collect())
            .collect();

        // Convert payloads to ChromaDB metadata format
        let metadatas: Vec<Value> = payloads
            .iter()
            .map(|p| serde_json::to_value(p).unwrap_or(json!({})))
            .collect();

        let url = format!("{}/api/v1/collections/{}/add", self.base_url, col_id);
        let body = json!({
            "ids": ids,
            "embeddings": embeddings,
            "metadatas": metadatas
        });

        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("ChromaDB insert failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("ChromaDB: inserted {} vectors into '{col}'", ids.len());
        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let col_id = self.require_collection_id(col).await?;

        let query_embedding: Vec<f64> = query.iter().map(|&x| x as f64).collect();

        let mut body = json!({
            "query_embeddings": [query_embedding],
            "n_results": limit,
            "include": ["metadatas", "distances"]
        });

        if let Some(filter) = filters {
            let where_clause = super::rest_utils::filter_to_chroma(filter)?;
            body["where"] = where_clause;
        }

        let url = format!("{}/api/v1/collections/{}/query", self.base_url, col_id);
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("ChromaDB search failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("ChromaDB search response parse error: {e}"),
            source: Box::new(e),
        })?;

        // ChromaDB returns: { ids: [[...]], distances: [[...]], metadatas: [[...]] }
        let ids = data["ids"][0].as_array();
        let distances = data["distances"][0].as_array();
        let metadatas = data["metadatas"][0].as_array();

        let mut results = Vec::new();
        if let (Some(ids), Some(dists), Some(metas)) = (ids, distances, metadatas) {
            for ((id, dist), meta) in ids.iter().zip(dists.iter()).zip(metas.iter()) {
                let id_str = id.as_str().unwrap_or_default().to_string();
                // ChromaDB returns L2 distance; convert to similarity score (1 / (1 + dist))
                let distance = dist.as_f64().unwrap_or(f64::MAX);
                let score = 1.0 / (1.0 + distance);
                let payload: Payload = serde_json::from_value(meta.clone()).unwrap_or_default();
                results.push(VectorSearchResult {
                    id: id_str,
                    score,
                    payload,
                });
            }
        }

        Ok(results)
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        let col_id = self.require_collection_id(col).await?;

        let url = format!("{}/api/v1/collections/{}/delete", self.base_url, col_id);
        let body = json!({ "ids": ids });

        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("ChromaDB delete failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("ChromaDB: deleted {} vectors from '{col}'", ids.len());
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        let col_id = self.require_collection_id(col).await?;

        let url = format!("{}/api/v1/collections/{}/update", self.base_url, col_id);
        let mut body = json!({ "ids": [id] });

        if let Some(v) = vector {
            let embedding: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            body["embeddings"] = json!([embedding]);
        }
        if let Some(p) = payload {
            body["metadatas"] = json!([p]);
        }

        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("ChromaDB update failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("ChromaDB: updated vector '{id}' in '{col}'");
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let col_id = self.require_collection_id(col).await?;

        let url = format!("{}/api/v1/collections/{}/get", self.base_url, col_id);
        let body = json!({
            "ids": [id],
            "include": ["metadatas", "embeddings"]
        });

        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("ChromaDB get failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("ChromaDB get response parse error: {e}"),
            source: Box::new(e),
        })?;

        let ids = data["ids"].as_array();
        if let Some(ids) = ids {
            if ids.is_empty() {
                return Ok(None);
            }
        } else {
            return Ok(None);
        }

        let payload: Payload = data["metadatas"][0]
            .as_object()
            .map(|m| {
                m.iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            })
            .unwrap_or_default();

        let vector: Option<Vec<f32>> = data["embeddings"][0]
            .as_array()
            .map(|arr| arr.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect());

        Ok(Some(VectorRecord {
            id: id.to_string(),
            vector,
            payload,
        }))
    }

    async fn list(
        &self,
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        let col_id = self.require_collection_id(col).await?;

        let url = format!("{}/api/v1/collections/{}/get", self.base_url, col_id);
        let mut body = json!({
            "include": ["metadatas", "embeddings"]
        });

        if let Some(lim) = limit {
            body["limit"] = json!(lim);
        }
        if let Some(filter) = filters {
            let where_clause = super::rest_utils::filter_to_chroma(filter)?;
            body["where"] = where_clause;
        }

        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("ChromaDB list failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("ChromaDB list response parse error: {e}"),
            source: Box::new(e),
        })?;

        let mut records = Vec::new();
        let ids = data["ids"].as_array();
        let metadatas = data["metadatas"].as_array();
        let embeddings = data["embeddings"].as_array();

        if let Some(ids) = ids {
            for (i, id_val) in ids.iter().enumerate() {
                let id = id_val.as_str().unwrap_or_default().to_string();
                let payload: Payload = metadatas
                    .and_then(|m| m.get(i))
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_default();
                let vector: Option<Vec<f32>> = embeddings
                    .and_then(|e| e.get(i))
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_f64().map(|f| f as f32))
                            .collect()
                    });

                records.push(VectorRecord {
                    id,
                    vector,
                    payload,
                });
            }
        }

        Ok(records)
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        let url = format!(
            "{}/api/v1/collections?tenant={}&database={}",
            self.base_url, self.tenant, self.database
        );

        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("ChromaDB list collections failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Vec<Value> = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("ChromaDB list collections parse error: {e}"),
            source: Box::new(e),
        })?;

        Ok(data
            .iter()
            .filter_map(|v| v["name"].as_str().map(String::from))
            .collect())
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let url = format!(
            "{}/api/v1/collections/{}?tenant={}&database={}",
            self.base_url, name, self.tenant, self.database
        );

        let resp = self
            .client
            .delete(&url)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("ChromaDB delete collection failed: {e}"),
                source: Box::new(e),
            })?;

        // 404 is acceptable for idempotent delete
        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            warn!("ChromaDB: collection '{name}' not found during delete");
            return Ok(());
        }

        check_response(resp).await?;
        debug!("ChromaDB: deleted collection '{name}'");
        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let url = format!(
            "{}/api/v1/collections/{}?tenant={}&database={}",
            self.base_url, name, self.tenant, self.database
        );

        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("ChromaDB col info failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("ChromaDB col info parse error: {e}"),
            source: Box::new(e),
        })?;

        let col_id = data["id"].as_str().unwrap_or_default();

        // Get count via the count endpoint
        let count_url = format!(
            "{}/api/v1/collections/{}/count",
            self.base_url, col_id
        );
        let count_resp = self
            .client
            .get(&count_url)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("ChromaDB count failed: {e}"),
                source: Box::new(e),
            })?;
        let count_resp = check_response(count_resp).await?;
        let count: u64 = count_resp
            .json()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("ChromaDB count parse error: {e}"),
                source: Box::new(e),
            })?;

        // ChromaDB doesn't store dimension in collection metadata directly;
        // we report 0 if no vectors have been inserted yet.
        let dimension = data["metadata"]
            .get("dimension")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;

        Ok(CollectionInfo {
            name: name.to_string(),
            dimension,
            count,
        })
    }

    async fn reset(&self) -> Result<()> {
        // ChromaDB has a reset endpoint
        let url = format!("{}/api/v1/reset", self.base_url);
        let resp = self
            .client
            .post(&url)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("ChromaDB reset failed: {e}"),
                source: Box::new(e),
            })?;

        // If reset endpoint is not available, delete all collections manually
        if resp.status() == reqwest::StatusCode::NOT_FOUND
            || resp.status() == reqwest::StatusCode::METHOD_NOT_ALLOWED
        {
            let cols = self.list_cols().await?;
            for col in cols {
                self.delete_col(&col).await?;
            }
            return Ok(());
        }

        check_response(resp).await?;
        debug!("ChromaDB: reset complete");
        Ok(())
    }
}
