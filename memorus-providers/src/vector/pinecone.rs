//! Pinecone VectorStore implementation via REST API.
//!
//! Pinecone has two API planes:
//! - Control Plane: `https://api.pinecone.io` (index management)
//! - Data Plane: `https://{index-host}` (vector operations)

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

const PINECONE_CONTROL_URL: &str = "https://api.pinecone.io";

/// Pinecone-backed VectorStore communicating via REST API.
///
/// Configuration:
/// - `config.url`: Data plane host URL (e.g. `https://my-index-abc123.svc.us-east-1.pinecone.io`)
/// - `config.api_key`: Pinecone API key (required)
/// - `config.extra["namespace"]`: Optional Pinecone namespace (default: empty string)
/// - `config.extra["control_url"]`: Override control plane URL
pub struct PineconeVectorStore {
    client: Client,
    /// Data plane URL (the index host)
    data_url: String,
    /// Control plane URL
    control_url: String,
    /// API key for authentication
    api_key: String,
    /// Pinecone namespace (empty string = default namespace)
    namespace: String,
}

impl PineconeVectorStore {
    /// Create a new PineconeVectorStore from the given config.
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let api_key = config.api_key.clone().ok_or_else(|| MemoryError::ConfigError {
            message: "Pinecone requires an API key (config.api_key)".to_string(),
        })?;

        let data_url = config
            .url
            .clone()
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Pinecone requires a data plane URL (config.url)".to_string(),
            })?
            .trim_end_matches('/')
            .to_string();

        let control_url = config
            .extra
            .get("control_url")
            .and_then(|v| v.as_str())
            .unwrap_or(PINECONE_CONTROL_URL)
            .trim_end_matches('/')
            .to_string();

        let namespace = config
            .extra
            .get("namespace")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let client = default_http_client()?;

        Ok(Self {
            client,
            data_url,
            control_url,
            api_key,
            namespace,
        })
    }

    /// Build a data-plane request with authentication headers.
    fn data_request(&self, method: reqwest::Method, path: &str) -> reqwest::RequestBuilder {
        self.client
            .request(method, format!("{}{}", self.data_url, path))
            .header("Api-Key", &self.api_key)
            .header("Content-Type", "application/json")
    }

    /// Build a control-plane request with authentication headers.
    fn control_request(&self, method: reqwest::Method, path: &str) -> reqwest::RequestBuilder {
        self.client
            .request(method, format!("{}{}", self.control_url, path))
            .header("Api-Key", &self.api_key)
            .header("Content-Type", "application/json")
    }

    /// Convert Payload to Pinecone metadata (flatten non-object values).
    fn payload_to_metadata(payload: &Payload) -> Value {
        serde_json::to_value(payload).unwrap_or(json!({}))
    }
}

#[async_trait]
impl VectorStore for PineconeVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        // In Pinecone, "collections" map to namespaces within an index.
        // Creating a "collection" is a no-op if the index already exists.
        // If the caller truly wants a new index, use the control plane.
        // For this implementation, we treat collection name as namespace.
        // The actual index creation requires the control plane API.

        let body = json!({
            "name": name,
            "dimension": dimension,
            "metric": "cosine",
            "spec": {
                "serverless": {
                    "cloud": "aws",
                    "region": "us-east-1"
                }
            }
        });

        let resp = self
            .control_request(reqwest::Method::POST, "/indexes")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Pinecone create index failed: {e}"),
                source: Box::new(e),
            })?;

        // 409 means index already exists, which is fine
        if resp.status() == reqwest::StatusCode::CONFLICT {
            debug!("Pinecone: index '{name}' already exists");
            return Ok(());
        }

        check_response(resp).await?;
        debug!("Pinecone: created index '{name}'");
        Ok(())
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let ids: Vec<String> = (0..vectors.len())
            .map(|_| uuid::Uuid::new_v4().to_string())
            .collect();

        let pinecone_vectors: Vec<Value> = ids
            .iter()
            .zip(vectors.iter())
            .zip(payloads.iter())
            .map(|((id, vec), payload)| {
                json!({
                    "id": id,
                    "values": vec,
                    "metadata": Self::payload_to_metadata(payload)
                })
            })
            .collect();

        // Use the collection name as namespace
        let body = json!({
            "vectors": pinecone_vectors,
            "namespace": if col.is_empty() { &self.namespace } else { col }
        });

        let resp = self
            .data_request(reqwest::Method::POST, "/vectors/upsert")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Pinecone upsert failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Pinecone: upserted {} vectors into namespace '{col}'", ids.len());
        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let mut body = json!({
            "vector": query,
            "topK": limit,
            "includeMetadata": true,
            "namespace": if col.is_empty() { &self.namespace } else { col }
        });

        if let Some(filter) = filters {
            let pinecone_filter = super::rest_utils::filter_to_pinecone(filter)?;
            body["filter"] = pinecone_filter;
        }

        let resp = self
            .data_request(reqwest::Method::POST, "/query")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Pinecone query failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Pinecone query response parse error: {e}"),
            source: Box::new(e),
        })?;

        let matches = data["matches"].as_array();
        let mut results = Vec::new();

        if let Some(matches) = matches {
            for m in matches {
                let id = m["id"].as_str().unwrap_or_default().to_string();
                let score = m["score"].as_f64().unwrap_or(0.0);
                let payload: Payload = m["metadata"]
                    .as_object()
                    .map(|obj| obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                    .unwrap_or_default();
                results.push(VectorSearchResult { id, score, payload });
            }
        }

        Ok(results)
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        let body = json!({
            "ids": ids,
            "namespace": if col.is_empty() { &self.namespace } else { col }
        });

        let resp = self
            .data_request(reqwest::Method::POST, "/vectors/delete")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Pinecone delete failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Pinecone: deleted {} vectors from namespace '{col}'", ids.len());
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        let mut body = json!({
            "id": id,
            "namespace": if col.is_empty() { &self.namespace } else { col }
        });

        if let Some(v) = vector {
            body["values"] = json!(v);
        }
        if let Some(p) = payload {
            body["setMetadata"] = Self::payload_to_metadata(p);
        }

        let resp = self
            .data_request(reqwest::Method::POST, "/vectors/update")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Pinecone update failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Pinecone: updated vector '{id}' in namespace '{col}'");
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let resp = self
            .data_request(reqwest::Method::GET, "/vectors/fetch")
            .query(&[
                ("ids", id),
                ("namespace", if col.is_empty() { &self.namespace } else { col }),
            ])
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Pinecone fetch failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Pinecone fetch response parse error: {e}"),
            source: Box::new(e),
        })?;

        let vectors = &data["vectors"];
        if let Some(record) = vectors.get(id) {
            let vector: Option<Vec<f32>> = record["values"]
                .as_array()
                .map(|arr| arr.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect());
            let payload: Payload = record["metadata"]
                .as_object()
                .map(|obj| obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                .unwrap_or_default();

            Ok(Some(VectorRecord {
                id: id.to_string(),
                vector,
                payload,
            }))
        } else {
            Ok(None)
        }
    }

    async fn list(
        &self,
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        // Pinecone's list endpoint returns IDs only; we must then fetch each.
        // For filtered listing, we use a zero-vector query with filter.
        let ns = if col.is_empty() { &self.namespace } else { col };

        // Use list endpoint if no filters; use query with zero vector if filters present
        if let Some(filter) = filters {
            let pinecone_filter = super::rest_utils::filter_to_pinecone(filter)?;
            let top_k = limit.unwrap_or(100);

            // We need a dimension to create a zero vector; use 1 as a placeholder
            // In practice, the caller should ensure proper dimension.
            let body = json!({
                "vector": [],
                "topK": top_k,
                "includeMetadata": true,
                "includeValues": true,
                "namespace": ns,
                "filter": pinecone_filter
            });

            let resp = self
                .data_request(reqwest::Method::POST, "/query")
                .json(&body)
                .send()
                .await
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Pinecone list/query failed: {e}"),
                    source: Box::new(e),
                })?;

            let resp = check_response(resp).await?;
            let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
                message: format!("Pinecone list response parse error: {e}"),
                source: Box::new(e),
            })?;

            let matches = data["matches"].as_array();
            let mut records = Vec::new();
            if let Some(matches) = matches {
                for m in matches {
                    let id = m["id"].as_str().unwrap_or_default().to_string();
                    let vector: Option<Vec<f32>> = m["values"]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|v| v.as_f64().map(|x| x as f32))
                                .collect()
                        });
                    let payload: Payload = m["metadata"]
                        .as_object()
                        .map(|obj| obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                        .unwrap_or_default();
                    records.push(VectorRecord {
                        id,
                        vector,
                        payload,
                    });
                }
            }
            return Ok(records);
        }

        // No filters: use list endpoint
        let mut url = format!("/vectors/list?namespace={ns}");
        if let Some(lim) = limit {
            url.push_str(&format!("&limit={lim}"));
        }

        let resp = self
            .data_request(reqwest::Method::GET, &url)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Pinecone list failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Pinecone list response parse error: {e}"),
            source: Box::new(e),
        })?;

        // list returns {vectors: [{id: "..."}], ...}
        let vector_list = data["vectors"].as_array();
        let mut records = Vec::new();
        if let Some(vectors) = vector_list {
            for v in vectors {
                let id = v["id"].as_str().unwrap_or_default().to_string();
                records.push(VectorRecord {
                    id,
                    vector: None,
                    payload: Payload::new(),
                });
            }
        }

        Ok(records)
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        // In Pinecone, "collections" are indexes. List via control plane.
        let resp = self
            .control_request(reqwest::Method::GET, "/indexes")
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Pinecone list indexes failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Pinecone list indexes parse error: {e}"),
            source: Box::new(e),
        })?;

        let indexes = data["indexes"].as_array();
        Ok(indexes
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v["name"].as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default())
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        // Delete a Pinecone index via control plane
        let resp = self
            .control_request(reqwest::Method::DELETE, &format!("/indexes/{name}"))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Pinecone delete index failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            warn!("Pinecone: index '{name}' not found during delete");
            return Ok(());
        }

        check_response(resp).await?;
        debug!("Pinecone: deleted index '{name}'");
        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        // Describe index via control plane
        let resp = self
            .control_request(reqwest::Method::GET, &format!("/indexes/{name}"))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Pinecone describe index failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Pinecone describe index parse error: {e}"),
            source: Box::new(e),
        })?;

        let dimension = data["dimension"].as_u64().unwrap_or(0) as usize;

        // Get stats from data plane for vector count
        let stats_resp = self
            .data_request(reqwest::Method::POST, "/describe_index_stats")
            .json(&json!({}))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Pinecone index stats failed: {e}"),
                source: Box::new(e),
            })?;

        let count = if stats_resp.status().is_success() {
            let stats: Value = stats_resp.json().await.unwrap_or(json!({}));
            stats["totalVectorCount"].as_u64().unwrap_or(0)
        } else {
            0
        };

        Ok(CollectionInfo {
            name: name.to_string(),
            dimension,
            count,
        })
    }

    async fn reset(&self) -> Result<()> {
        // Delete all vectors in the default namespace
        let body = json!({
            "deleteAll": true,
            "namespace": &self.namespace
        });

        let resp = self
            .data_request(reqwest::Method::POST, "/vectors/delete")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Pinecone reset (delete all) failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Pinecone: reset (deleted all vectors in namespace)");
        Ok(())
    }
}
