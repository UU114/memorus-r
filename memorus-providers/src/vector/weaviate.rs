//! Weaviate VectorStore implementation via REST + GraphQL API.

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

const DEFAULT_WEAVIATE_URL: &str = "http://localhost:8080";

/// Weaviate-backed VectorStore communicating via REST + GraphQL API.
///
/// Configuration:
/// - `config.url`: Weaviate server URL (default: `http://localhost:8080`)
/// - `config.api_key`: Bearer token for authentication (optional)
pub struct WeaviateVectorStore {
    client: Client,
    base_url: String,
    /// Optional bearer token for authentication
    api_key: Option<String>,
}

impl WeaviateVectorStore {
    /// Create a new WeaviateVectorStore from the given config.
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let base_url = config
            .url
            .clone()
            .unwrap_or_else(|| DEFAULT_WEAVIATE_URL.to_string())
            .trim_end_matches('/')
            .to_string();

        let api_key = config.api_key.clone();
        let client = default_http_client()?;

        Ok(Self {
            client,
            base_url,
            api_key,
        })
    }

    /// Build a request with authentication if configured.
    fn request(&self, method: reqwest::Method, path: &str) -> reqwest::RequestBuilder {
        let mut builder = self
            .client
            .request(method, format!("{}{}", self.base_url, path))
            .header("Content-Type", "application/json");

        if let Some(ref key) = self.api_key {
            builder = builder.header("Authorization", format!("Bearer {key}"));
        }

        builder
    }

    /// Convert a collection name to a Weaviate class name (capitalize first letter).
    fn to_class_name(name: &str) -> String {
        let mut chars = name.chars();
        match chars.next() {
            None => String::new(),
            Some(c) => c.to_uppercase().to_string() + chars.as_str(),
        }
    }

    /// Ensure an ID is in UUID format for Weaviate.
    /// If the id is already a valid UUID, use it directly; otherwise use it as-is
    /// (Weaviate accepts UUID strings).
    fn to_weaviate_id(id: &str) -> String {
        // If already a valid UUID, return as-is
        if uuid::Uuid::parse_str(id).is_ok() {
            id.to_string()
        } else {
            // Generate a deterministic UUID from the string using a simple hash approach
            // by creating a UUID v4-like value from a hash of the input
            use std::collections::hash_map::DefaultHasher;
            use std::hash::{Hash, Hasher};
            let mut hasher = DefaultHasher::new();
            id.hash(&mut hasher);
            let h1 = hasher.finish();
            id.len().hash(&mut hasher);
            let h2 = hasher.finish();
            // Format as UUID: 8-4-4-4-12
            format!(
                "{:08x}-{:04x}-4{:03x}-{:04x}-{:012x}",
                (h1 >> 32) as u32,
                (h1 >> 16) as u16,
                (h1 & 0x0FFF) as u16,
                ((h2 >> 48) as u16 & 0x3FFF) | 0x8000,
                h2 & 0xFFFF_FFFF_FFFF
            )
        }
    }
}

#[async_trait]
impl VectorStore for WeaviateVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        let class_name = Self::to_class_name(name);

        let body = json!({
            "class": class_name,
            "vectorizer": "none",
            "properties": [
                {
                    "name": "_payload",
                    "dataType": ["text"],
                    "description": "JSON-encoded payload metadata"
                }
            ],
            "vectorIndexConfig": {
                "distance": "cosine",
                "ef": 256,
                "maxConnections": 64
            }
        });

        let resp = self
            .request(reqwest::Method::POST, "/v1/schema")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Weaviate create class failed: {e}"),
                source: Box::new(e),
            })?;

        // 422 often means the class already exists
        if resp.status() == reqwest::StatusCode::UNPROCESSABLE_ENTITY {
            let body_text = resp.text().await.unwrap_or_default();
            if body_text.contains("already exists") {
                debug!("Weaviate: class '{class_name}' already exists");
                return Ok(());
            }
            return Err(MemoryError::StorageError {
                message: format!("Weaviate create class error: {body_text}"),
                source: Box::new(std::io::Error::other(body_text)),
            });
        }

        check_response(resp).await?;
        let _ = dimension; // Weaviate infers dimension from the first vector
        debug!("Weaviate: created class '{class_name}'");
        Ok(())
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let class_name = Self::to_class_name(col);
        let mut ids = Vec::with_capacity(vectors.len());

        // Use batch API for efficiency
        let objects: Vec<Value> = vectors
            .iter()
            .zip(payloads.iter())
            .map(|(vec, payload)| {
                let id = uuid::Uuid::new_v4().to_string();
                ids.push(id.clone());

                // Store payload as a JSON string in _payload property
                let payload_str = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());

                // Convert f32 vector to f64 for JSON
                let vector_f64: Vec<f64> = vec.iter().map(|&x| x as f64).collect();

                json!({
                    "class": class_name,
                    "id": id,
                    "properties": {
                        "_payload": payload_str
                    },
                    "vector": vector_f64
                })
            })
            .collect();

        let body = json!({ "objects": objects });

        let resp = self
            .request(reqwest::Method::POST, "/v1/batch/objects")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Weaviate batch insert failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        // Check for per-object errors in response
        let response_data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Weaviate batch insert response parse error: {e}"),
            source: Box::new(e),
        })?;

        if let Some(results) = response_data.as_array() {
            for (i, result) in results.iter().enumerate() {
                if let Some(errors) = result["result"]["errors"].as_array() {
                    if !errors.is_empty() {
                        warn!(
                            "Weaviate: batch insert object {} had errors: {:?}",
                            i, errors
                        );
                    }
                }
            }
        }

        debug!("Weaviate: inserted {} objects into class '{class_name}'", ids.len());
        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let class_name = Self::to_class_name(col);
        let vector_f64: Vec<f64> = query.iter().map(|&x| x as f64).collect();

        // Build the GraphQL nearVector query
        let mut where_clause = String::new();
        if let Some(filter) = filters {
            let weaviate_filter = super::rest_utils::filter_to_weaviate(filter)?;
            where_clause = format!(", where: {}", serde_json::to_string(&weaviate_filter).unwrap_or_default());
        }

        let graphql = format!(
            r#"{{
                Get {{
                    {class_name}(
                        nearVector: {{ vector: {vector} }}
                        limit: {limit}
                        {where_filter}
                    ) {{
                        _additional {{
                            id
                            distance
                        }}
                        _payload
                    }}
                }}
            }}"#,
            vector = serde_json::to_string(&vector_f64).unwrap(),
            where_filter = where_clause,
        );

        let body = json!({ "query": graphql });

        let resp = self
            .request(reqwest::Method::POST, "/v1/graphql")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Weaviate search failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Weaviate search response parse error: {e}"),
            source: Box::new(e),
        })?;

        // Check for GraphQL errors
        if let Some(errors) = data["errors"].as_array() {
            if !errors.is_empty() {
                let msg = errors
                    .iter()
                    .map(|e| e["message"].as_str().unwrap_or("unknown"))
                    .collect::<Vec<_>>()
                    .join("; ");
                return Err(MemoryError::StorageError {
                    message: format!("Weaviate GraphQL errors: {msg}"),
                    source: Box::new(std::io::Error::other(msg)),
                });
            }
        }

        let results_data = &data["data"]["Get"][&class_name];
        let mut results = Vec::new();

        if let Some(arr) = results_data.as_array() {
            for item in arr {
                let id = item["_additional"]["id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                let distance = item["_additional"]["distance"].as_f64().unwrap_or(1.0);
                // Convert distance to score: 1.0 - distance for cosine
                let score = 1.0 - distance;

                // Parse payload from _payload property
                let payload: Payload = item["_payload"]
                    .as_str()
                    .and_then(|s| serde_json::from_str(s).ok())
                    .unwrap_or_default();

                results.push(VectorSearchResult { id, score, payload });
            }
        }

        Ok(results)
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        let class_name = Self::to_class_name(col);

        // Weaviate deletes one object at a time via REST
        for id in ids {
            let weaviate_id = Self::to_weaviate_id(id);
            let resp = self
                .request(
                    reqwest::Method::DELETE,
                    &format!("/v1/objects/{class_name}/{weaviate_id}"),
                )
                .send()
                .await
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Weaviate delete object failed: {e}"),
                    source: Box::new(e),
                })?;

            // 404 is fine for idempotent delete
            if resp.status() != reqwest::StatusCode::NOT_FOUND {
                check_response(resp).await?;
            }
        }

        debug!("Weaviate: deleted {} objects from class '{class_name}'", ids.len());
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        let class_name = Self::to_class_name(col);
        let weaviate_id = Self::to_weaviate_id(id);

        // First get the existing object if we need to merge
        let mut body = json!({});

        if let Some(p) = payload {
            let payload_str = serde_json::to_string(p).unwrap_or_else(|_| "{}".to_string());
            body["properties"] = json!({ "_payload": payload_str });
        }

        if let Some(v) = vector {
            let vector_f64: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            body["vector"] = json!(vector_f64);
        }

        let resp = self
            .request(
                reqwest::Method::PATCH,
                &format!("/v1/objects/{class_name}/{weaviate_id}"),
            )
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Weaviate update object failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Weaviate: updated object '{id}' in class '{class_name}'");
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let class_name = Self::to_class_name(col);
        let weaviate_id = Self::to_weaviate_id(id);

        let resp = self
            .request(
                reqwest::Method::GET,
                &format!(
                    "/v1/objects/{class_name}/{weaviate_id}?include=vector"
                ),
            )
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Weaviate get object failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Weaviate get response parse error: {e}"),
            source: Box::new(e),
        })?;

        let payload: Payload = data["properties"]["_payload"]
            .as_str()
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or_default();

        let vector: Option<Vec<f32>> = data["vector"]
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
        let class_name = Self::to_class_name(col);
        let limit_val = limit.unwrap_or(100);

        let mut where_clause = String::new();
        if let Some(filter) = filters {
            let weaviate_filter = super::rest_utils::filter_to_weaviate(filter)?;
            where_clause = format!(
                ", where: {}",
                serde_json::to_string(&weaviate_filter).unwrap_or_default()
            );
        }

        let graphql = format!(
            r#"{{
                Get {{
                    {class_name}(
                        limit: {limit_val}
                        {where_filter}
                    ) {{
                        _additional {{
                            id
                            vector
                        }}
                        _payload
                    }}
                }}
            }}"#,
            where_filter = where_clause,
        );

        let body = json!({ "query": graphql });

        let resp = self
            .request(reqwest::Method::POST, "/v1/graphql")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Weaviate list failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Weaviate list response parse error: {e}"),
            source: Box::new(e),
        })?;

        let results_data = &data["data"]["Get"][&class_name];
        let mut records = Vec::new();

        if let Some(arr) = results_data.as_array() {
            for item in arr {
                let id = item["_additional"]["id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                let vector: Option<Vec<f32>> = item["_additional"]["vector"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_f64().map(|x| x as f32))
                            .collect()
                    });
                let payload: Payload = item["_payload"]
                    .as_str()
                    .and_then(|s| serde_json::from_str(s).ok())
                    .unwrap_or_default();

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
        let resp = self
            .request(reqwest::Method::GET, "/v1/schema")
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Weaviate list schema failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Weaviate list schema parse error: {e}"),
            source: Box::new(e),
        })?;

        let classes = data["classes"].as_array();
        Ok(classes
            .map(|arr| {
                arr.iter()
                    .filter_map(|c| c["class"].as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default())
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let class_name = Self::to_class_name(name);

        let resp = self
            .request(reqwest::Method::DELETE, &format!("/v1/schema/{class_name}"))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Weaviate delete class failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            warn!("Weaviate: class '{class_name}' not found during delete");
            return Ok(());
        }

        check_response(resp).await?;
        debug!("Weaviate: deleted class '{class_name}'");
        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let class_name = Self::to_class_name(name);

        // Get class schema
        let resp = self
            .request(reqwest::Method::GET, &format!("/v1/schema/{class_name}"))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Weaviate class info failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            return Err(MemoryError::NotFound {
                id: format!("class:{class_name}"),
            });
        }

        check_response(resp).await?;

        // Get count via Aggregate GraphQL query
        let graphql = format!(
            r#"{{
                Aggregate {{
                    {class_name} {{
                        meta {{
                            count
                        }}
                    }}
                }}
            }}"#
        );

        let body = json!({ "query": graphql });
        let count_resp = self
            .request(reqwest::Method::POST, "/v1/graphql")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Weaviate aggregate count failed: {e}"),
                source: Box::new(e),
            })?;

        let count = if count_resp.status().is_success() {
            let data: Value = count_resp.json().await.unwrap_or(json!({}));
            data["data"]["Aggregate"][&class_name][0]["meta"]["count"]
                .as_u64()
                .unwrap_or(0)
        } else {
            0
        };

        // Weaviate infers dimension; we report 0 as it's not directly exposed in schema
        Ok(CollectionInfo {
            name: name.to_string(),
            dimension: 0,
            count,
        })
    }

    async fn reset(&self) -> Result<()> {
        let cols = self.list_cols().await?;
        for col in cols {
            self.delete_col(&col).await?;
        }
        debug!("Weaviate: reset complete (deleted all classes)");
        Ok(())
    }
}
