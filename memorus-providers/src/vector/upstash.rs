//! Upstash Vector VectorStore implementation via REST API.
//!
//! Upstash Vector is a serverless vector database with a pure REST API.
//! Authentication via `Authorization: Bearer <token>`.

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

/// Upstash Vector-backed VectorStore using REST API.
pub struct UpstashVectorStore {
    client: Client,
    /// Upstash Vector endpoint (e.g. `https://xxxx-us1-vector.upstash.io`)
    base_url: String,
    /// Bearer token for authentication
    token: String,
    /// Namespace (optional, for multi-tenant isolation)
    namespace: String,
}

impl UpstashVectorStore {
    /// Create a new UpstashVectorStore.
    /// `config.url` is the Upstash Vector endpoint URL.
    /// `config.api_key` is the REST API token.
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let base_url = config
            .url
            .clone()
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Upstash requires 'url' (endpoint URL)".to_string(),
            })?
            .trim_end_matches('/')
            .to_string();

        let token = config
            .api_key
            .clone()
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Upstash requires 'api_key' (REST token)".to_string(),
            })?;

        let namespace = config
            .extra
            .get("namespace")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let client = default_http_client()?;

        Ok(Self {
            client,
            base_url,
            token,
            namespace,
        })
    }

    /// Build URL with optional namespace path segment.
    fn api_url(&self, path: &str) -> String {
        if self.namespace.is_empty() {
            format!("{}/{}", self.base_url, path)
        } else {
            format!("{}/{}/{}", self.base_url, path, self.namespace)
        }
    }

    /// Add Bearer auth header.
    fn auth(
        &self,
        builder: reqwest::RequestBuilder,
    ) -> reqwest::RequestBuilder {
        builder.header("Authorization", format!("Bearer {}", self.token))
    }
}

/// Convert a FilterExpression to Upstash metadata filter string (SQL-like syntax).
pub(crate) fn filter_to_upstash(
    filter: &FilterExpression,
) -> Result<String> {
    use memorus_core::filter::{CompareOp, FilterExpression as FE};

    match filter {
        FE::And(exprs) => {
            let parts: Vec<String> = exprs
                .iter()
                .map(filter_to_upstash)
                .collect::<Result<_>>()?;
            Ok(parts.join(" AND "))
        }
        FE::Or(exprs) => {
            let parts: Vec<String> = exprs
                .iter()
                .map(filter_to_upstash)
                .collect::<Result<_>>()?;
            Ok(format!("({})", parts.join(" OR ")))
        }
        FE::Not(expr) => {
            let inner = filter_to_upstash(expr)?;
            Ok(format!("NOT ({inner})"))
        }
        FE::Comparison { field, op, value } => {
            let val_str = value_to_upstash(value);
            let op_str = match op {
                CompareOp::Eq => "=",
                CompareOp::Ne => "!=",
                CompareOp::Gt => ">",
                CompareOp::Gte => ">=",
                CompareOp::Lt => "<",
                CompareOp::Lte => "<=",
                CompareOp::In => {
                    return Ok(format!("{field} IN {val_str}"));
                }
                CompareOp::Nin => {
                    return Ok(format!("{field} NOT IN {val_str}"));
                }
                CompareOp::Contains => {
                    return Ok(format!("{field} GLOB '*{val_str}*'"));
                }
                CompareOp::IContains => {
                    return Ok(format!("{field} GLOB '*{val_str}*'"));
                }
            };
            Ok(format!("{field} {op_str} {val_str}"))
        }
    }
}

/// Format a JSON value for Upstash filter syntax.
fn value_to_upstash(value: &Value) -> String {
    match value {
        Value::String(s) => format!("'{s}'"),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        Value::Array(arr) => {
            let items: Vec<String> = arr.iter().map(value_to_upstash).collect();
            format!("({})", items.join(", "))
        }
        Value::Object(_) => value.to_string(),
    }
}

#[async_trait]
impl VectorStore for UpstashVectorStore {
    async fn create_col(&self, _name: &str, _dimension: usize) -> Result<()> {
        // Upstash Vector databases are created via the Upstash console.
        // Verify connectivity by calling the info endpoint.
        let url = self.api_url("info");
        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Upstash create_col check failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Upstash: vector database is accessible");
        Ok(())
    }

    async fn insert(
        &self,
        _col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let url = self.api_url("upsert");

        let mut items = Vec::with_capacity(vectors.len());
        let mut ids = Vec::with_capacity(vectors.len());

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();

            // Upstash stores metadata alongside the vector
            let mut metadata = payload.clone();
            // Ensure content is in metadata
            if !metadata.contains_key("content") {
                metadata.insert(
                    "content".to_string(),
                    Value::String(String::new()),
                );
            }

            items.push(json!({
                "id": id,
                "vector": vec,
                "metadata": metadata,
            }));
            ids.push(id);
        }

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&items)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Upstash insert failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Upstash: upserted {} vectors", ids.len());
        Ok(ids)
    }

    async fn search(
        &self,
        _col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let url = self.api_url("query");

        let mut body = json!({
            "vector": query,
            "topK": limit,
            "includeMetadata": true,
        });

        if let Some(filter) = filters {
            let filter_str = filter_to_upstash(filter)?;
            body["filter"] = Value::String(filter_str);
        }

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Upstash search failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Upstash search response parse error: {e}"),
            source: Box::new(e),
        })?;

        // Upstash returns: { result: [{ id, score, metadata }] }
        let results = data["result"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .map(|item| {
                        let id = item["id"].as_str().unwrap_or_default().to_string();
                        let score = item["score"].as_f64().unwrap_or(0.0);
                        let payload: Payload = item
                            .get("metadata")
                            .and_then(|v| serde_json::from_value(v.clone()).ok())
                            .unwrap_or_default();
                        VectorSearchResult { id, score, payload }
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(results)
    }

    async fn delete(&self, _col: &str, ids: &[String]) -> Result<()> {
        let url = self.api_url("delete");

        let body = json!(ids);

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Upstash delete failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Upstash: deleted {} vectors", ids.len());
        Ok(())
    }

    async fn update(
        &self,
        _col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        // Upstash uses upsert for updates
        let url = self.api_url("upsert");

        let mut item = json!({ "id": id });

        if let Some(v) = vector {
            item["vector"] = json!(v);
        }
        if let Some(p) = payload {
            item["metadata"] = serde_json::to_value(p)?;
        }

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&json!([item]))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Upstash update failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Upstash: updated vector '{id}'");
        Ok(())
    }

    async fn get(&self, _col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let url = format!("{}/fetch/{}", self.base_url, id);

        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Upstash get failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Upstash get response parse error: {e}"),
            source: Box::new(e),
        })?;

        // Upstash returns: { result: { id, vector, metadata } } or null
        if data["result"].is_null() {
            return Ok(None);
        }

        let result = &data["result"];
        let vector: Option<Vec<f32>> = result["vector"]
            .as_array()
            .map(|arr| arr.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect());
        let payload: Payload = result
            .get("metadata")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();

        Ok(Some(VectorRecord {
            id: id.to_string(),
            vector,
            payload,
        }))
    }

    async fn list(
        &self,
        _col: &str,
        _filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        // Upstash has a range/list endpoint
        let url = self.api_url("range");

        let num = limit.unwrap_or(100);
        let body = json!({
            "cursor": "0",
            "limit": num,
            "includeMetadata": true,
            "includeVectors": true,
        });

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Upstash list failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Upstash list response parse error: {e}"),
            source: Box::new(e),
        })?;

        let records = data["result"]["vectors"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .map(|item| {
                        let id = item["id"].as_str().unwrap_or_default().to_string();
                        let vector: Option<Vec<f32>> = item["vector"]
                            .as_array()
                            .map(|a| {
                                a.iter()
                                    .filter_map(|v| v.as_f64().map(|x| x as f32))
                                    .collect()
                            });
                        let payload: Payload = item
                            .get("metadata")
                            .and_then(|v| serde_json::from_value(v.clone()).ok())
                            .unwrap_or_default();
                        VectorRecord {
                            id,
                            vector,
                            payload,
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(records)
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        // Upstash Vector does not have a concept of collections/indexes within a database.
        // Return the namespace or a default name.
        if self.namespace.is_empty() {
            Ok(vec!["default".to_string()])
        } else {
            Ok(vec![self.namespace.clone()])
        }
    }

    async fn delete_col(&self, _name: &str) -> Result<()> {
        // Upstash doesn't support deleting namespaces via REST.
        // Reset all vectors instead.
        let url = self.api_url("reset");
        let resp = self
            .auth(self.client.post(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Upstash delete_col (reset) failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            warn!("Upstash: reset endpoint not available");
            return Ok(());
        }

        check_response(resp).await?;
        debug!("Upstash: reset namespace");
        Ok(())
    }

    async fn col_info(&self, _name: &str) -> Result<CollectionInfo> {
        let url = self.api_url("info");

        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Upstash col_info failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Upstash col_info parse error: {e}"),
            source: Box::new(e),
        })?;

        let result = &data["result"];
        let dimension = result["dimension"].as_u64().unwrap_or(0) as usize;
        let count = result["vectorCount"].as_u64().unwrap_or(0);
        let name = if self.namespace.is_empty() {
            "default".to_string()
        } else {
            self.namespace.clone()
        };

        Ok(CollectionInfo {
            name,
            dimension,
            count,
        })
    }

    async fn reset(&self) -> Result<()> {
        let url = self.api_url("reset");
        let resp = self
            .auth(self.client.post(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Upstash reset failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Upstash: reset complete");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_filter_to_upstash_eq() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::Eq,
            value: Value::String("rust".to_string()),
        };
        let result = filter_to_upstash(&filter).unwrap();
        assert_eq!(result, "tag = 'rust'");
    }

    #[test]
    fn test_filter_to_upstash_gt() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Gt,
            value: Value::Number(serde_json::Number::from_f64(0.5).unwrap()),
        };
        let result = filter_to_upstash(&filter).unwrap();
        assert_eq!(result, "score > 0.5");
    }

    #[test]
    fn test_filter_to_upstash_and() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::And(vec![
            FilterExpression::Comparison {
                field: "a".to_string(),
                op: CompareOp::Eq,
                value: Value::Number(1.into()),
            },
            FilterExpression::Comparison {
                field: "b".to_string(),
                op: CompareOp::Gt,
                value: Value::Number(2.into()),
            },
        ]);
        let result = filter_to_upstash(&filter).unwrap();
        assert_eq!(result, "a = 1 AND b > 2");
    }

    #[test]
    fn test_filter_to_upstash_or() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Or(vec![
            FilterExpression::Comparison {
                field: "x".to_string(),
                op: CompareOp::Eq,
                value: Value::String("a".to_string()),
            },
            FilterExpression::Comparison {
                field: "y".to_string(),
                op: CompareOp::Eq,
                value: Value::String("b".to_string()),
            },
        ]);
        let result = filter_to_upstash(&filter).unwrap();
        assert_eq!(result, "(x = 'a' OR y = 'b')");
    }

    #[test]
    fn test_filter_to_upstash_not() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "active".to_string(),
            op: CompareOp::Eq,
            value: Value::Bool(true),
        }));
        let result = filter_to_upstash(&filter).unwrap();
        assert_eq!(result, "NOT (active = true)");
    }

    #[test]
    fn test_filter_to_upstash_in() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::In,
            value: Value::Array(vec![
                Value::String("rust".to_string()),
                Value::String("python".to_string()),
            ]),
        };
        let result = filter_to_upstash(&filter).unwrap();
        assert_eq!(result, "tag IN ('rust', 'python')");
    }

    #[test]
    fn test_filter_to_upstash_contains() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::Contains,
            value: Value::String("test".to_string()),
        };
        let result = filter_to_upstash(&filter).unwrap();
        assert_eq!(result, "content GLOB '*'test'*'");
    }

    #[test]
    fn test_upstash_new_missing_url() {
        let config = VectorStoreConfig {
            provider: "upstash".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: Some("token".to_string()),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let result = UpstashVectorStore::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_upstash_new_missing_token() {
        let config = VectorStoreConfig {
            provider: "upstash".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://example.upstash.io".to_string()),
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let result = UpstashVectorStore::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_upstash_new_success() {
        let config = VectorStoreConfig {
            provider: "upstash".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://example.upstash.io".to_string()),
            api_key: Some("token-xxx".to_string()),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let store = UpstashVectorStore::new(&config).unwrap();
        assert_eq!(store.base_url, "https://example.upstash.io");
        assert!(store.namespace.is_empty());
    }

    #[test]
    fn test_upstash_new_with_namespace() {
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "namespace".to_string(),
            Value::String("my-ns".to_string()),
        );
        let config = VectorStoreConfig {
            provider: "upstash".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://example.upstash.io".to_string()),
            api_key: Some("token-xxx".to_string()),
            path: None,
            embedding_dims: None,
            extra,
        };
        let store = UpstashVectorStore::new(&config).unwrap();
        assert_eq!(store.namespace, "my-ns");
    }

    #[tokio::test]
    #[ignore]
    async fn test_upstash_integration() {
        // Requires a real Upstash Vector instance
        let config = VectorStoreConfig {
            provider: "upstash".to_string(),
            collection_name: "test".to_string(),
            url: std::env::var("UPSTASH_VECTOR_URL").ok(),
            api_key: std::env::var("UPSTASH_VECTOR_TOKEN").ok(),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };

        let store = UpstashVectorStore::new(&config).unwrap();
        store.create_col("", 384).await.unwrap();

        let vecs = vec![vec![0.1_f32; 384]];
        let payloads = vec![{
            let mut p = Payload::new();
            p.insert("content".to_string(), Value::String("test".to_string()));
            p
        }];
        let ids = store.insert("", &vecs, &payloads).await.unwrap();
        assert_eq!(ids.len(), 1);

        let results = store.search("", &vec![0.1_f32; 384], 5, None).await.unwrap();
        assert!(!results.is_empty());

        store.delete("", &ids).await.unwrap();
    }
}
