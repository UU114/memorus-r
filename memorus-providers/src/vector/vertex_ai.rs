//! Vertex AI Vector Search VectorStore implementation via REST API.
//!
//! Uses the `aiplatform.googleapis.com/v1` API for vector similarity search.
//! Authentication via Google Service Account JSON → OAuth2 Bearer token.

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

/// Vertex AI Vector Search-backed VectorStore using REST API.
pub struct VertexAiVectorStore {
    client: Client,
    /// Project ID (e.g. `my-gcp-project`)
    project_id: String,
    /// Location (e.g. `us-central1`)
    location: String,
    /// Index endpoint ID for deployed index queries
    index_endpoint_id: String,
    /// Deployed index ID within the endpoint
    deployed_index_id: String,
    /// Index ID for management operations (upsert, delete)
    index_id: String,
    /// OAuth2 Bearer token for authentication
    bearer_token: String,
}

impl VertexAiVectorStore {
    /// Create a new VertexAiVectorStore.
    ///
    /// Config fields:
    /// - `api_key`: OAuth2 bearer token (or service account token)
    /// - `extra.project_id`: GCP project ID
    /// - `extra.location`: GCP region (default: `us-central1`)
    /// - `extra.index_endpoint_id`: Index endpoint resource ID
    /// - `extra.deployed_index_id`: Deployed index ID (for search)
    /// - `extra.index_id`: Index resource ID (for upsert/delete)
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let bearer_token = config
            .api_key
            .clone()
            .or_else(|| std::env::var("GOOGLE_API_KEY").ok())
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Vertex AI requires 'api_key' (OAuth2 bearer token)".to_string(),
            })?;

        let project_id = config
            .extra
            .get("project_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("GOOGLE_CLOUD_PROJECT").ok())
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Vertex AI requires extra.project_id or GOOGLE_CLOUD_PROJECT env var"
                    .to_string(),
            })?;

        let location = config
            .extra
            .get("location")
            .and_then(|v| v.as_str())
            .unwrap_or("us-central1")
            .to_string();

        let index_endpoint_id = config
            .extra
            .get("index_endpoint_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let deployed_index_id = config
            .extra
            .get("deployed_index_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let index_id = config
            .extra
            .get("index_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let client = default_http_client()?;

        Ok(Self {
            client,
            project_id,
            location,
            index_endpoint_id,
            deployed_index_id,
            index_id,
            bearer_token,
        })
    }

    /// Base URL for the AI Platform API.
    fn api_base(&self) -> String {
        format!(
            "https://{}-aiplatform.googleapis.com/v1",
            self.location
        )
    }

    /// Index resource name for management operations.
    fn index_resource(&self) -> String {
        format!(
            "projects/{}/locations/{}/indexes/{}",
            self.project_id, self.location, self.index_id
        )
    }

    /// Index endpoint resource name.
    fn index_endpoint_resource(&self) -> String {
        format!(
            "projects/{}/locations/{}/indexEndpoints/{}",
            self.project_id, self.location, self.index_endpoint_id
        )
    }

    /// Add Bearer auth header.
    fn auth(&self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        builder.header("Authorization", format!("Bearer {}", self.bearer_token))
    }
}

/// Convert a FilterExpression to Vertex AI restricts format (namespace-based).
///
/// Vertex AI Vector Search uses "restricts" for filtering, which are namespace-value pairs.
/// We map field comparisons to restricts where possible.
pub(crate) fn filter_to_vertex_ai(
    filter: &FilterExpression,
) -> Result<Vec<Value>> {
    use memorus_core::filter::{CompareOp, FilterExpression as FE};

    match filter {
        FE::And(exprs) => {
            let mut restricts = Vec::new();
            for expr in exprs {
                restricts.extend(filter_to_vertex_ai(expr)?);
            }
            Ok(restricts)
        }
        FE::Or(_) => {
            // Vertex AI restricts don't directly support OR at top level.
            // We include deny_list semantics as best-effort.
            warn!("Vertex AI: OR filters are not directly supported; ignoring");
            Ok(Vec::new())
        }
        FE::Not(expr) => {
            // Map Not(Comparison) to deny_list
            match expr.as_ref() {
                FE::Comparison {
                    field,
                    op: CompareOp::Eq,
                    value,
                } => {
                    let vals = value_to_vertex_strings(value);
                    Ok(vec![json!({
                        "namespace": field,
                        "denyList": vals,
                    })])
                }
                FE::Comparison {
                    field,
                    op: CompareOp::In,
                    value,
                } => {
                    let vals = value_to_vertex_strings(value);
                    Ok(vec![json!({
                        "namespace": field,
                        "denyList": vals,
                    })])
                }
                _ => {
                    warn!("Vertex AI: complex NOT expressions are not supported; ignoring");
                    Ok(Vec::new())
                }
            }
        }
        FE::Comparison { field, op, value } => match op {
            CompareOp::Eq | CompareOp::In => {
                let vals = value_to_vertex_strings(value);
                Ok(vec![json!({
                    "namespace": field,
                    "allowList": vals,
                })])
            }
            CompareOp::Ne | CompareOp::Nin => {
                let vals = value_to_vertex_strings(value);
                Ok(vec![json!({
                    "namespace": field,
                    "denyList": vals,
                })])
            }
            _ => {
                warn!("Vertex AI: operator {op:?} not supported for restricts; ignoring");
                Ok(Vec::new())
            }
        },
    }
}

/// Convert a JSON value to a list of string values for Vertex AI restricts.
fn value_to_vertex_strings(value: &Value) -> Vec<String> {
    match value {
        Value::Array(arr) => arr.iter().map(value_to_string).collect(),
        other => vec![value_to_string(other)],
    }
}

/// Convert a single JSON value to string.
fn value_to_string(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        other => other.to_string(),
    }
}

#[async_trait]
impl VectorStore for VertexAiVectorStore {
    async fn create_col(&self, _name: &str, dimension: usize) -> Result<()> {
        // Vertex AI indexes are created via the API or console.
        // Verify the index exists by getting its metadata.
        if self.index_id.is_empty() {
            debug!("Vertex AI: no index_id configured, skipping create_col verification");
            return Ok(());
        }

        let url = format!(
            "{}/{}",
            self.api_base(),
            self.index_resource()
        );

        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Vertex AI create_col check failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!(
            "Vertex AI: index '{}' accessible, dimension={dimension}",
            self.index_id
        );
        Ok(())
    }

    async fn insert(
        &self,
        _col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let url = format!(
            "{}/{}:upsertDatapoints",
            self.api_base(),
            self.index_resource()
        );

        let mut datapoints = Vec::with_capacity(vectors.len());
        let mut ids = Vec::with_capacity(vectors.len());

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();

            // Convert payload to restricts for filtering
            let restricts: Vec<Value> = payload
                .iter()
                .map(|(k, v)| {
                    json!({
                        "namespace": k,
                        "allowList": value_to_vertex_strings(v),
                    })
                })
                .collect();

            datapoints.push(json!({
                "datapointId": id,
                "featureVector": vec,
                "restricts": restricts,
            }));
            ids.push(id);
        }

        let body = json!({ "datapoints": datapoints });

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Vertex AI insert failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Vertex AI: upserted {} datapoints", ids.len());
        Ok(ids)
    }

    async fn search(
        &self,
        _col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let url = format!(
            "{}/{}:findNeighbors",
            self.api_base(),
            self.index_endpoint_resource()
        );

        let mut query_obj = json!({
            "datapoint": {
                "featureVector": query,
            },
            "neighborCount": limit,
        });

        if let Some(filter) = filters {
            let restricts = filter_to_vertex_ai(filter)?;
            if !restricts.is_empty() {
                query_obj["datapoint"]["restricts"] = json!(restricts);
            }
        }

        let body = json!({
            "deployedIndexId": self.deployed_index_id,
            "queries": [query_obj],
        });

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Vertex AI search failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Vertex AI search response parse error: {e}"),
            source: Box::new(e),
        })?;

        // Response: { nearestNeighbors: [{ neighbors: [{ datapoint: { datapointId }, distance }] }] }
        let results = data["nearestNeighbors"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|nn| nn["neighbors"].as_array())
            .map(|neighbors| {
                neighbors
                    .iter()
                    .map(|n| {
                        let id = n["datapoint"]["datapointId"]
                            .as_str()
                            .unwrap_or_default()
                            .to_string();
                        let distance = n["distance"].as_f64().unwrap_or(0.0);
                        // Convert distance to similarity score (1 - distance for cosine)
                        let score = 1.0 - distance;
                        let payload = Payload::new();
                        VectorSearchResult { id, score, payload }
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(results)
    }

    async fn delete(&self, _col: &str, ids: &[String]) -> Result<()> {
        let url = format!(
            "{}/{}:removeDatapoints",
            self.api_base(),
            self.index_resource()
        );

        let body = json!({ "datapointIds": ids });

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Vertex AI delete failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Vertex AI: removed {} datapoints", ids.len());
        Ok(())
    }

    async fn update(
        &self,
        _col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        // Vertex AI uses upsert for updates
        let url = format!(
            "{}/{}:upsertDatapoints",
            self.api_base(),
            self.index_resource()
        );

        let mut datapoint = json!({ "datapointId": id });

        if let Some(v) = vector {
            datapoint["featureVector"] = json!(v);
        }
        if let Some(p) = payload {
            let restricts: Vec<Value> = p
                .iter()
                .map(|(k, v)| {
                    json!({
                        "namespace": k,
                        "allowList": value_to_vertex_strings(v),
                    })
                })
                .collect();
            datapoint["restricts"] = json!(restricts);
        }

        let body = json!({ "datapoints": [datapoint] });

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Vertex AI update failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Vertex AI: updated datapoint '{id}'");
        Ok(())
    }

    async fn get(&self, _col: &str, id: &str) -> Result<Option<VectorRecord>> {
        // Vertex AI doesn't have a direct get-by-ID API.
        // We use readIndexDatapoints for batch retrieval.
        let url = format!(
            "{}/{}:readIndexDatapoints",
            self.api_base(),
            self.index_resource()
        );

        let body = json!({ "ids": [id] });

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Vertex AI get failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Vertex AI get response parse error: {e}"),
            source: Box::new(e),
        })?;

        let datapoints = data["datapoints"].as_array();
        if let Some(arr) = datapoints {
            if let Some(dp) = arr.first() {
                let vector: Option<Vec<f32>> = dp["featureVector"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect());

                // Reconstruct payload from restricts
                let mut payload = Payload::new();
                if let Some(restricts) = dp["restricts"].as_array() {
                    for r in restricts {
                        let ns = r["namespace"].as_str().unwrap_or_default();
                        if let Some(allow) = r["allowList"].as_array() {
                            if allow.len() == 1 {
                                payload.insert(ns.to_string(), allow[0].clone());
                            } else {
                                payload.insert(ns.to_string(), json!(allow));
                            }
                        }
                    }
                }

                return Ok(Some(VectorRecord {
                    id: id.to_string(),
                    vector,
                    payload,
                }));
            }
        }

        Ok(None)
    }

    async fn list(
        &self,
        _col: &str,
        _filters: Option<&FilterExpression>,
        _limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        // Vertex AI Vector Search doesn't support listing all datapoints.
        // Return an empty list with a warning.
        warn!("Vertex AI: list operation is not supported; use search instead");
        Ok(Vec::new())
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        // List indexes in the project/location
        let url = format!(
            "{}/projects/{}/locations/{}/indexes",
            self.api_base(),
            self.project_id,
            self.location
        );

        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Vertex AI list_cols failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Vertex AI list_cols parse error: {e}"),
            source: Box::new(e),
        })?;

        let cols = data["indexes"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|idx| {
                        idx["displayName"]
                            .as_str()
                            .map(|s| s.to_string())
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(cols)
    }

    async fn delete_col(&self, _name: &str) -> Result<()> {
        // Delete the index
        let url = format!(
            "{}/{}",
            self.api_base(),
            self.index_resource()
        );

        let resp = self
            .auth(self.client.delete(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Vertex AI delete_col failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Vertex AI: deleted index '{}'", self.index_id);
        Ok(())
    }

    async fn col_info(&self, _name: &str) -> Result<CollectionInfo> {
        let url = format!(
            "{}/{}",
            self.api_base(),
            self.index_resource()
        );

        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Vertex AI col_info failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Vertex AI col_info parse error: {e}"),
            source: Box::new(e),
        })?;

        let name = data["displayName"]
            .as_str()
            .unwrap_or(&self.index_id)
            .to_string();

        let dimension = data["metadata"]["config"]["dimensions"]
            .as_u64()
            .unwrap_or(0) as usize;

        // Vertex AI doesn't expose vector count directly in index metadata
        let count = 0;

        Ok(CollectionInfo {
            name,
            dimension,
            count,
        })
    }

    async fn reset(&self) -> Result<()> {
        // Vertex AI doesn't support bulk deletion easily.
        // We delete the index and recreate it.
        warn!("Vertex AI: reset is destructive — deletes the entire index");
        let url = format!(
            "{}/{}",
            self.api_base(),
            self.index_resource()
        );

        let resp = self
            .auth(self.client.delete(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Vertex AI reset failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            debug!("Vertex AI: index already deleted");
            return Ok(());
        }

        check_response(resp).await?;
        debug!("Vertex AI: reset (index deleted)");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vertex_ai_new_missing_token() {
        let config = VectorStoreConfig {
            provider: "vertex-ai".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        // Remove env var to ensure test isolation
        let had = std::env::var("GOOGLE_API_KEY").ok();
        // SAFETY: test-only env manipulation
        unsafe { std::env::remove_var("GOOGLE_API_KEY"); }

        let result = VertexAiVectorStore::new(&config);
        assert!(result.is_err());

        if let Some(v) = had {
            unsafe { std::env::set_var("GOOGLE_API_KEY", v); }
        }
    }

    #[test]
    fn test_vertex_ai_new_missing_project() {
        let had = std::env::var("GOOGLE_CLOUD_PROJECT").ok();
        // SAFETY: test-only env manipulation
        unsafe { std::env::remove_var("GOOGLE_CLOUD_PROJECT"); }

        let config = VectorStoreConfig {
            provider: "vertex-ai".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: Some("token-xxx".to_string()),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let result = VertexAiVectorStore::new(&config);
        assert!(result.is_err());

        if let Some(v) = had {
            unsafe { std::env::set_var("GOOGLE_CLOUD_PROJECT", v); }
        }
    }

    #[test]
    fn test_vertex_ai_new_success() {
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "project_id".to_string(),
            Value::String("my-project".to_string()),
        );
        extra.insert(
            "location".to_string(),
            Value::String("us-central1".to_string()),
        );
        extra.insert(
            "index_endpoint_id".to_string(),
            Value::String("ep-123".to_string()),
        );
        extra.insert(
            "deployed_index_id".to_string(),
            Value::String("di-456".to_string()),
        );
        extra.insert(
            "index_id".to_string(),
            Value::String("idx-789".to_string()),
        );

        let config = VectorStoreConfig {
            provider: "vertex-ai".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: Some("my-token".to_string()),
            path: None,
            embedding_dims: None,
            extra,
        };
        let store = VertexAiVectorStore::new(&config).unwrap();
        assert_eq!(store.project_id, "my-project");
        assert_eq!(store.location, "us-central1");
        assert_eq!(store.index_endpoint_id, "ep-123");
        assert_eq!(store.deployed_index_id, "di-456");
        assert_eq!(store.index_id, "idx-789");
    }

    #[test]
    fn test_filter_to_vertex_ai_eq() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "color".to_string(),
            op: CompareOp::Eq,
            value: Value::String("red".to_string()),
        };
        let restricts = filter_to_vertex_ai(&filter).unwrap();
        assert_eq!(restricts.len(), 1);
        assert_eq!(restricts[0]["namespace"], "color");
        assert!(restricts[0]["allowList"].as_array().unwrap().contains(&json!("red")));
    }

    #[test]
    fn test_filter_to_vertex_ai_ne() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "color".to_string(),
            op: CompareOp::Ne,
            value: Value::String("blue".to_string()),
        };
        let restricts = filter_to_vertex_ai(&filter).unwrap();
        assert_eq!(restricts.len(), 1);
        assert_eq!(restricts[0]["namespace"], "color");
        assert!(restricts[0]["denyList"].as_array().unwrap().contains(&json!("blue")));
    }

    #[test]
    fn test_filter_to_vertex_ai_in() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::In,
            value: Value::Array(vec![
                Value::String("rust".to_string()),
                Value::String("python".to_string()),
            ]),
        };
        let restricts = filter_to_vertex_ai(&filter).unwrap();
        assert_eq!(restricts.len(), 1);
        assert_eq!(restricts[0]["namespace"], "tag");
        let allow = restricts[0]["allowList"].as_array().unwrap();
        assert_eq!(allow.len(), 2);
    }

    #[test]
    fn test_filter_to_vertex_ai_and() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::And(vec![
            FilterExpression::Comparison {
                field: "color".to_string(),
                op: CompareOp::Eq,
                value: Value::String("red".to_string()),
            },
            FilterExpression::Comparison {
                field: "size".to_string(),
                op: CompareOp::Eq,
                value: Value::String("large".to_string()),
            },
        ]);
        let restricts = filter_to_vertex_ai(&filter).unwrap();
        assert_eq!(restricts.len(), 2);
    }

    #[test]
    fn test_filter_to_vertex_ai_not() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::Eq,
            value: Value::String("deleted".to_string()),
        }));
        let restricts = filter_to_vertex_ai(&filter).unwrap();
        assert_eq!(restricts.len(), 1);
        assert_eq!(restricts[0]["namespace"], "status");
        assert!(restricts[0]["denyList"].as_array().unwrap().contains(&json!("deleted")));
    }

    #[test]
    fn test_api_base_url() {
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "project_id".to_string(),
            Value::String("proj".to_string()),
        );
        extra.insert(
            "location".to_string(),
            Value::String("europe-west1".to_string()),
        );

        let config = VectorStoreConfig {
            provider: "vertex-ai".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: Some("tok".to_string()),
            path: None,
            embedding_dims: None,
            extra,
        };
        let store = VertexAiVectorStore::new(&config).unwrap();
        assert_eq!(
            store.api_base(),
            "https://europe-west1-aiplatform.googleapis.com/v1"
        );
    }

    #[tokio::test]
    #[ignore]
    async fn test_vertex_ai_integration() {
        // Requires a real Vertex AI Vector Search instance
        let config = VectorStoreConfig {
            provider: "vertex-ai".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: std::env::var("GOOGLE_API_KEY").ok(),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };

        let store = VertexAiVectorStore::new(&config).unwrap();
        store.create_col("test", 384).await.unwrap();

        let vecs = vec![vec![0.1_f32; 384]];
        let payloads = vec![{
            let mut p = Payload::new();
            p.insert("content".to_string(), Value::String("test".to_string()));
            p
        }];
        let ids = store.insert("test", &vecs, &payloads).await.unwrap();
        assert_eq!(ids.len(), 1);

        store.delete("test", &ids).await.unwrap();
    }
}
