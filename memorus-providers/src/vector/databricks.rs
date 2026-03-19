//! Databricks Vector Search VectorStore implementation via REST API.
//!
//! Requires a pre-created Databricks Vector Search index.
//! Authentication via Bearer token (PAT or OAuth).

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

/// Databricks-backed VectorStore using Vector Search REST API.
pub struct DatabricksVectorStore {
    client: Client,
    /// Workspace URL (e.g. `https://xxxx.cloud.databricks.com`)
    base_url: String,
    /// Bearer token (PAT or OAuth)
    token: String,
    /// Default index name (e.g. `catalog.schema.index_name`)
    default_index: String,
}

impl DatabricksVectorStore {
    /// Create a new DatabricksVectorStore.
    /// `config.url` is the Databricks workspace URL.
    /// `config.api_key` is the PAT or OAuth token.
    /// `config.collection_name` is the fully-qualified index name (catalog.schema.index).
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let base_url = config
            .url
            .clone()
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Databricks requires 'url' (workspace URL)".to_string(),
            })?
            .trim_end_matches('/')
            .to_string();

        let token = config
            .api_key
            .clone()
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Databricks requires 'api_key' (PAT or OAuth token)".to_string(),
            })?;

        let default_index = config.collection_name.clone();
        let client = default_http_client()?;

        Ok(Self {
            client,
            base_url,
            token,
            default_index,
        })
    }

    /// Resolve index name.
    fn index_name<'a>(&'a self, col: &'a str) -> &'a str {
        if col.is_empty() {
            &self.default_index
        } else {
            col
        }
    }

    /// Build Vector Search API URL for an index endpoint.
    fn vs_url(&self, index: &str, action: &str) -> String {
        format!(
            "{}/api/2.0/vector-search/indexes/{}/{}",
            self.base_url, index, action
        )
    }

    /// Build Vector Search index management URL.
    fn index_mgmt_url(&self, index: &str) -> String {
        format!(
            "{}/api/2.0/vector-search/indexes/{}",
            self.base_url, index
        )
    }

    /// Add Bearer auth header.
    fn auth(
        &self,
        builder: reqwest::RequestBuilder,
    ) -> reqwest::RequestBuilder {
        builder.header("Authorization", format!("Bearer {}", self.token))
    }
}

/// Convert a FilterExpression to Databricks filter JSON format.
pub(crate) fn filter_to_databricks(
    filter: &FilterExpression,
) -> Result<Value> {
    use memorus_core::filter::{CompareOp, FilterExpression as FE};

    match filter {
        FE::And(exprs) => {
            let children: Vec<Value> = exprs
                .iter()
                .map(filter_to_databricks)
                .collect::<Result<_>>()?;
            Ok(json!({ "$and": children }))
        }
        FE::Or(exprs) => {
            let children: Vec<Value> = exprs
                .iter()
                .map(filter_to_databricks)
                .collect::<Result<_>>()?;
            Ok(json!({ "$or": children }))
        }
        FE::Not(expr) => {
            let inner = filter_to_databricks(expr)?;
            Ok(json!({ "$not": inner }))
        }
        FE::Comparison { field, op, value } => {
            let op_key = match op {
                CompareOp::Eq => return Ok(json!({ field.clone(): value })),
                CompareOp::Ne => "$ne",
                CompareOp::Gt => "$gt",
                CompareOp::Gte => "$gte",
                CompareOp::Lt => "$lt",
                CompareOp::Lte => "$lte",
                CompareOp::In => "$in",
                CompareOp::Nin => "$nin",
                CompareOp::Contains => "$contains",
                CompareOp::IContains => "$icontains",
            };
            Ok(json!({ field.clone(): { op_key: value } }))
        }
    }
}

#[async_trait]
impl VectorStore for DatabricksVectorStore {
    async fn create_col(&self, name: &str, _dimension: usize) -> Result<()> {
        // Databricks Vector Search indexes must be pre-created.
        // Verify the index exists by fetching its info.
        let index = self.index_name(name);
        let url = self.index_mgmt_url(index);

        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Databricks create_col check failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status().is_success() {
            debug!("Databricks: index '{index}' exists");
            Ok(())
        } else if resp.status() == reqwest::StatusCode::NOT_FOUND {
            Err(MemoryError::NotFound {
                id: format!("index:{index}"),
            })
        } else {
            check_response(resp).await?;
            Ok(())
        }
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let index = self.index_name(col);
        let url = self.vs_url(index, "upsert-data");

        let mut inputs = Vec::with_capacity(vectors.len());
        let mut ids = Vec::with_capacity(vectors.len());

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();
            let embedding: Vec<f64> = vec.iter().map(|&x| x as f64).collect();

            let content = payload
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();

            let mut input = json!({
                "id": id,
                "text": content,
                "text_vector": embedding,
            });

            // Merge metadata fields
            if let Some(obj) = input.as_object_mut() {
                for (k, v) in payload {
                    if k != "content" && k != "text" && k != "text_vector" && k != "id" {
                        obj.insert(k.clone(), v.clone());
                    }
                }
            }

            ids.push(id);
            inputs.push(input);
        }

        let body = json!({ "inputs_json": inputs });

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Databricks insert failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!(
            "Databricks: upserted {} vectors into '{index}'",
            ids.len()
        );
        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let index = self.index_name(col);
        let url = self.vs_url(index, "query");

        let query_vector: Vec<f64> = query.iter().map(|&x| x as f64).collect();

        let mut body = json!({
            "query_vector": query_vector,
            "num_results": limit,
        });

        if let Some(filter) = filters {
            let filter_json = filter_to_databricks(filter)?;
            body["filters_json"] = filter_json;
        }

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Databricks search failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Databricks search response parse error: {e}"),
            source: Box::new(e),
        })?;

        // Databricks returns results in "result" -> "data_array" format
        let results = data["result"]["data_array"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|row| {
                        let row_arr = row.as_array()?;
                        let id = row_arr.first()?.as_str()?.to_string();
                        let score = row_arr.last()?.as_f64().unwrap_or(0.0);

                        // Build payload from result columns
                        let mut payload = Payload::new();
                        if let Some(text) = row_arr.get(1).and_then(|v| v.as_str()) {
                            payload.insert(
                                "content".to_string(),
                                Value::String(text.to_string()),
                            );
                        }

                        Some(VectorSearchResult { id, score, payload })
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(results)
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        let index = self.index_name(col);
        let url = self.vs_url(index, "delete-data");

        let body = json!({ "primary_keys": ids });

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Databricks delete failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!(
            "Databricks: deleted {} vectors from '{index}'",
            ids.len()
        );
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        // Databricks upsert-data acts as an upsert; we re-upsert the updated data.
        let index = self.index_name(col);
        let url = self.vs_url(index, "upsert-data");

        let mut input = json!({ "id": id });

        if let Some(v) = vector {
            let embedding: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            input["text_vector"] = json!(embedding);
        }
        if let Some(p) = payload {
            if let Some(content) = p.get("content").and_then(|v| v.as_str()) {
                input["text"] = json!(content);
            }
            for (k, v) in p {
                if k != "content" && k != "text" && k != "text_vector" && k != "id" {
                    input[k] = v.clone();
                }
            }
        }

        let body = json!({ "inputs_json": [input] });

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Databricks update failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Databricks: updated vector '{id}' in '{index}'");
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        // Databricks doesn't have a direct get-by-id; use query with ID filter.
        let index = self.index_name(col);
        let url = self.vs_url(index, "query");

        let body = json!({
            "query_vector": [],
            "num_results": 1,
            "filters_json": { "id": id },
        });

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Databricks get failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Databricks get response parse error: {e}"),
            source: Box::new(e),
        })?;

        let row = data["result"]["data_array"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|r| r.as_array());

        match row {
            Some(row_arr) => {
                let record_id = row_arr
                    .first()
                    .and_then(|v| v.as_str())
                    .unwrap_or(id)
                    .to_string();
                let mut payload = Payload::new();
                if let Some(text) = row_arr.get(1).and_then(|v| v.as_str()) {
                    payload.insert(
                        "content".to_string(),
                        Value::String(text.to_string()),
                    );
                }
                Ok(Some(VectorRecord {
                    id: record_id,
                    vector: None,
                    payload,
                }))
            }
            None => Ok(None),
        }
    }

    async fn list(
        &self,
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        // Databricks Vector Search uses scan-data for listing
        let index = self.index_name(col);
        let url = self.vs_url(index, "scan-data");

        let num = limit.unwrap_or(100);
        let mut body = json!({
            "num_results": num,
        });

        if let Some(filter) = filters {
            let filter_json = filter_to_databricks(filter)?;
            body["filters_json"] = filter_json;
        }

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Databricks list failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Databricks list response parse error: {e}"),
            source: Box::new(e),
        })?;

        let records = data["result"]["data_array"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|row| {
                        let row_arr = row.as_array()?;
                        let id = row_arr.first()?.as_str()?.to_string();
                        let mut payload = Payload::new();
                        if let Some(text) = row_arr.get(1).and_then(|v| v.as_str()) {
                            payload.insert(
                                "content".to_string(),
                                Value::String(text.to_string()),
                            );
                        }
                        Some(VectorRecord {
                            id,
                            vector: None,
                            payload,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(records)
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        let url = format!(
            "{}/api/2.0/vector-search/indexes",
            self.base_url
        );

        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Databricks list_cols failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Databricks list_cols parse error: {e}"),
            source: Box::new(e),
        })?;

        Ok(data["vector_indexes"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v["name"].as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default())
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let index = self.index_name(name);
        let url = self.index_mgmt_url(index);

        let resp = self
            .auth(self.client.delete(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Databricks delete_col failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            warn!("Databricks: index '{index}' not found during delete");
            return Ok(());
        }

        check_response(resp).await?;
        debug!("Databricks: deleted index '{index}'");
        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let index = self.index_name(name);
        let url = self.index_mgmt_url(index);

        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Databricks col_info failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Databricks col_info parse error: {e}"),
            source: Box::new(e),
        })?;

        let count = data["num_rows"].as_u64().unwrap_or(0);
        let dimension = data["index_spec"]["vector_dimension"]
            .as_u64()
            .unwrap_or(0) as usize;

        Ok(CollectionInfo {
            name: index.to_string(),
            dimension,
            count,
        })
    }

    async fn reset(&self) -> Result<()> {
        // Delete all known indexes
        let cols = self.list_cols().await?;
        for col in cols {
            self.delete_col(&col).await?;
        }
        debug!("Databricks: reset complete");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_filter_to_databricks_eq() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::Eq,
            value: Value::String("rust".to_string()),
        };
        let result = filter_to_databricks(&filter).unwrap();
        assert_eq!(result, json!({"tag": "rust"}));
    }

    #[test]
    fn test_filter_to_databricks_gt() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Gt,
            value: Value::Number(serde_json::Number::from_f64(0.5).unwrap()),
        };
        let result = filter_to_databricks(&filter).unwrap();
        assert_eq!(result, json!({"score": {"$gt": 0.5}}));
    }

    #[test]
    fn test_filter_to_databricks_and() {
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
        let result = filter_to_databricks(&filter).unwrap();
        assert!(result.get("$and").is_some());
    }

    #[test]
    fn test_filter_to_databricks_not() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "active".to_string(),
            op: CompareOp::Eq,
            value: Value::Bool(false),
        }));
        let result = filter_to_databricks(&filter).unwrap();
        assert!(result.get("$not").is_some());
    }

    #[test]
    fn test_databricks_new_missing_url() {
        let config = VectorStoreConfig {
            provider: "databricks".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: Some("token".to_string()),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let result = DatabricksVectorStore::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_databricks_new_missing_token() {
        let config = VectorStoreConfig {
            provider: "databricks".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://example.cloud.databricks.com".to_string()),
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let result = DatabricksVectorStore::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_databricks_new_success() {
        let config = VectorStoreConfig {
            provider: "databricks".to_string(),
            collection_name: "catalog.schema.index".to_string(),
            url: Some("https://example.cloud.databricks.com".to_string()),
            api_key: Some("dapi-xxx".to_string()),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let store = DatabricksVectorStore::new(&config).unwrap();
        assert_eq!(store.base_url, "https://example.cloud.databricks.com");
        assert_eq!(store.default_index, "catalog.schema.index");
    }

    #[tokio::test]
    #[ignore]
    async fn test_databricks_integration() {
        // Requires a real Databricks workspace with Vector Search enabled
        let config = VectorStoreConfig {
            provider: "databricks".to_string(),
            collection_name: std::env::var("DATABRICKS_INDEX")
                .unwrap_or_else(|_| "catalog.schema.test_index".to_string()),
            url: std::env::var("DATABRICKS_URL").ok(),
            api_key: std::env::var("DATABRICKS_TOKEN").ok(),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };

        let store = DatabricksVectorStore::new(&config).unwrap();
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
