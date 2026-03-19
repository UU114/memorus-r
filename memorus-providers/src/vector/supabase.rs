//! Supabase VectorStore implementation via PostgREST API.
//!
//! Requires a Supabase project with a table containing an `embedding` column (pgvector)
//! and an RPC function `match_vectors` for similarity search.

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

/// Supabase-backed VectorStore using PostgREST API + RPC match_vectors.
pub struct SupabaseVectorStore {
    client: Client,
    base_url: String,
    api_key: String,
    /// Table name used as collection
    default_table: String,
}

impl SupabaseVectorStore {
    /// Create a new SupabaseVectorStore.
    /// `config.url` must be the Supabase project URL (e.g. `https://xxxx.supabase.co`).
    /// `config.api_key` is the Service Role Key used for both `apikey` header and JWT Bearer.
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let base_url = config
            .url
            .clone()
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Supabase requires 'url' (project URL)".to_string(),
            })?
            .trim_end_matches('/')
            .to_string();

        let api_key = config
            .api_key
            .clone()
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Supabase requires 'api_key' (service role key)".to_string(),
            })?;

        let default_table = config.collection_name.clone();
        let client = default_http_client()?;

        Ok(Self {
            client,
            base_url,
            api_key,
            default_table,
        })
    }

    /// Resolve table name: use provided name or fall back to default.
    fn table_name<'a>(&'a self, col: &'a str) -> &'a str {
        if col.is_empty() {
            &self.default_table
        } else {
            col
        }
    }

    /// Build authenticated request with apikey and Bearer headers.
    fn auth_headers(
        &self,
        builder: reqwest::RequestBuilder,
    ) -> reqwest::RequestBuilder {
        builder
            .header("apikey", &self.api_key)
            .header("Authorization", format!("Bearer {}", self.api_key))
    }

    /// PostgREST REST endpoint for a table.
    fn rest_url(&self, table: &str) -> String {
        format!("{}/rest/v1/{}", self.base_url, table)
    }

    /// RPC endpoint.
    fn rpc_url(&self, function: &str) -> String {
        format!("{}/rest/v1/rpc/{}", self.base_url, function)
    }
}

/// Convert a FilterExpression to Supabase PostgREST query parameter string.
pub(crate) fn filter_to_supabase(
    filter: &FilterExpression,
) -> Result<String> {
    use memorus_core::filter::{CompareOp, FilterExpression as FE};

    match filter {
        FE::And(exprs) => {
            let parts: Vec<String> = exprs
                .iter()
                .map(filter_to_supabase)
                .collect::<Result<_>>()?;
            Ok(format!("and=({})", parts.join(",")))
        }
        FE::Or(exprs) => {
            let parts: Vec<String> = exprs
                .iter()
                .map(filter_to_supabase)
                .collect::<Result<_>>()?;
            Ok(format!("or=({})", parts.join(",")))
        }
        FE::Not(expr) => {
            let inner = filter_to_supabase(expr)?;
            Ok(format!("not.{inner}"))
        }
        FE::Comparison { field, op, value } => {
            let op_str = match op {
                CompareOp::Eq => "eq",
                CompareOp::Ne => "neq",
                CompareOp::Gt => "gt",
                CompareOp::Gte => "gte",
                CompareOp::Lt => "lt",
                CompareOp::Lte => "lte",
                CompareOp::In => "in",
                CompareOp::Nin => "not.in",
                CompareOp::Contains => "cs",
                CompareOp::IContains => "ilike",
            };
            let val_str = value_to_postgrest(value);
            Ok(format!("{field}={op_str}.{val_str}"))
        }
    }
}

/// Format a JSON value for PostgREST query parameter.
fn value_to_postgrest(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        Value::Array(arr) => {
            let items: Vec<String> = arr.iter().map(value_to_postgrest).collect();
            format!("({})", items.join(","))
        }
        Value::Object(_) => value.to_string(),
    }
}

#[async_trait]
impl VectorStore for SupabaseVectorStore {
    async fn create_col(&self, name: &str, _dimension: usize) -> Result<()> {
        // Supabase tables must be pre-created via SQL migrations.
        // We verify the table exists by attempting a HEAD/GET request.
        let table = self.table_name(name);
        let url = format!("{}?limit=0", self.rest_url(table));
        let resp = self
            .auth_headers(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Supabase create_col check failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status().is_success() {
            debug!("Supabase: table '{table}' exists");
            Ok(())
        } else {
            Err(MemoryError::StorageError {
                message: format!(
                    "Supabase table '{table}' does not exist. Please create it via SQL migration."
                ),
                source: Box::new(std::io::Error::other("table not found")),
            })
        }
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let table = self.table_name(col);
        let url = self.rest_url(table);

        let mut rows = Vec::with_capacity(vectors.len());
        let mut ids = Vec::with_capacity(vectors.len());

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();
            let embedding: Vec<f64> = vec.iter().map(|&x| x as f64).collect();

            let content = payload
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();

            let mut row = json!({
                "id": id,
                "content": content,
                "embedding": embedding,
                "metadata": payload,
            });

            // Merge any extra top-level payload fields
            if let Some(obj) = row.as_object_mut() {
                for (k, v) in payload {
                    if k != "content" && k != "embedding" && k != "metadata" && k != "id" {
                        obj.insert(k.clone(), v.clone());
                    }
                }
            }

            ids.push(id);
            rows.push(row);
        }

        let resp = self
            .auth_headers(self.client.post(&url))
            .header("Content-Type", "application/json")
            .header("Prefer", "return=minimal")
            .json(&rows)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Supabase insert failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Supabase: inserted {} vectors into '{table}'", ids.len());
        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let table = self.table_name(col);
        let query_embedding: Vec<f64> = query.iter().map(|&x| x as f64).collect();

        let mut body = json!({
            "query_embedding": query_embedding,
            "match_count": limit,
            "table_name": table,
        });

        if let Some(filter) = filters {
            let filter_str = filter_to_supabase(filter)?;
            body["filter"] = Value::String(filter_str);
        }

        let url = self.rpc_url("match_vectors");
        let resp = self
            .auth_headers(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Supabase search failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Vec<Value> = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Supabase search response parse error: {e}"),
            source: Box::new(e),
        })?;

        let results = data
            .iter()
            .map(|item| {
                let id = item["id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                let score = item["similarity"].as_f64().unwrap_or(0.0);
                let payload: Payload = item
                    .get("metadata")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_default();

                VectorSearchResult { id, score, payload }
            })
            .collect();

        Ok(results)
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        let table = self.table_name(col);

        for id in ids {
            let url = format!("{}?id=eq.{}", self.rest_url(table), id);
            let resp = self
                .auth_headers(self.client.delete(&url))
                .send()
                .await
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Supabase delete failed: {e}"),
                    source: Box::new(e),
                })?;

            // 404 or empty result is acceptable for idempotent delete
            if !resp.status().is_success()
                && resp.status() != reqwest::StatusCode::NOT_FOUND
            {
                check_response(resp).await?;
            }
        }

        debug!("Supabase: deleted {} vectors from '{table}'", ids.len());
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        let table = self.table_name(col);
        let url = format!("{}?id=eq.{}", self.rest_url(table), id);

        let mut body = json!({});
        if let Some(v) = vector {
            let embedding: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            body["embedding"] = json!(embedding);
        }
        if let Some(p) = payload {
            body["metadata"] = serde_json::to_value(p)?;
            if let Some(content) = p.get("content").and_then(|v| v.as_str()) {
                body["content"] = json!(content);
            }
        }

        let resp = self
            .auth_headers(self.client.patch(&url))
            .header("Content-Type", "application/json")
            .header("Prefer", "return=minimal")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Supabase update failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Supabase: updated vector '{id}' in '{table}'");
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let table = self.table_name(col);
        let url = format!("{}?id=eq.{}&select=*", self.rest_url(table), id);

        let resp = self
            .auth_headers(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Supabase get failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Vec<Value> = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Supabase get response parse error: {e}"),
            source: Box::new(e),
        })?;

        if data.is_empty() {
            return Ok(None);
        }

        let item = &data[0];
        let vector: Option<Vec<f32>> = item["embedding"]
            .as_array()
            .map(|arr| arr.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect());
        let payload: Payload = item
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
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        let table = self.table_name(col);
        let mut url = format!("{}?select=id,content,embedding,metadata", self.rest_url(table));

        if let Some(lim) = limit {
            url.push_str(&format!("&limit={lim}"));
        }
        if let Some(filter) = filters {
            let filter_str = filter_to_supabase(filter)?;
            url.push_str(&format!("&{filter_str}"));
        }

        let resp = self
            .auth_headers(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Supabase list failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Vec<Value> = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Supabase list response parse error: {e}"),
            source: Box::new(e),
        })?;

        let records = data
            .iter()
            .map(|item| {
                let id = item["id"].as_str().unwrap_or_default().to_string();
                let vector: Option<Vec<f32>> = item["embedding"]
                    .as_array()
                    .map(|arr| arr.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect());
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
            .collect();

        Ok(records)
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        // Supabase does not provide a way to list tables via PostgREST.
        // Return the default table name.
        Ok(vec![self.default_table.clone()])
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        // Supabase tables are managed via SQL; we truncate the table instead.
        let table = self.table_name(name);
        let url = self.rpc_url("truncate_table");
        let body = json!({ "table_name": table });

        let resp = self
            .auth_headers(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Supabase delete_col failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            warn!("Supabase: RPC 'truncate_table' not found; table '{table}' not truncated");
            return Ok(());
        }

        check_response(resp).await?;
        debug!("Supabase: truncated table '{table}'");
        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let table = self.table_name(name);

        // Count rows via PostgREST with Prefer: count=exact
        let url = format!("{}?select=id&limit=0", self.rest_url(table));
        let resp = self
            .auth_headers(self.client.get(&url))
            .header("Prefer", "count=exact")
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Supabase col_info failed: {e}"),
                source: Box::new(e),
            })?;

        let count = resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| {
                // Format: "0-0/42" or "*/42"
                s.rsplit('/').next()?.parse::<u64>().ok()
            })
            .unwrap_or(0);

        // Dimension is unknown without reading a row; report from config or 0.
        Ok(CollectionInfo {
            name: table.to_string(),
            dimension: 0,
            count,
        })
    }

    async fn reset(&self) -> Result<()> {
        // Delete all rows from the default table
        let table = &self.default_table;
        let url = format!("{}?id=neq.impossible", self.rest_url(table));
        let resp = self
            .auth_headers(self.client.delete(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Supabase reset failed: {e}"),
                source: Box::new(e),
            })?;

        // Accept any success or 404
        if resp.status().is_success()
            || resp.status() == reqwest::StatusCode::NOT_FOUND
        {
            debug!("Supabase: reset complete for table '{table}'");
            Ok(())
        } else {
            check_response(resp).await?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_filter_to_supabase_eq() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "user_id".to_string(),
            op: CompareOp::Eq,
            value: Value::String("u1".to_string()),
        };
        let result = filter_to_supabase(&filter).unwrap();
        assert_eq!(result, "user_id=eq.u1");
    }

    #[test]
    fn test_filter_to_supabase_gt() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Gt,
            value: Value::Number(serde_json::Number::from_f64(0.5).unwrap()),
        };
        let result = filter_to_supabase(&filter).unwrap();
        assert_eq!(result, "score=gt.0.5");
    }

    #[test]
    fn test_filter_to_supabase_and() {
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
        let result = filter_to_supabase(&filter).unwrap();
        assert_eq!(result, "and=(a=eq.1,b=gt.2)");
    }

    #[test]
    fn test_filter_to_supabase_not() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "active".to_string(),
            op: CompareOp::Eq,
            value: Value::Bool(false),
        }));
        let result = filter_to_supabase(&filter).unwrap();
        assert_eq!(result, "not.active=eq.false");
    }

    #[test]
    fn test_filter_to_supabase_in() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::In,
            value: Value::Array(vec![
                Value::String("rust".to_string()),
                Value::String("python".to_string()),
            ]),
        };
        let result = filter_to_supabase(&filter).unwrap();
        assert_eq!(result, "tag=in.(rust,python)");
    }

    #[test]
    fn test_supabase_new_missing_url() {
        let config = VectorStoreConfig {
            provider: "supabase".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: Some("key".to_string()),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let result = SupabaseVectorStore::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_supabase_new_missing_api_key() {
        let config = VectorStoreConfig {
            provider: "supabase".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://example.supabase.co".to_string()),
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let result = SupabaseVectorStore::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_supabase_new_success() {
        let config = VectorStoreConfig {
            provider: "supabase".to_string(),
            collection_name: "memories".to_string(),
            url: Some("https://example.supabase.co".to_string()),
            api_key: Some("test-key".to_string()),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let store = SupabaseVectorStore::new(&config).unwrap();
        assert_eq!(store.base_url, "https://example.supabase.co");
        assert_eq!(store.default_table, "memories");
    }

    #[tokio::test]
    #[ignore]
    async fn test_supabase_integration() {
        // Requires a real Supabase project with match_vectors RPC
        let config = VectorStoreConfig {
            provider: "supabase".to_string(),
            collection_name: "memories".to_string(),
            url: std::env::var("SUPABASE_URL").ok(),
            api_key: std::env::var("SUPABASE_SERVICE_KEY").ok(),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };

        let store = SupabaseVectorStore::new(&config).unwrap();
        store.create_col("memories", 384).await.unwrap();

        let vecs = vec![vec![0.1_f32; 384]];
        let payloads = vec![{
            let mut p = Payload::new();
            p.insert("content".to_string(), Value::String("test".to_string()));
            p
        }];
        let ids = store.insert("memories", &vecs, &payloads).await.unwrap();
        assert_eq!(ids.len(), 1);

        let results = store.search("memories", &vec![0.1_f32; 384], 5, None).await.unwrap();
        assert!(!results.is_empty());

        store.delete("memories", &ids).await.unwrap();
    }
}
