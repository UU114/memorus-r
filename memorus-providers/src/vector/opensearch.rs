//! OpenSearch VectorStore implementation via REST API.
//!
//! Communicates with OpenSearch 2.9+ through its RESTful HTTP endpoints,
//! using the `knn_vector` field type and k-NN plugin for approximate
//! nearest neighbor queries.
//!
//! # Key Differences from Elasticsearch
//!
//! - Vector field type: `knn_vector` (instead of `dense_vector`)
//! - Dimension parameter: `dimension` (instead of `dims`)
//! - Distance metric: `space_type: "cosinesimil"` (instead of `similarity: "cosine"`)
//! - Index settings: requires `settings.index.knn: true`
//! - Search syntax: `knn` query nested inside `query` (not top-level `knn`)
//! - Score normalization: OpenSearch cosine similarity returns `1 / (1 + distance)`,
//!   which we normalize to 0-1 range.
//!
//! # Index Schema
//!
//! Each index is created with:
//! - `vector` -- `knn_vector(dimension=N, space_type=cosinesimil)`
//! - `payload` -- `object(enabled=true)` storing metadata fields

use async_trait::async_trait;
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use reqwest::Client;
use serde_json::{json, Value};
use tracing::{debug, warn};

use memorus_core::config::VectorStoreConfig;
use memorus_core::error::{MemoryError, Result};
use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::traits::vector_store::{
    CollectionInfo, Payload, VectorRecord, VectorSearchResult, VectorStore,
};

const DEFAULT_OPENSEARCH_URL: &str = "http://localhost:9200";

/// OpenSearch-backed VectorStore communicating via REST API.
///
/// Configuration:
/// - `config.url`: OpenSearch cluster URL (default: `http://localhost:9200`)
/// - `config.api_key`: Optional API key for `Authorization: ApiKey {key}` header
/// - `config.extra["username"]`: Optional username for basic auth (default in AWS: `admin`)
/// - `config.extra["password"]`: Optional password for basic auth
pub struct OpenSearchVectorStore {
    client: Client,
    base_url: String,
}

impl OpenSearchVectorStore {
    /// Create a new OpenSearchVectorStore from the given config.
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let base_url = config
            .url
            .clone()
            .unwrap_or_else(|| DEFAULT_OPENSEARCH_URL.to_string())
            .trim_end_matches('/')
            .to_string();

        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));

        // API Key auth
        if let Some(api_key) = &config.api_key {
            let val = format!("ApiKey {api_key}");
            headers.insert(
                AUTHORIZATION,
                HeaderValue::from_str(&val).map_err(|e| MemoryError::ConfigError {
                    message: format!("Invalid API key header value: {e}"),
                })?,
            );
        }

        // Basic auth via extra.username + extra.password
        let username = config.extra.get("username").and_then(|v| v.as_str());
        let password = config.extra.get("password").and_then(|v| v.as_str());

        if let (Some(user), Some(pass)) = (username, password) {
            let credentials = format!("{user}:{pass}");
            let encoded = simple_base64_encode(credentials.as_bytes());
            headers.insert(
                AUTHORIZATION,
                HeaderValue::from_str(&format!("Basic {encoded}")).map_err(|e| {
                    MemoryError::ConfigError {
                        message: format!("Invalid basic auth header: {e}"),
                    }
                })?,
            );
        }

        let client = Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .connect_timeout(std::time::Duration::from_secs(10))
            .pool_max_idle_per_host(8)
            .default_headers(headers)
            .build()
            .map_err(|e| MemoryError::ConfigError {
                message: format!("Failed to build HTTP client: {e}"),
            })?;

        Ok(Self { client, base_url })
    }

    /// Send a request and parse JSON response, returning an error for non-success.
    async fn check_response(resp: reqwest::Response) -> Result<Value> {
        let status = resp.status();
        let url = resp.url().to_string();
        let body: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("OpenSearch response parse error from {url}: {e}"),
            source: Box::new(e),
        })?;

        if !status.is_success() {
            let error_msg = body
                .get("error")
                .map(|e| {
                    e.get("reason")
                        .and_then(|r| r.as_str())
                        .unwrap_or(&e.to_string())
                        .to_string()
                })
                .unwrap_or_else(|| format!("HTTP {status}"));
            return Err(MemoryError::StorageError {
                message: format!("OpenSearch error from {url}: {error_msg}"),
                source: Box::new(std::io::Error::other(error_msg)),
            });
        }

        Ok(body)
    }
}

// ======================================================================
// Simple base64 encoder (avoids external crate dependency)
// ======================================================================

/// Minimal base64 encoder for basic auth credentials.
fn simple_base64_encode(data: &[u8]) -> String {
    const CHARS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut result = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        result.push(CHARS[((n >> 18) & 0x3F) as usize] as char);
        result.push(CHARS[((n >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            result.push(CHARS[((n >> 6) & 0x3F) as usize] as char);
        } else {
            result.push('=');
        }
        if chunk.len() > 2 {
            result.push(CHARS[(n & 0x3F) as usize] as char);
        } else {
            result.push('=');
        }
    }
    result
}

// ======================================================================
// FilterExpression -> OpenSearch Query DSL translation
// ======================================================================

/// Translate a `FilterExpression` tree into an OpenSearch Query DSL JSON value.
/// The Query DSL is identical to Elasticsearch's for bool/term/range/terms/wildcard
/// queries. Fields are prefixed with `payload.`.
pub fn filter_to_opensearch_query(filter: &FilterExpression) -> Value {
    match filter {
        FilterExpression::And(exprs) => {
            if exprs.is_empty() {
                return json!({"match_all": {}});
            }
            json!({
                "bool": {
                    "must": exprs.iter().map(filter_to_opensearch_query).collect::<Vec<_>>()
                }
            })
        }
        FilterExpression::Or(exprs) => {
            if exprs.is_empty() {
                return json!({"match_all": {}});
            }
            json!({
                "bool": {
                    "should": exprs.iter().map(filter_to_opensearch_query).collect::<Vec<_>>(),
                    "minimum_should_match": 1
                }
            })
        }
        FilterExpression::Not(inner) => {
            json!({
                "bool": {
                    "must_not": [filter_to_opensearch_query(inner)]
                }
            })
        }
        FilterExpression::Comparison { field, op, value } => {
            let field_path = format!("payload.{field}");
            comparison_to_opensearch_query(&field_path, op, value)
        }
    }
}

/// Translate a single comparison to an OpenSearch Query DSL fragment.
fn comparison_to_opensearch_query(field_path: &str, op: &CompareOp, value: &Value) -> Value {
    match op {
        CompareOp::Eq => json!({"term": {field_path: value}}),
        CompareOp::Ne => json!({"bool": {"must_not": [{"term": {field_path: value}}]}}),
        CompareOp::Gt => json!({"range": {field_path: {"gt": value}}}),
        CompareOp::Gte => json!({"range": {field_path: {"gte": value}}}),
        CompareOp::Lt => json!({"range": {field_path: {"lt": value}}}),
        CompareOp::Lte => json!({"range": {field_path: {"lte": value}}}),
        CompareOp::In => json!({"terms": {field_path: value}}),
        CompareOp::Nin => json!({"bool": {"must_not": [{"terms": {field_path: value}}]}}),
        CompareOp::Contains => {
            let pattern = match value {
                Value::String(s) => format!("*{s}*"),
                other => format!("*{other}*"),
            };
            json!({"wildcard": {field_path: {"value": pattern}}})
        }
        CompareOp::IContains => {
            let pattern = match value {
                Value::String(s) => format!("*{s}*"),
                other => format!("*{other}*"),
            };
            json!({"wildcard": {field_path: {"value": pattern, "case_insensitive": true}}})
        }
    }
}

/// Parse a single hit from an OpenSearch `_search` response into a `VectorRecord`.
fn parse_hit_to_record(hit: &Value) -> VectorRecord {
    let id = hit
        .get("_id")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();

    let source = hit.get("_source").cloned().unwrap_or(json!({}));

    let vector: Option<Vec<f32>> = source.get("vector").and_then(|v| {
        v.as_array().map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_f64().map(|f| f as f32))
                .collect()
        })
    });

    let payload: Payload = source
        .get("payload")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();

    VectorRecord {
        id,
        vector,
        payload,
    }
}

// ======================================================================
// VectorStore trait implementation
// ======================================================================

#[async_trait]
impl VectorStore for OpenSearchVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        let url = format!("{}/{}", self.base_url, name);
        let body = json!({
            "settings": {
                "index": {
                    "knn": true
                }
            },
            "mappings": {
                "properties": {
                    "vector": {
                        "type": "knn_vector",
                        "dimension": dimension,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "nmslib"
                        }
                    },
                    "payload": {
                        "type": "object",
                        "enabled": true
                    }
                }
            }
        });

        let resp = self
            .client
            .put(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("OpenSearch create index '{name}' failed: {e}"),
                source: Box::new(e),
            })?;

        // 400 with "resource_already_exists_exception" is acceptable
        let status = resp.status();
        if status.as_u16() == 400 {
            let body: Value = resp.json().await.unwrap_or_default();
            let error_type = body
                .get("error")
                .and_then(|e| e.get("type"))
                .and_then(|t| t.as_str())
                .unwrap_or("");
            if error_type == "resource_already_exists_exception" {
                debug!("OpenSearch: index '{name}' already exists");
                return Ok(());
            }
            return Err(MemoryError::StorageError {
                message: format!("OpenSearch create index '{name}' error: {body}"),
                source: Box::new(std::io::Error::other(body.to_string())),
            });
        }

        if !status.is_success() {
            let body: Value = resp.json().await.unwrap_or_default();
            return Err(MemoryError::StorageError {
                message: format!("OpenSearch create index '{name}' HTTP {status}: {body}"),
                source: Box::new(std::io::Error::other(body.to_string())),
            });
        }

        debug!("OpenSearch: created index '{name}' with dimension {dimension}");
        Ok(())
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        if vectors.is_empty() {
            return Ok(Vec::new());
        }

        let mut ids = Vec::with_capacity(vectors.len());
        let mut bulk_body = String::new();

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();
            let action = json!({"index": {"_index": col, "_id": &id}});
            let doc = json!({
                "vector": vec,
                "payload": payload
            });
            bulk_body.push_str(&action.to_string());
            bulk_body.push('\n');
            bulk_body.push_str(&doc.to_string());
            bulk_body.push('\n');
            ids.push(id);
        }

        let url = format!("{}/_bulk", self.base_url);
        let resp = self
            .client
            .post(&url)
            .header(CONTENT_TYPE, "application/x-ndjson")
            .body(bulk_body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("OpenSearch bulk insert failed: {e}"),
                source: Box::new(e),
            })?;

        let body = Self::check_response(resp).await?;

        if body.get("errors").and_then(|v| v.as_bool()).unwrap_or(false) {
            let items = body.get("items").and_then(|v| v.as_array());
            if let Some(items) = items {
                for item in items {
                    if let Some(err) = item.get("index").and_then(|i| i.get("error")) {
                        warn!("OpenSearch bulk insert item error: {err}");
                    }
                }
            }
        }

        debug!("OpenSearch: inserted {} vectors into '{col}'", ids.len());
        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let url = format!("{}/{}/_search", self.base_url, col);

        // OpenSearch k-NN search: knn query is nested inside the `query` field
        let knn_query = json!({
            "vector": {
                "vector": query,
                "k": limit
            }
        });

        // Build the search body; if filter is present, combine with bool query
        let body = if let Some(filter) = filters {
            let filter_query = filter_to_opensearch_query(filter);
            json!({
                "size": limit,
                "query": {
                    "bool": {
                        "must": [
                            {"knn": knn_query}
                        ],
                        "filter": [filter_query]
                    }
                },
                "_source": ["payload"]
            })
        } else {
            json!({
                "size": limit,
                "query": {
                    "knn": knn_query
                },
                "_source": ["payload"]
            })
        };

        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("OpenSearch search in '{col}' failed: {e}"),
                source: Box::new(e),
            })?;

        let data = Self::check_response(resp).await?;
        let hits = data
            .get("hits")
            .and_then(|h| h.get("hits"))
            .and_then(|h| h.as_array());

        let mut results = Vec::new();
        if let Some(hits) = hits {
            for hit in hits {
                let id = hit
                    .get("_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
                // OpenSearch cosine similarity score: 1 / (1 + distance).
                // We normalize to 0-1 range by clamping.
                let raw_score = hit.get("_score").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let score = raw_score.clamp(0.0, 1.0);
                let payload: Payload = hit
                    .get("_source")
                    .and_then(|s| s.get("payload"))
                    .and_then(|p| serde_json::from_value(p.clone()).ok())
                    .unwrap_or_default();

                results.push(VectorSearchResult {
                    id,
                    score,
                    payload,
                });
            }
        }

        Ok(results)
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }

        let mut bulk_body = String::new();
        for id in ids {
            let action = json!({"delete": {"_index": col, "_id": id}});
            bulk_body.push_str(&action.to_string());
            bulk_body.push('\n');
        }

        let url = format!("{}/_bulk", self.base_url);
        let resp = self
            .client
            .post(&url)
            .header(CONTENT_TYPE, "application/x-ndjson")
            .body(bulk_body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("OpenSearch bulk delete failed: {e}"),
                source: Box::new(e),
            })?;

        Self::check_response(resp).await?;
        debug!("OpenSearch: deleted {} vectors from '{col}'", ids.len());
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        let url = format!("{}/{}/_update/{}", self.base_url, col, id);

        let mut doc = json!({});
        if let Some(v) = vector {
            doc["vector"] = json!(v);
        }
        if let Some(p) = payload {
            doc["payload"] = json!(p);
        }

        let body = json!({"doc": doc});

        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("OpenSearch update '{id}' in '{col}' failed: {e}"),
                source: Box::new(e),
            })?;

        Self::check_response(resp).await?;
        debug!("OpenSearch: updated vector '{id}' in '{col}'");
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let url = format!("{}/{}/_doc/{}", self.base_url, col, id);

        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("OpenSearch get '{id}' from '{col}' failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }

        let data = Self::check_response(resp).await?;

        let found = data.get("found").and_then(|v| v.as_bool()).unwrap_or(false);
        if !found {
            return Ok(None);
        }

        Ok(Some(parse_hit_to_record(&data)))
    }

    async fn list(
        &self,
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        let url = format!("{}/{}/_search", self.base_url, col);
        let effective_limit = limit.unwrap_or(1000);

        let query = match filters {
            Some(filter) => filter_to_opensearch_query(filter),
            None => json!({"match_all": {}}),
        };

        let body = json!({
            "query": query,
            "size": effective_limit
        });

        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("OpenSearch list in '{col}' failed: {e}"),
                source: Box::new(e),
            })?;

        let data = Self::check_response(resp).await?;
        let hits = data
            .get("hits")
            .and_then(|h| h.get("hits"))
            .and_then(|h| h.as_array());

        let mut records = Vec::new();
        if let Some(hits) = hits {
            for hit in hits {
                records.push(parse_hit_to_record(hit));
            }
        }

        Ok(records)
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        let url = format!("{}/_cat/indices?format=json&h=index", self.base_url);

        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("OpenSearch list indices failed: {e}"),
                source: Box::new(e),
            })?;

        let data = Self::check_response(resp).await?;

        let indices = data
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.get("index").and_then(|i| i.as_str()).map(String::from))
                    // Filter out system indices (starting with '.')
                    .filter(|name| !name.starts_with('.'))
                    .collect()
            })
            .unwrap_or_default();

        Ok(indices)
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let url = format!("{}/{}", self.base_url, name);

        let resp = self
            .client
            .delete(&url)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("OpenSearch delete index '{name}' failed: {e}"),
                source: Box::new(e),
            })?;

        // 404 is acceptable for idempotent delete
        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            warn!("OpenSearch: index '{name}' not found during delete");
            return Ok(());
        }

        Self::check_response(resp).await?;
        debug!("OpenSearch: deleted index '{name}'");
        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        // Get document count from _stats
        let stats_url = format!("{}/{}/_stats/docs", self.base_url, name);
        let stats_resp = self
            .client
            .get(&stats_url)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("OpenSearch stats for '{name}' failed: {e}"),
                source: Box::new(e),
            })?;

        let stats = Self::check_response(stats_resp).await?;
        let count = stats
            .get("_all")
            .and_then(|a| a.get("primaries"))
            .and_then(|p| p.get("docs"))
            .and_then(|d| d.get("count"))
            .and_then(|c| c.as_u64())
            .unwrap_or(0);

        // Get dimension from _mapping
        let mapping_url = format!("{}/{}/_mapping", self.base_url, name);
        let mapping_resp = self
            .client
            .get(&mapping_url)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("OpenSearch mapping for '{name}' failed: {e}"),
                source: Box::new(e),
            })?;

        let mapping = Self::check_response(mapping_resp).await?;
        // OpenSearch uses "dimension" instead of "dims" in mapping
        let dimension = mapping
            .get(name)
            .and_then(|idx| idx.get("mappings"))
            .and_then(|m| m.get("properties"))
            .and_then(|p| p.get("vector"))
            .and_then(|v| v.get("dimension"))
            .and_then(|d| d.as_u64())
            .unwrap_or(0) as usize;

        Ok(CollectionInfo {
            name: name.to_string(),
            dimension,
            count,
        })
    }

    async fn reset(&self) -> Result<()> {
        let cols = self.list_cols().await?;
        for col in &cols {
            self.delete_col(col).await?;
        }
        debug!("OpenSearch: reset -- deleted {} indices", cols.len());
        Ok(())
    }
}

// ======================================================================
// Unit tests for filter translation
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_simple_base64_encode() {
        assert_eq!(simple_base64_encode(b"admin:admin"), "YWRtaW46YWRtaW4=");
    }

    #[test]
    fn test_eq() {
        let f = FilterExpression::Comparison {
            field: "user_id".to_string(),
            op: CompareOp::Eq,
            value: Value::String("u1".to_string()),
        };
        let q = filter_to_opensearch_query(&f);
        assert_eq!(q, json!({"term": {"payload.user_id": "u1"}}));
    }

    #[test]
    fn test_ne() {
        let f = FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::Ne,
            value: Value::String("deleted".to_string()),
        };
        let q = filter_to_opensearch_query(&f);
        assert_eq!(
            q,
            json!({"bool": {"must_not": [{"term": {"payload.status": "deleted"}}]}})
        );
    }

    #[test]
    fn test_range_queries() {
        let f = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Gt,
            value: json!(80),
        };
        assert_eq!(
            filter_to_opensearch_query(&f),
            json!({"range": {"payload.score": {"gt": 80}}})
        );

        let f = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Gte,
            value: json!(80),
        };
        assert_eq!(
            filter_to_opensearch_query(&f),
            json!({"range": {"payload.score": {"gte": 80}}})
        );

        let f = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Lt,
            value: json!(80),
        };
        assert_eq!(
            filter_to_opensearch_query(&f),
            json!({"range": {"payload.score": {"lt": 80}}})
        );

        let f = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Lte,
            value: json!(80),
        };
        assert_eq!(
            filter_to_opensearch_query(&f),
            json!({"range": {"payload.score": {"lte": 80}}})
        );
    }

    #[test]
    fn test_in_nin() {
        let f = FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::In,
            value: json!(["active", "pending"]),
        };
        assert_eq!(
            filter_to_opensearch_query(&f),
            json!({"terms": {"payload.status": ["active", "pending"]}})
        );

        let f = FilterExpression::Comparison {
            field: "id".to_string(),
            op: CompareOp::Nin,
            value: json!([1, 2]),
        };
        assert_eq!(
            filter_to_opensearch_query(&f),
            json!({"bool": {"must_not": [{"terms": {"payload.id": [1, 2]}}]}})
        );
    }

    #[test]
    fn test_contains_icontains() {
        let f = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::Contains,
            value: Value::String("test".to_string()),
        };
        assert_eq!(
            filter_to_opensearch_query(&f),
            json!({"wildcard": {"payload.name": {"value": "*test*"}}})
        );

        let f = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::IContains,
            value: Value::String("Test".to_string()),
        };
        assert_eq!(
            filter_to_opensearch_query(&f),
            json!({"wildcard": {"payload.name": {"value": "*Test*", "case_insensitive": true}}})
        );
    }

    #[test]
    fn test_and_or_not() {
        let f = FilterExpression::And(vec![
            FilterExpression::Comparison {
                field: "a".to_string(),
                op: CompareOp::Eq,
                value: json!(1),
            },
            FilterExpression::Comparison {
                field: "b".to_string(),
                op: CompareOp::Gt,
                value: json!(2),
            },
        ]);
        let q = filter_to_opensearch_query(&f);
        assert_eq!(q["bool"]["must"].as_array().unwrap().len(), 2);

        let f = FilterExpression::Or(vec![
            FilterExpression::Comparison {
                field: "x".to_string(),
                op: CompareOp::Eq,
                value: json!(1),
            },
            FilterExpression::Comparison {
                field: "y".to_string(),
                op: CompareOp::Eq,
                value: json!(2),
            },
        ]);
        let q = filter_to_opensearch_query(&f);
        assert_eq!(q["bool"]["should"].as_array().unwrap().len(), 2);
        assert_eq!(q["bool"]["minimum_should_match"], 1);

        let f = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "active".to_string(),
            op: CompareOp::Eq,
            value: json!(true),
        }));
        let q = filter_to_opensearch_query(&f);
        assert_eq!(q["bool"]["must_not"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn test_empty_and_or() {
        assert_eq!(
            filter_to_opensearch_query(&FilterExpression::And(vec![])),
            json!({"match_all": {}})
        );
        assert_eq!(
            filter_to_opensearch_query(&FilterExpression::Or(vec![])),
            json!({"match_all": {}})
        );
    }
}
