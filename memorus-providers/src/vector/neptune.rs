//! Neptune Analytics VectorStore implementation via REST API with SigV4 signing.
//!
//! Neptune Analytics provides graph-native vector search with OpenCypher queries.
//! Authentication uses AWS SigV4 request signing.

use std::time::SystemTime;

use async_trait::async_trait;
use aws_credential_types::Credentials;
use aws_sigv4::http_request::{
    sign, SignableBody, SignableRequest, SigningParams, SigningSettings,
};
use aws_sigv4::sign::v4;
use reqwest::Client;
use serde_json::{json, Value};
use tracing::debug;

use memorus_core::config::VectorStoreConfig;
use memorus_core::error::{MemoryError, Result};
use memorus_core::filter::FilterExpression;
use memorus_core::traits::vector_store::{
    CollectionInfo, Payload, VectorRecord, VectorSearchResult, VectorStore,
};

const DEFAULT_REGION: &str = "us-east-1";
const SERVICE_NAME: &str = "neptune-graph";

/// Neptune Analytics-backed VectorStore using REST API with SigV4 signing.
pub struct NeptuneVectorStore {
    client: Client,
    /// Neptune Analytics endpoint (e.g. `https://<graph-id>.<region>.neptune-graph.amazonaws.com`)
    base_url: String,
    /// AWS region
    region: String,
    /// AWS credentials for SigV4 signing
    credentials: Credentials,
    /// Graph identifier
    graph_id: String,
}

impl NeptuneVectorStore {
    /// Create a new NeptuneVectorStore.
    ///
    /// Config fields:
    /// - `url`: Neptune Analytics graph endpoint URL
    /// - `extra.region`: AWS region (or `AWS_REGION` env var)
    /// - `extra.access_key_id`: AWS access key (or `AWS_ACCESS_KEY_ID` env var)
    /// - `extra.secret_access_key`: AWS secret key (or `AWS_SECRET_ACCESS_KEY` env var)
    /// - `extra.graph_id`: Neptune graph identifier
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let base_url = config
            .url
            .clone()
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Neptune requires 'url' (graph endpoint URL)".to_string(),
            })?
            .trim_end_matches('/')
            .to_string();

        let region = config
            .extra
            .get("region")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_REGION").ok())
            .or_else(|| std::env::var("AWS_DEFAULT_REGION").ok())
            .unwrap_or_else(|| DEFAULT_REGION.to_string());

        let access_key = config
            .extra
            .get("access_key_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_ACCESS_KEY_ID").ok())
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Neptune requires extra.access_key_id or AWS_ACCESS_KEY_ID env var"
                    .to_string(),
            })?;

        let secret_key = config
            .extra
            .get("secret_access_key")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_SECRET_ACCESS_KEY").ok())
            .ok_or_else(|| MemoryError::ConfigError {
                message:
                    "Neptune requires extra.secret_access_key or AWS_SECRET_ACCESS_KEY env var"
                        .to_string(),
            })?;

        let session_token = config
            .extra
            .get("session_token")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_SESSION_TOKEN").ok());

        let graph_id = config
            .extra
            .get("graph_id")
            .and_then(|v| v.as_str())
            .unwrap_or("default")
            .to_string();

        let credentials = Credentials::new(
            access_key,
            secret_key,
            session_token,
            None,
            "memorus-neptune",
        );

        let client = Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .connect_timeout(std::time::Duration::from_secs(10))
            .build()
            .map_err(|e| MemoryError::ConfigError {
                message: format!("Failed to build HTTP client: {e}"),
            })?;

        Ok(Self {
            client,
            base_url,
            region,
            credentials,
            graph_id,
        })
    }

    /// Sign an HTTP request with SigV4.
    fn sign_request(
        &self,
        method: &str,
        url: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<Vec<(String, String)>> {
        let identity = self.credentials.clone().into();
        let signing_settings = SigningSettings::default();
        let signing_params = v4::SigningParams::builder()
            .identity(&identity)
            .region(&self.region)
            .name(SERVICE_NAME)
            .time(SystemTime::now())
            .settings(signing_settings)
            .build()
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to build SigV4 signing params: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        let signable_request = SignableRequest::new(
            method,
            url,
            headers.iter().copied(),
            SignableBody::Bytes(body),
        )
        .map_err(|e| MemoryError::StorageError {
            message: format!("Failed to create signable request: {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;

        let signing_params = SigningParams::V4(signing_params);
        let (signing_instructions, _signature) = sign(signable_request, &signing_params)
            .map_err(|e| MemoryError::StorageError {
                message: format!("SigV4 signing failed: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?
            .into_parts();

        let mut signed_headers = Vec::new();
        for (name, value) in signing_instructions.headers() {
            signed_headers.push((name.to_string(), value.to_string()));
        }

        Ok(signed_headers)
    }

    /// Send a signed POST request with JSON body.
    async fn signed_post(&self, url: &str, body: &Value) -> Result<Value> {
        let body_bytes = serde_json::to_vec(body)?;
        let headers = [("content-type", "application/json")];

        let signed = self.sign_request("POST", url, &headers, &body_bytes)?;

        let mut builder = self.client.post(url);
        builder = builder.header("content-type", "application/json");
        for (name, value) in &signed {
            builder = builder.header(name.as_str(), value.as_str());
        }

        let resp = builder
            .body(body_bytes)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Neptune request failed: {e}"),
                source: Box::new(e),
            })?;

        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();

        if !status.is_success() {
            return Err(MemoryError::StorageError {
                message: format!("Neptune HTTP {status}: {text}"),
                source: Box::new(std::io::Error::other(format!("HTTP {status}: {text}"))),
            });
        }

        if text.is_empty() {
            Ok(json!({}))
        } else {
            serde_json::from_str(&text).map_err(|e| MemoryError::StorageError {
                message: format!("Neptune response parse error: {e}"),
                source: Box::new(e),
            })
        }
    }

    /// Send a signed GET request.
    #[allow(dead_code)]
    async fn signed_get(&self, url: &str) -> Result<Value> {
        let headers: [(&str, &str); 0] = [];
        let signed = self.sign_request("GET", url, &headers, &[])?;

        let mut builder = self.client.get(url);
        for (name, value) in &signed {
            builder = builder.header(name.as_str(), value.as_str());
        }

        let resp = builder.send().await.map_err(|e| MemoryError::StorageError {
            message: format!("Neptune request failed: {e}"),
            source: Box::new(e),
        })?;

        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();

        if !status.is_success() {
            return Err(MemoryError::StorageError {
                message: format!("Neptune HTTP {status}: {text}"),
                source: Box::new(std::io::Error::other(format!("HTTP {status}: {text}"))),
            });
        }

        if text.is_empty() {
            Ok(json!({}))
        } else {
            serde_json::from_str(&text).map_err(|e| MemoryError::StorageError {
                message: format!("Neptune response parse error: {e}"),
                source: Box::new(e),
            })
        }
    }

    /// Send a signed DELETE request with JSON body.
    #[allow(dead_code)]
    async fn signed_delete(&self, url: &str, body: &Value) -> Result<Value> {
        let body_bytes = serde_json::to_vec(body)?;
        let headers = [("content-type", "application/json")];

        let signed = self.sign_request("DELETE", url, &headers, &body_bytes)?;

        let mut builder = self.client.delete(url);
        builder = builder.header("content-type", "application/json");
        for (name, value) in &signed {
            builder = builder.header(name.as_str(), value.as_str());
        }

        let resp = builder
            .body(body_bytes)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Neptune request failed: {e}"),
                source: Box::new(e),
            })?;

        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();

        if !status.is_success() {
            return Err(MemoryError::StorageError {
                message: format!("Neptune HTTP {status}: {text}"),
                source: Box::new(std::io::Error::other(format!("HTTP {status}: {text}"))),
            });
        }

        if text.is_empty() {
            Ok(json!({}))
        } else {
            serde_json::from_str(&text).map_err(|e| MemoryError::StorageError {
                message: format!("Neptune response parse error: {e}"),
                source: Box::new(e),
            })
        }
    }

    /// Execute an OpenCypher query via Neptune Analytics.
    async fn execute_cypher(&self, query: &str, parameters: &Value) -> Result<Value> {
        let url = format!("{}/opencypher", self.base_url);
        let body = json!({
            "query": query,
            "parameters": parameters,
        });
        self.signed_post(&url, &body).await
    }

    /// Collection label for Neptune nodes (prefix with graph_id).
    fn collection_label(&self, col: &str) -> String {
        format!("{}_{}", self.graph_id, col.replace('-', "_"))
    }
}

/// Convert a FilterExpression to a Neptune OpenCypher WHERE clause fragment.
pub(crate) fn filter_to_neptune(
    filter: &FilterExpression,
    node_var: &str,
) -> Result<String> {
    use memorus_core::filter::{CompareOp, FilterExpression as FE};

    match filter {
        FE::And(exprs) => {
            let parts: Vec<String> = exprs
                .iter()
                .map(|e| filter_to_neptune(e, node_var))
                .collect::<Result<_>>()?;
            if parts.is_empty() {
                Ok("true".to_string())
            } else {
                Ok(format!("({})", parts.join(" AND ")))
            }
        }
        FE::Or(exprs) => {
            let parts: Vec<String> = exprs
                .iter()
                .map(|e| filter_to_neptune(e, node_var))
                .collect::<Result<_>>()?;
            if parts.is_empty() {
                Ok("false".to_string())
            } else {
                Ok(format!("({})", parts.join(" OR ")))
            }
        }
        FE::Not(expr) => {
            let inner = filter_to_neptune(expr, node_var)?;
            Ok(format!("NOT ({inner})"))
        }
        FE::Comparison { field, op, value } => {
            let prop = format!("{node_var}.`{field}`");
            let val_str = cypher_value(value);
            let op_str = match op {
                CompareOp::Eq => "=",
                CompareOp::Ne => "<>",
                CompareOp::Gt => ">",
                CompareOp::Gte => ">=",
                CompareOp::Lt => "<",
                CompareOp::Lte => "<=",
                CompareOp::In => return Ok(format!("{prop} IN {val_str}")),
                CompareOp::Nin => return Ok(format!("NOT ({prop} IN {val_str})")),
                CompareOp::Contains => return Ok(format!("{prop} CONTAINS {val_str}")),
                CompareOp::IContains => {
                    return Ok(format!("toLower({prop}) CONTAINS toLower({val_str})"));
                }
            };
            Ok(format!("{prop} {op_str} {val_str}"))
        }
    }
}

/// Format a JSON value as a Cypher literal.
fn cypher_value(value: &Value) -> String {
    match value {
        Value::String(s) => format!("'{}'", s.replace('\'', "\\'")),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        Value::Array(arr) => {
            let items: Vec<String> = arr.iter().map(cypher_value).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(_) => format!("'{}'", value),
    }
}

#[async_trait]
impl VectorStore for NeptuneVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        let label = self.collection_label(name);
        // Create a vector index on the label using Neptune Analytics API.
        let query = format!(
            "CREATE VECTOR INDEX IF NOT EXISTS FOR (n:`{label}`) ON (n.embedding) \
             OPTIONS {{dimension: {dimension}, similarity_function: 'cosine'}}"
        );
        self.execute_cypher(&query, &json!({})).await?;
        debug!("Neptune: created vector index for label '{label}' dimension={dimension}");
        Ok(())
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let label = self.collection_label(col);
        let mut ids = Vec::with_capacity(vectors.len());

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();
            let props = json!({
                "id": id,
                "embedding": vec,
                "payload": payload,
            });
            let query = format!(
                "CREATE (n:`{label}` {{id: $props.id, embedding: $props.embedding, payload: $props.payload}}) RETURN n.id"
            );
            self.execute_cypher(&query, &json!({"props": props})).await?;
            ids.push(id);
        }

        debug!("Neptune: inserted {} vectors into '{}'", ids.len(), label);
        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let label = self.collection_label(col);

        let mut conditions = vec![format!("n:`{label}`")];
        if let Some(f) = filters {
            conditions.push(filter_to_neptune(f, "n")?);
        }
        let where_clause = format!("WHERE {}", conditions.join(" AND "));

        let cypher = format!(
            "CALL neptune.algo.vectors.topKByEmbedding($query_vec, {{topK: {limit}}}) \
             YIELD node AS n, score \
             {where_clause} \
             RETURN n.id AS id, score, n.payload AS payload \
             LIMIT {limit}"
        );

        let result = self
            .execute_cypher(&cypher, &json!({"query_vec": query}))
            .await?;

        let results = result["results"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .map(|item| {
                        let id = item["id"].as_str().unwrap_or_default().to_string();
                        let score = item["score"].as_f64().unwrap_or(0.0);
                        let payload: Payload = item
                            .get("payload")
                            .and_then(|v| serde_json::from_value(v.clone()).ok())
                            .unwrap_or_default();
                        VectorSearchResult { id, score, payload }
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(results)
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        let label = self.collection_label(col);
        let query = format!(
            "MATCH (n:`{label}`) WHERE n.id IN $ids DETACH DELETE n"
        );
        self.execute_cypher(&query, &json!({"ids": ids})).await?;
        debug!("Neptune: deleted {} vectors from '{}'", ids.len(), label);
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        let label = self.collection_label(col);

        let mut set_parts = Vec::new();
        let mut params = json!({"id": id});

        if let Some(v) = vector {
            set_parts.push("n.embedding = $vec".to_string());
            params["vec"] = json!(v);
        }
        if let Some(p) = payload {
            set_parts.push("n.payload = $payload".to_string());
            params["payload"] = serde_json::to_value(p)?;
        }

        if set_parts.is_empty() {
            return Ok(());
        }

        let query = format!(
            "MATCH (n:`{label}` {{id: $id}}) SET {}",
            set_parts.join(", ")
        );
        self.execute_cypher(&query, &params).await?;
        debug!("Neptune: updated vector '{id}' in '{label}'");
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let label = self.collection_label(col);
        let query = format!(
            "MATCH (n:`{label}` {{id: $id}}) RETURN n.id AS id, n.embedding AS vector, n.payload AS payload"
        );
        let result = self.execute_cypher(&query, &json!({"id": id})).await?;

        let records = result["results"].as_array();
        if let Some(arr) = records {
            if let Some(item) = arr.first() {
                let vector: Option<Vec<f32>> = item["vector"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect());
                let payload: Payload = item
                    .get("payload")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_default();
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
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        let label = self.collection_label(col);
        let num = limit.unwrap_or(100);

        let where_clause = if let Some(f) = filters {
            let cond = filter_to_neptune(f, "n")?;
            format!("WHERE {cond}")
        } else {
            String::new()
        };

        let query = format!(
            "MATCH (n:`{label}`) {where_clause} RETURN n.id AS id, n.embedding AS vector, n.payload AS payload LIMIT {num}"
        );

        let result = self.execute_cypher(&query, &json!({})).await?;

        let records = result["results"]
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
                            .get("payload")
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
        let query = "CALL db.labels() YIELD label RETURN label".to_string();
        let result = self.execute_cypher(&query, &json!({})).await?;

        let prefix = format!("{}_", self.graph_id);
        let cols = result["results"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        let label = item["label"].as_str()?;
                        if label.starts_with(&prefix) {
                            Some(label[prefix.len()..].replace('_', "-"))
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(cols)
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let label = self.collection_label(name);
        let query = format!("MATCH (n:`{label}`) DETACH DELETE n");
        self.execute_cypher(&query, &json!({})).await?;
        debug!("Neptune: deleted collection '{label}'");
        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let label = self.collection_label(name);
        let query = format!(
            "MATCH (n:`{label}`) RETURN count(n) AS cnt, \
             CASE WHEN count(n) > 0 THEN size(head(collect(n.embedding))) ELSE 0 END AS dim"
        );
        let result = self.execute_cypher(&query, &json!({})).await?;

        let count = result["results"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|item| item["cnt"].as_u64())
            .unwrap_or(0);

        let dimension = result["results"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|item| item["dim"].as_u64())
            .unwrap_or(0) as usize;

        Ok(CollectionInfo {
            name: name.to_string(),
            dimension,
            count,
        })
    }

    async fn reset(&self) -> Result<()> {
        let prefix = format!("{}_", self.graph_id);
        let labels_result = self
            .execute_cypher("CALL db.labels() YIELD label RETURN label", &json!({}))
            .await?;

        if let Some(arr) = labels_result["results"].as_array() {
            for item in arr {
                if let Some(label) = item["label"].as_str() {
                    if label.starts_with(&prefix) {
                        let query = format!("MATCH (n:`{label}`) DETACH DELETE n");
                        self.execute_cypher(&query, &json!({})).await?;
                    }
                }
            }
        }

        debug!("Neptune: reset all collections with prefix '{prefix}'");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_neptune_new_missing_url() {
        let config = VectorStoreConfig {
            provider: "neptune".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let result = NeptuneVectorStore::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_neptune_new_missing_credentials() {
        // Ensure env vars are not set for this test
        let had_key = std::env::var("AWS_ACCESS_KEY_ID").ok();
        let had_secret = std::env::var("AWS_SECRET_ACCESS_KEY").ok();
        // SAFETY: test-only env manipulation, tests run serially for this module
        unsafe {
            std::env::remove_var("AWS_ACCESS_KEY_ID");
            std::env::remove_var("AWS_SECRET_ACCESS_KEY");
        }

        let config = VectorStoreConfig {
            provider: "neptune".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://graph-123.us-east-1.neptune-graph.amazonaws.com".to_string()),
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let result = NeptuneVectorStore::new(&config);
        assert!(result.is_err());

        // Restore env vars
        unsafe {
            if let Some(k) = had_key {
                std::env::set_var("AWS_ACCESS_KEY_ID", k);
            }
            if let Some(s) = had_secret {
                std::env::set_var("AWS_SECRET_ACCESS_KEY", s);
            }
        }
    }

    #[test]
    fn test_neptune_new_success() {
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "access_key_id".to_string(),
            Value::String("AKIAIOSFODNN7EXAMPLE".to_string()),
        );
        extra.insert(
            "secret_access_key".to_string(),
            Value::String("wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".to_string()),
        );
        extra.insert(
            "region".to_string(),
            Value::String("us-west-2".to_string()),
        );
        extra.insert(
            "graph_id".to_string(),
            Value::String("g-12345".to_string()),
        );

        let config = VectorStoreConfig {
            provider: "neptune".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://graph-123.us-west-2.neptune-graph.amazonaws.com".to_string()),
            api_key: None,
            path: None,
            embedding_dims: None,
            extra,
        };
        let store = NeptuneVectorStore::new(&config).unwrap();
        assert_eq!(store.region, "us-west-2");
        assert_eq!(store.graph_id, "g-12345");
    }

    #[test]
    fn test_filter_to_neptune_eq() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::Eq,
            value: Value::String("rust".to_string()),
        };
        let result = filter_to_neptune(&filter, "n").unwrap();
        assert_eq!(result, "n.`tag` = 'rust'");
    }

    #[test]
    fn test_filter_to_neptune_and() {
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
        let result = filter_to_neptune(&filter, "n").unwrap();
        assert_eq!(result, "(n.`a` = 1 AND n.`b` > 2)");
    }

    #[test]
    fn test_filter_to_neptune_or() {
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
        let result = filter_to_neptune(&filter, "n").unwrap();
        assert_eq!(result, "(n.`x` = 'a' OR n.`y` = 'b')");
    }

    #[test]
    fn test_filter_to_neptune_not() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "active".to_string(),
            op: CompareOp::Eq,
            value: Value::Bool(true),
        }));
        let result = filter_to_neptune(&filter, "n").unwrap();
        assert_eq!(result, "NOT (n.`active` = true)");
    }

    #[test]
    fn test_filter_to_neptune_in() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::In,
            value: Value::Array(vec![
                Value::String("rust".to_string()),
                Value::String("python".to_string()),
            ]),
        };
        let result = filter_to_neptune(&filter, "n").unwrap();
        assert_eq!(result, "n.`tag` IN ['rust', 'python']");
    }

    #[test]
    fn test_filter_to_neptune_contains() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::Contains,
            value: Value::String("test".to_string()),
        };
        let result = filter_to_neptune(&filter, "n").unwrap();
        assert_eq!(result, "n.`content` CONTAINS 'test'");
    }

    #[test]
    fn test_collection_label() {
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "access_key_id".to_string(),
            Value::String("AKIAIOSFODNN7EXAMPLE".to_string()),
        );
        extra.insert(
            "secret_access_key".to_string(),
            Value::String("wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".to_string()),
        );
        extra.insert(
            "graph_id".to_string(),
            Value::String("g1".to_string()),
        );

        let config = VectorStoreConfig {
            provider: "neptune".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://example.amazonaws.com".to_string()),
            api_key: None,
            path: None,
            embedding_dims: None,
            extra,
        };
        let store = NeptuneVectorStore::new(&config).unwrap();
        assert_eq!(store.collection_label("my-col"), "g1_my_col");
    }

    #[tokio::test]
    #[ignore]
    async fn test_neptune_integration() {
        // Requires a real Neptune Analytics instance
        let config = VectorStoreConfig {
            provider: "neptune".to_string(),
            collection_name: "test".to_string(),
            url: std::env::var("NEPTUNE_ENDPOINT").ok(),
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };

        let store = NeptuneVectorStore::new(&config).unwrap();
        store.create_col("test", 384).await.unwrap();

        let vecs = vec![vec![0.1_f32; 384]];
        let payloads = vec![{
            let mut p = Payload::new();
            p.insert("content".to_string(), Value::String("test".to_string()));
            p
        }];
        let ids = store.insert("test", &vecs, &payloads).await.unwrap();
        assert_eq!(ids.len(), 1);

        let results = store
            .search("test", &vec![0.1_f32; 384], 5, None)
            .await
            .unwrap();
        assert!(!results.is_empty());

        store.delete("test", &ids).await.unwrap();
    }
}
