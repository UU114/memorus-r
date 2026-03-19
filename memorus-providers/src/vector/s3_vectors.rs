//! S3 Vectors VectorStore implementation via REST API with SigV4 signing.
//!
//! Amazon S3 Vectors is a vector storage service integrated with S3.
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
use tracing::{debug, warn};

use memorus_core::config::VectorStoreConfig;
use memorus_core::error::{MemoryError, Result};
use memorus_core::filter::FilterExpression;
use memorus_core::traits::vector_store::{
    CollectionInfo, Payload, VectorRecord, VectorSearchResult, VectorStore,
};

const DEFAULT_REGION: &str = "us-east-1";
const SERVICE_NAME: &str = "s3vectors";

/// S3 Vectors-backed VectorStore using REST API with SigV4 signing.
pub struct S3VectorStore {
    client: Client,
    /// S3 Vectors endpoint URL
    base_url: String,
    /// AWS region
    region: String,
    /// AWS credentials for SigV4 signing
    credentials: Credentials,
    /// Vector bucket name
    bucket_name: String,
}

impl S3VectorStore {
    /// Create a new S3VectorStore.
    ///
    /// Config fields:
    /// - `url`: S3 Vectors endpoint URL (optional, auto-constructed from region)
    /// - `extra.region`: AWS region (or `AWS_REGION` env var)
    /// - `extra.access_key_id`: AWS access key (or `AWS_ACCESS_KEY_ID` env var)
    /// - `extra.secret_access_key`: AWS secret key (or `AWS_SECRET_ACCESS_KEY` env var)
    /// - `extra.bucket_name`: S3 Vectors bucket name
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let region = config
            .extra
            .get("region")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_REGION").ok())
            .or_else(|| std::env::var("AWS_DEFAULT_REGION").ok())
            .unwrap_or_else(|| DEFAULT_REGION.to_string());

        let base_url = config
            .url
            .clone()
            .unwrap_or_else(|| {
                format!(
                    "https://{}.s3vectors.{}.amazonaws.com",
                    config
                        .extra
                        .get("bucket_name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("default"),
                    region
                )
            })
            .trim_end_matches('/')
            .to_string();

        let access_key = config
            .extra
            .get("access_key_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_ACCESS_KEY_ID").ok())
            .ok_or_else(|| MemoryError::ConfigError {
                message: "S3 Vectors requires extra.access_key_id or AWS_ACCESS_KEY_ID env var"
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
                    "S3 Vectors requires extra.secret_access_key or AWS_SECRET_ACCESS_KEY env var"
                        .to_string(),
            })?;

        let session_token = config
            .extra
            .get("session_token")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_SESSION_TOKEN").ok());

        let bucket_name = config
            .extra
            .get("bucket_name")
            .and_then(|v| v.as_str())
            .unwrap_or("default")
            .to_string();

        let credentials = Credentials::new(
            access_key,
            secret_key,
            session_token,
            None,
            "memorus-s3-vectors",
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
            bucket_name,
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
                message: format!("S3 Vectors request failed: {e}"),
                source: Box::new(e),
            })?;

        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();

        if !status.is_success() {
            return Err(MemoryError::StorageError {
                message: format!("S3 Vectors HTTP {status}: {text}"),
                source: Box::new(std::io::Error::other(format!("HTTP {status}: {text}"))),
            });
        }

        if text.is_empty() {
            Ok(json!({}))
        } else {
            serde_json::from_str(&text).map_err(|e| MemoryError::StorageError {
                message: format!("S3 Vectors response parse error: {e}"),
                source: Box::new(e),
            })
        }
    }

    /// Send a signed GET request.
    async fn signed_get(&self, url: &str) -> Result<Value> {
        let headers: [(&str, &str); 0] = [];
        let signed = self.sign_request("GET", url, &headers, &[])?;

        let mut builder = self.client.get(url);
        for (name, value) in &signed {
            builder = builder.header(name.as_str(), value.as_str());
        }

        let resp = builder.send().await.map_err(|e| MemoryError::StorageError {
            message: format!("S3 Vectors request failed: {e}"),
            source: Box::new(e),
        })?;

        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();

        if !status.is_success() {
            return Err(MemoryError::StorageError {
                message: format!("S3 Vectors HTTP {status}: {text}"),
                source: Box::new(std::io::Error::other(format!("HTTP {status}: {text}"))),
            });
        }

        if text.is_empty() {
            Ok(json!({}))
        } else {
            serde_json::from_str(&text).map_err(|e| MemoryError::StorageError {
                message: format!("S3 Vectors response parse error: {e}"),
                source: Box::new(e),
            })
        }
    }

    /// Send a signed DELETE request with JSON body.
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
                message: format!("S3 Vectors request failed: {e}"),
                source: Box::new(e),
            })?;

        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();

        if !status.is_success() {
            return Err(MemoryError::StorageError {
                message: format!("S3 Vectors HTTP {status}: {text}"),
                source: Box::new(std::io::Error::other(format!("HTTP {status}: {text}"))),
            });
        }

        if text.is_empty() {
            Ok(json!({}))
        } else {
            serde_json::from_str(&text).map_err(|e| MemoryError::StorageError {
                message: format!("S3 Vectors response parse error: {e}"),
                source: Box::new(e),
            })
        }
    }
}

/// Convert a FilterExpression to S3 Vectors metadata filter format.
///
/// S3 Vectors uses a JSON-based filter format for metadata filtering.
pub(crate) fn filter_to_s3_vectors(
    filter: &FilterExpression,
) -> Result<Value> {
    use memorus_core::filter::{CompareOp, FilterExpression as FE};

    match filter {
        FE::And(exprs) => {
            let children: Vec<Value> = exprs
                .iter()
                .map(filter_to_s3_vectors)
                .collect::<Result<_>>()?;
            Ok(json!({ "and": children }))
        }
        FE::Or(exprs) => {
            let children: Vec<Value> = exprs
                .iter()
                .map(filter_to_s3_vectors)
                .collect::<Result<_>>()?;
            Ok(json!({ "or": children }))
        }
        FE::Not(expr) => {
            let inner = filter_to_s3_vectors(expr)?;
            Ok(json!({ "not": inner }))
        }
        FE::Comparison { field, op, value } => {
            let op_str = match op {
                CompareOp::Eq => "eq",
                CompareOp::Ne => "ne",
                CompareOp::Gt => "gt",
                CompareOp::Gte => "gte",
                CompareOp::Lt => "lt",
                CompareOp::Lte => "lte",
                CompareOp::In => "in",
                CompareOp::Nin => {
                    // S3 Vectors: use not(in(...))
                    let inner = json!({
                        "in": {
                            "key": field,
                            "value": value,
                        }
                    });
                    return Ok(json!({ "not": inner }));
                }
                CompareOp::Contains => "contains",
                CompareOp::IContains => {
                    return Err(MemoryError::FilterError {
                        message:
                            "S3 Vectors does not support case-insensitive contains".to_string(),
                    });
                }
            };
            Ok(json!({
                op_str: {
                    "key": field,
                    "value": value,
                }
            }))
        }
    }
}

#[async_trait]
impl VectorStore for S3VectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        let url = format!("{}/indexes", self.base_url);

        let body = json!({
            "indexName": name,
            "dimension": dimension,
            "distanceMetric": "cosine",
        });

        let result = self.signed_post(&url, &body).await;
        match result {
            Ok(_) => {
                debug!(
                    "S3 Vectors: created index '{name}' dimension={dimension}"
                );
                Ok(())
            }
            Err(e) => {
                // Check for already-exists error
                let msg = e.to_string();
                if msg.contains("already exists") || msg.contains("409") {
                    debug!("S3 Vectors: index '{name}' already exists");
                    Ok(())
                } else {
                    Err(e)
                }
            }
        }
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let url = format!("{}/indexes/{}/vectors", self.base_url, col);

        let mut items = Vec::with_capacity(vectors.len());
        let mut ids = Vec::with_capacity(vectors.len());

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();
            items.push(json!({
                "key": id,
                "data": {
                    "float32": vec,
                },
                "metadata": payload,
            }));
            ids.push(id);
        }

        let body = json!({ "vectors": items });
        self.signed_post(&url, &body).await?;

        debug!("S3 Vectors: put {} vectors into '{col}'", ids.len());
        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let url = format!("{}/indexes/{}/vectors/query", self.base_url, col);

        let mut body = json!({
            "queryVector": {
                "float32": query,
            },
            "topK": limit,
            "includeMetadata": true,
        });

        if let Some(filter) = filters {
            let filter_json = filter_to_s3_vectors(filter)?;
            body["filter"] = filter_json;
        }

        let data = self.signed_post(&url, &body).await?;

        let results = data["vectors"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .map(|item| {
                        let id = item["key"].as_str().unwrap_or_default().to_string();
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

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        let url = format!("{}/indexes/{}/vectors/delete", self.base_url, col);

        let body = json!({ "keys": ids });
        self.signed_post(&url, &body).await?;

        debug!("S3 Vectors: deleted {} vectors from '{col}'", ids.len());
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        // S3 Vectors uses put (upsert) for updates
        let url = format!("{}/indexes/{}/vectors", self.base_url, col);

        let mut item = json!({ "key": id });

        if let Some(v) = vector {
            item["data"] = json!({ "float32": v });
        }
        if let Some(p) = payload {
            item["metadata"] = serde_json::to_value(p)?;
        }

        let body = json!({ "vectors": [item] });
        self.signed_post(&url, &body).await?;

        debug!("S3 Vectors: updated vector '{id}' in '{col}'");
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let url = format!("{}/indexes/{}/vectors/get", self.base_url, col);

        let body = json!({
            "keys": [id],
            "includeData": true,
            "includeMetadata": true,
        });

        let data = self.signed_post(&url, &body).await?;

        let vectors = data["vectors"].as_array();
        if let Some(arr) = vectors {
            if let Some(item) = arr.first() {
                if item.is_null() || item["key"].is_null() {
                    return Ok(None);
                }

                let vector: Option<Vec<f32>> = item["data"]["float32"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect());

                let payload: Payload = item
                    .get("metadata")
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
        _filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        let url = format!("{}/indexes/{}/vectors/list", self.base_url, col);
        let num = limit.unwrap_or(100);

        let body = json!({
            "limit": num,
            "includeData": true,
            "includeMetadata": true,
        });

        let data = self.signed_post(&url, &body).await?;

        let records = data["vectors"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter(|item| !item.is_null())
                    .map(|item| {
                        let id = item["key"].as_str().unwrap_or_default().to_string();
                        let vector: Option<Vec<f32>> = item["data"]["float32"]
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
        let url = format!("{}/indexes", self.base_url);

        let data = self.signed_get(&url).await?;

        let cols = data["indexes"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        item["indexName"]
                            .as_str()
                            .map(|s| s.to_string())
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(cols)
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let url = format!("{}/indexes/{}", self.base_url, name);

        let result = self.signed_delete(&url, &json!({})).await;
        match result {
            Ok(_) => {
                debug!("S3 Vectors: deleted index '{name}'");
                Ok(())
            }
            Err(e) => {
                let msg = e.to_string();
                if msg.contains("not found") || msg.contains("404") {
                    warn!("S3 Vectors: index '{name}' not found for deletion");
                    Ok(())
                } else {
                    Err(e)
                }
            }
        }
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let url = format!("{}/indexes/{}", self.base_url, name);

        let data = self.signed_get(&url).await?;

        let dimension = data["dimension"].as_u64().unwrap_or(0) as usize;
        let count = data["vectorCount"]
            .as_u64()
            .or_else(|| data["count"].as_u64())
            .unwrap_or(0);

        Ok(CollectionInfo {
            name: name.to_string(),
            dimension,
            count,
        })
    }

    async fn reset(&self) -> Result<()> {
        // List and delete all indexes
        let cols = self.list_cols().await?;
        for col in &cols {
            self.delete_col(col).await?;
        }
        debug!(
            "S3 Vectors: reset — deleted {} indexes from bucket '{}'",
            cols.len(),
            self.bucket_name
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_s3_vectors_new_missing_credentials() {
        // Ensure env vars are not set for this test
        let had_key = std::env::var("AWS_ACCESS_KEY_ID").ok();
        let had_secret = std::env::var("AWS_SECRET_ACCESS_KEY").ok();
        // SAFETY: test-only env manipulation, tests run serially for this module
        unsafe {
            std::env::remove_var("AWS_ACCESS_KEY_ID");
            std::env::remove_var("AWS_SECRET_ACCESS_KEY");
        }

        let config = VectorStoreConfig {
            provider: "s3-vectors".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://example.s3vectors.amazonaws.com".to_string()),
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let result = S3VectorStore::new(&config);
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
    fn test_s3_vectors_new_success() {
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
            "bucket_name".to_string(),
            Value::String("my-vectors".to_string()),
        );

        let config = VectorStoreConfig {
            provider: "s3-vectors".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://my-vectors.s3vectors.us-west-2.amazonaws.com".to_string()),
            api_key: None,
            path: None,
            embedding_dims: None,
            extra,
        };
        let store = S3VectorStore::new(&config).unwrap();
        assert_eq!(store.region, "us-west-2");
        assert_eq!(store.bucket_name, "my-vectors");
    }

    #[test]
    fn test_s3_vectors_auto_url() {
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
            Value::String("eu-west-1".to_string()),
        );
        extra.insert(
            "bucket_name".to_string(),
            Value::String("mybucket".to_string()),
        );

        let config = VectorStoreConfig {
            provider: "s3-vectors".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: None,
            path: None,
            embedding_dims: None,
            extra,
        };
        let store = S3VectorStore::new(&config).unwrap();
        assert_eq!(
            store.base_url,
            "https://mybucket.s3vectors.eu-west-1.amazonaws.com"
        );
    }

    #[test]
    fn test_filter_to_s3_vectors_eq() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::Eq,
            value: Value::String("rust".to_string()),
        };
        let result = filter_to_s3_vectors(&filter).unwrap();
        assert_eq!(result["eq"]["key"], "tag");
        assert_eq!(result["eq"]["value"], "rust");
    }

    #[test]
    fn test_filter_to_s3_vectors_and() {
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
        let result = filter_to_s3_vectors(&filter).unwrap();
        assert!(result.get("and").is_some());
        assert_eq!(result["and"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn test_filter_to_s3_vectors_not() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "active".to_string(),
            op: CompareOp::Eq,
            value: Value::Bool(true),
        }));
        let result = filter_to_s3_vectors(&filter).unwrap();
        assert!(result.get("not").is_some());
    }

    #[test]
    fn test_filter_to_s3_vectors_in() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::In,
            value: Value::Array(vec![
                Value::String("rust".to_string()),
                Value::String("python".to_string()),
            ]),
        };
        let result = filter_to_s3_vectors(&filter).unwrap();
        assert_eq!(result["in"]["key"], "tag");
    }

    #[test]
    fn test_filter_to_s3_vectors_nin() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::Nin,
            value: Value::Array(vec![
                Value::String("rust".to_string()),
            ]),
        };
        let result = filter_to_s3_vectors(&filter).unwrap();
        // Nin maps to not(in(...))
        assert!(result.get("not").is_some());
        assert_eq!(result["not"]["in"]["key"], "tag");
    }

    #[test]
    fn test_filter_to_s3_vectors_icontains_unsupported() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::IContains,
            value: Value::String("test".to_string()),
        };
        let result = filter_to_s3_vectors(&filter);
        assert!(result.is_err());
    }

    #[tokio::test]
    #[ignore]
    async fn test_s3_vectors_integration() {
        // Requires a real S3 Vectors instance
        let config = VectorStoreConfig {
            provider: "s3-vectors".to_string(),
            collection_name: "test".to_string(),
            url: std::env::var("S3_VECTORS_URL").ok(),
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };

        let store = S3VectorStore::new(&config).unwrap();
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
