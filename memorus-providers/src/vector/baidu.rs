//! Baidu VectorDB VectorStore implementation via REST API.
//!
//! Baidu VectorDB provides vector similarity search as a cloud service.
//! Authentication via API Key Bearer token.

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

/// Baidu VectorDB-backed VectorStore using REST API.
pub struct BaiduVectorStore {
    client: Client,
    /// Baidu VectorDB endpoint (e.g. `https://vdb.bj.baidubce.com`)
    base_url: String,
    /// API key for authentication
    api_key: String,
    /// Database name
    database: String,
    /// Account name
    account: String,
}

impl BaiduVectorStore {
    /// Create a new BaiduVectorStore.
    ///
    /// Config fields:
    /// - `url`: Baidu VectorDB endpoint URL
    /// - `api_key`: API key for authentication
    /// - `extra.database`: Database name (default: `default`)
    /// - `extra.account`: Account ID (default: `root`)
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let base_url = config
            .url
            .clone()
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Baidu VectorDB requires 'url' (endpoint URL)".to_string(),
            })?
            .trim_end_matches('/')
            .to_string();

        let api_key = config
            .api_key
            .clone()
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Baidu VectorDB requires 'api_key'".to_string(),
            })?;

        let database = config
            .extra
            .get("database")
            .and_then(|v| v.as_str())
            .unwrap_or("default")
            .to_string();

        let account = config
            .extra
            .get("account")
            .and_then(|v| v.as_str())
            .unwrap_or("root")
            .to_string();

        let client = default_http_client()?;

        Ok(Self {
            client,
            base_url,
            api_key,
            database,
            account,
        })
    }

    /// Build the API URL for a given path.
    fn api_url(&self, path: &str) -> String {
        format!("{}/{}", self.base_url, path)
    }

    /// Add auth headers for Baidu VectorDB.
    fn auth(&self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let b = builder
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json");
        if !self.account.is_empty() {
            b.header("X-Account", &self.account)
        } else {
            b
        }
    }
}

/// Convert a FilterExpression to Baidu VectorDB filter format.
///
/// Baidu VectorDB uses a JSON-based filter format similar to MongoDB.
pub(crate) fn filter_to_baidu(
    filter: &FilterExpression,
) -> Result<Value> {
    use memorus_core::filter::{CompareOp, FilterExpression as FE};

    match filter {
        FE::And(exprs) => {
            let children: Vec<Value> = exprs
                .iter()
                .map(filter_to_baidu)
                .collect::<Result<_>>()?;
            Ok(json!({ "$and": children }))
        }
        FE::Or(exprs) => {
            let children: Vec<Value> = exprs
                .iter()
                .map(filter_to_baidu)
                .collect::<Result<_>>()?;
            Ok(json!({ "$or": children }))
        }
        FE::Not(expr) => {
            let inner = filter_to_baidu(expr)?;
            Ok(json!({ "$not": inner }))
        }
        FE::Comparison { field, op, value } => {
            let op_str = match op {
                CompareOp::Eq => "$eq",
                CompareOp::Ne => "$ne",
                CompareOp::Gt => "$gt",
                CompareOp::Gte => "$gte",
                CompareOp::Lt => "$lt",
                CompareOp::Lte => "$lte",
                CompareOp::In => "$in",
                CompareOp::Nin => "$nin",
                CompareOp::Contains | CompareOp::IContains => {
                    return Err(MemoryError::FilterError {
                        message: format!(
                            "Baidu VectorDB does not support {op:?} filter operator"
                        ),
                    });
                }
            };
            Ok(json!({ field.clone(): { op_str: value } }))
        }
    }
}

#[async_trait]
impl VectorStore for BaiduVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        let url = self.api_url("api/v1/collection/create");

        let body = json!({
            "database": self.database,
            "collection": name,
            "replicaNum": 1,
            "shardNum": 1,
            "indexes": [
                {
                    "fieldName": "id",
                    "fieldType": "string",
                    "indexType": "primaryKey"
                },
                {
                    "fieldName": "vector",
                    "fieldType": "vector",
                    "indexType": "HNSW",
                    "dimension": dimension,
                    "metricType": "COSINE",
                    "params": {
                        "M": 16,
                        "efConstruction": 200
                    }
                }
            ]
        });

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Baidu create_col failed: {e}"),
                source: Box::new(e),
            })?;

        // Baidu may return conflict if collection already exists
        if resp.status() == reqwest::StatusCode::CONFLICT {
            debug!("Baidu: collection '{name}' already exists");
            return Ok(());
        }

        check_response(resp).await?;
        debug!("Baidu: created collection '{name}' dimension={dimension}");
        Ok(())
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let url = self.api_url("api/v1/document/upsert");

        let mut documents = Vec::with_capacity(vectors.len());
        let mut ids = Vec::with_capacity(vectors.len());

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();
            let mut doc = json!({
                "id": id,
                "vector": vec,
            });

            // Flatten payload into document fields
            if let Some(obj) = doc.as_object_mut() {
                for (k, v) in payload {
                    obj.insert(k.clone(), v.clone());
                }
            }

            documents.push(doc);
            ids.push(id);
        }

        let body = json!({
            "database": self.database,
            "collection": col,
            "documents": documents,
        });

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Baidu insert failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Baidu: upserted {} documents into '{col}'", ids.len());
        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let url = self.api_url("api/v1/document/search");

        let mut body = json!({
            "database": self.database,
            "collection": col,
            "search": {
                "vectors": {
                    "vector": [query],
                },
                "limit": limit,
            },
        });

        if let Some(filter) = filters {
            let filter_json = filter_to_baidu(filter)?;
            body["search"]["filter"] = filter_json;
        }

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Baidu search failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Baidu search response parse error: {e}"),
            source: Box::new(e),
        })?;

        // Response: { documents: [[{ id, score, ... }]] }
        let results = data["documents"]
            .as_array()
            .and_then(|outer| outer.first())
            .and_then(|inner| inner.as_array())
            .map(|docs| {
                docs.iter()
                    .map(|doc| {
                        let id = doc["id"].as_str().unwrap_or_default().to_string();
                        let score = doc["score"].as_f64().unwrap_or(0.0);

                        // Extract payload (all fields except id, vector, score)
                        let mut payload = Payload::new();
                        if let Some(obj) = doc.as_object() {
                            for (k, v) in obj {
                                if k != "id" && k != "vector" && k != "score" {
                                    payload.insert(k.clone(), v.clone());
                                }
                            }
                        }

                        VectorSearchResult { id, score, payload }
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(results)
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        let url = self.api_url("api/v1/document/delete");

        let body = json!({
            "database": self.database,
            "collection": col,
            "documentIds": ids,
        });

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Baidu delete failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Baidu: deleted {} documents from '{col}'", ids.len());
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        let url = self.api_url("api/v1/document/upsert");

        let mut doc = json!({ "id": id });

        if let Some(v) = vector {
            doc["vector"] = json!(v);
        }
        if let Some(p) = payload {
            if let Some(obj) = doc.as_object_mut() {
                for (k, v) in p {
                    obj.insert(k.clone(), v.clone());
                }
            }
        }

        let body = json!({
            "database": self.database,
            "collection": col,
            "documents": [doc],
        });

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Baidu update failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Baidu: updated document '{id}' in '{col}'");
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let url = self.api_url("api/v1/document/query");

        let body = json!({
            "database": self.database,
            "collection": col,
            "documentIds": [id],
            "outputFields": ["id", "vector"],
            "retrieveVector": true,
        });

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Baidu get failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Baidu get response parse error: {e}"),
            source: Box::new(e),
        })?;

        let documents = data["documents"].as_array();
        if let Some(docs) = documents {
            if let Some(doc) = docs.first() {
                if doc.is_null() {
                    return Ok(None);
                }

                let vector: Option<Vec<f32>> = doc["vector"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect());

                let mut payload = Payload::new();
                if let Some(obj) = doc.as_object() {
                    for (k, v) in obj {
                        if k != "id" && k != "vector" {
                            payload.insert(k.clone(), v.clone());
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
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        let url = self.api_url("api/v1/document/query");
        let num = limit.unwrap_or(100);

        let mut body = json!({
            "database": self.database,
            "collection": col,
            "limit": num,
            "retrieveVector": true,
        });

        if let Some(filter) = filters {
            let filter_json = filter_to_baidu(filter)?;
            body["filter"] = filter_json;
        }

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Baidu list failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Baidu list response parse error: {e}"),
            source: Box::new(e),
        })?;

        let records = data["documents"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter(|doc| !doc.is_null())
                    .map(|doc| {
                        let id = doc["id"].as_str().unwrap_or_default().to_string();
                        let vector: Option<Vec<f32>> = doc["vector"]
                            .as_array()
                            .map(|a| {
                                a.iter()
                                    .filter_map(|v| v.as_f64().map(|x| x as f32))
                                    .collect()
                            });
                        let mut payload = Payload::new();
                        if let Some(obj) = doc.as_object() {
                            for (k, v) in obj {
                                if k != "id" && k != "vector" {
                                    payload.insert(k.clone(), v.clone());
                                }
                            }
                        }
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
        let url = self.api_url("api/v1/collection/list");

        let body = json!({
            "database": self.database,
        });

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Baidu list_cols failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Baidu list_cols parse error: {e}"),
            source: Box::new(e),
        })?;

        let cols = data["collections"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        item["collectionName"]
                            .as_str()
                            .or_else(|| item.as_str())
                            .map(|s| s.to_string())
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(cols)
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let url = self.api_url("api/v1/collection/drop");

        let body = json!({
            "database": self.database,
            "collection": name,
        });

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Baidu delete_col failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            warn!("Baidu: collection '{name}' not found for deletion");
            return Ok(());
        }

        check_response(resp).await?;
        debug!("Baidu: dropped collection '{name}'");
        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let url = self.api_url("api/v1/collection/describe");

        let body = json!({
            "database": self.database,
            "collection": name,
        });

        let resp = self
            .auth(self.client.post(&url))
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Baidu col_info failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Baidu col_info parse error: {e}"),
            source: Box::new(e),
        })?;

        let collection = &data["collection"];
        let dimension = collection["indexes"]
            .as_array()
            .and_then(|arr| {
                arr.iter().find_map(|idx| {
                    if idx["fieldType"].as_str() == Some("vector") {
                        idx["dimension"].as_u64().map(|d| d as usize)
                    } else {
                        None
                    }
                })
            })
            .unwrap_or(0);

        let count = collection["documentCount"]
            .as_u64()
            .or_else(|| data["documentCount"].as_u64())
            .unwrap_or(0);

        Ok(CollectionInfo {
            name: name.to_string(),
            dimension,
            count,
        })
    }

    async fn reset(&self) -> Result<()> {
        // List and drop all collections in the database
        let cols = self.list_cols().await?;
        for col in &cols {
            self.delete_col(col).await?;
        }
        debug!(
            "Baidu: reset — dropped {} collections from database '{}'",
            cols.len(),
            self.database
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_baidu_new_missing_url() {
        let config = VectorStoreConfig {
            provider: "baidu".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: Some("key".to_string()),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let result = BaiduVectorStore::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_baidu_new_missing_api_key() {
        let config = VectorStoreConfig {
            provider: "baidu".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://vdb.bj.baidubce.com".to_string()),
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let result = BaiduVectorStore::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_baidu_new_success() {
        let config = VectorStoreConfig {
            provider: "baidu".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://vdb.bj.baidubce.com".to_string()),
            api_key: Some("my-api-key".to_string()),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let store = BaiduVectorStore::new(&config).unwrap();
        assert_eq!(store.base_url, "https://vdb.bj.baidubce.com");
        assert_eq!(store.database, "default");
        assert_eq!(store.account, "root");
    }

    #[test]
    fn test_baidu_new_with_database() {
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "database".to_string(),
            Value::String("mydb".to_string()),
        );
        extra.insert(
            "account".to_string(),
            Value::String("user1".to_string()),
        );

        let config = VectorStoreConfig {
            provider: "baidu".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://vdb.bj.baidubce.com".to_string()),
            api_key: Some("my-api-key".to_string()),
            path: None,
            embedding_dims: None,
            extra,
        };
        let store = BaiduVectorStore::new(&config).unwrap();
        assert_eq!(store.database, "mydb");
        assert_eq!(store.account, "user1");
    }

    #[test]
    fn test_filter_to_baidu_eq() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::Eq,
            value: Value::String("rust".to_string()),
        };
        let result = filter_to_baidu(&filter).unwrap();
        assert_eq!(result, json!({"tag": {"$eq": "rust"}}));
    }

    #[test]
    fn test_filter_to_baidu_and() {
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
        let result = filter_to_baidu(&filter).unwrap();
        assert!(result.get("$and").is_some());
        assert_eq!(result["$and"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn test_filter_to_baidu_or() {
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
        let result = filter_to_baidu(&filter).unwrap();
        assert!(result.get("$or").is_some());
    }

    #[test]
    fn test_filter_to_baidu_not() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "active".to_string(),
            op: CompareOp::Eq,
            value: Value::Bool(true),
        }));
        let result = filter_to_baidu(&filter).unwrap();
        assert!(result.get("$not").is_some());
    }

    #[test]
    fn test_filter_to_baidu_in() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::In,
            value: Value::Array(vec![
                Value::String("rust".to_string()),
                Value::String("python".to_string()),
            ]),
        };
        let result = filter_to_baidu(&filter).unwrap();
        assert_eq!(
            result,
            json!({"tag": {"$in": ["rust", "python"]}})
        );
    }

    #[test]
    fn test_filter_to_baidu_contains_unsupported() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::Contains,
            value: Value::String("test".to_string()),
        };
        let result = filter_to_baidu(&filter);
        assert!(result.is_err());
    }

    #[tokio::test]
    #[ignore]
    async fn test_baidu_integration() {
        // Requires a real Baidu VectorDB instance
        let config = VectorStoreConfig {
            provider: "baidu".to_string(),
            collection_name: "test".to_string(),
            url: std::env::var("BAIDU_VDB_URL").ok(),
            api_key: std::env::var("BAIDU_VDB_API_KEY").ok(),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };

        let store = BaiduVectorStore::new(&config).unwrap();
        store.create_col("test_memorus", 384).await.unwrap();

        let vecs = vec![vec![0.1_f32; 384]];
        let payloads = vec![{
            let mut p = Payload::new();
            p.insert("content".to_string(), Value::String("test".to_string()));
            p
        }];
        let ids = store
            .insert("test_memorus", &vecs, &payloads)
            .await
            .unwrap();
        assert_eq!(ids.len(), 1);

        let results = store
            .search("test_memorus", &vec![0.1_f32; 384], 5, None)
            .await
            .unwrap();
        assert!(!results.is_empty());

        store.delete("test_memorus", &ids).await.unwrap();
        store.delete_col("test_memorus").await.unwrap();
    }
}
