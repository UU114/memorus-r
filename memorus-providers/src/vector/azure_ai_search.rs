//! Azure AI Search VectorStore implementation via REST API (2024-07-01).
//!
//! Requires a pre-created Azure AI Search index with a vector field (e.g. `contentVector`).
//! Authentication via `api-key` header.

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

const API_VERSION: &str = "2024-07-01";

/// Azure AI Search-backed VectorStore using REST API.
pub struct AzureAiSearchVectorStore {
    client: Client,
    base_url: String,
    api_key: String,
    /// Default index name
    default_index: String,
    /// Vector field name in the index schema (default: "contentVector")
    vector_field: String,
}

impl AzureAiSearchVectorStore {
    /// Create a new AzureAiSearchVectorStore.
    /// `config.url` is the Azure Search service URL (e.g. `https://xxxx.search.windows.net`).
    /// `config.api_key` is the admin API key.
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let base_url = config
            .url
            .clone()
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Azure AI Search requires 'url' (service URL)".to_string(),
            })?
            .trim_end_matches('/')
            .to_string();

        let api_key = config
            .api_key
            .clone()
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Azure AI Search requires 'api_key'".to_string(),
            })?;

        let default_index = config.collection_name.clone();

        let vector_field = config
            .extra
            .get("vector_field")
            .and_then(|v| v.as_str())
            .unwrap_or("contentVector")
            .to_string();

        let client = default_http_client()?;

        Ok(Self {
            client,
            base_url,
            api_key,
            default_index,
            vector_field,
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

    /// Build the docs endpoint URL for an index.
    fn docs_url(&self, index: &str, action: &str) -> String {
        format!(
            "{}/indexes/{}/docs/{}?api-version={}",
            self.base_url, index, action, API_VERSION
        )
    }

    /// Build an index-level URL.
    fn index_url(&self, index: &str) -> String {
        format!(
            "{}/indexes/{}?api-version={}",
            self.base_url, index, API_VERSION
        )
    }

    /// Add auth header.
    fn auth(
        &self,
        builder: reqwest::RequestBuilder,
    ) -> reqwest::RequestBuilder {
        builder.header("api-key", &self.api_key)
    }
}

/// Convert a FilterExpression to Azure AI Search OData filter string.
pub(crate) fn filter_to_odata(
    filter: &FilterExpression,
) -> Result<String> {
    use memorus_core::filter::{CompareOp, FilterExpression as FE};

    match filter {
        FE::And(exprs) => {
            let parts: Vec<String> = exprs
                .iter()
                .map(filter_to_odata)
                .collect::<Result<_>>()?;
            Ok(format!("({})", parts.join(" and ")))
        }
        FE::Or(exprs) => {
            let parts: Vec<String> = exprs
                .iter()
                .map(filter_to_odata)
                .collect::<Result<_>>()?;
            Ok(format!("({})", parts.join(" or ")))
        }
        FE::Not(expr) => {
            let inner = filter_to_odata(expr)?;
            Ok(format!("not ({inner})"))
        }
        FE::Comparison { field, op, value } => {
            let odata_field = field.replace('.', "/");
            let val_str = value_to_odata(value);
            match op {
                CompareOp::Eq => Ok(format!("{odata_field} eq {val_str}")),
                CompareOp::Ne => Ok(format!("{odata_field} ne {val_str}")),
                CompareOp::Gt => Ok(format!("{odata_field} gt {val_str}")),
                CompareOp::Gte => Ok(format!("{odata_field} ge {val_str}")),
                CompareOp::Lt => Ok(format!("{odata_field} lt {val_str}")),
                CompareOp::Lte => Ok(format!("{odata_field} le {val_str}")),
                CompareOp::In => {
                    if let Value::Array(arr) = value {
                        let items: Vec<String> = arr.iter().map(value_to_odata).collect();
                        Ok(format!(
                            "search.in({odata_field}, '{}', ',')",
                            items.join(",")
                        ))
                    } else {
                        Err(MemoryError::FilterError {
                            message: "OData 'in' operator requires array value".to_string(),
                        })
                    }
                }
                CompareOp::Nin => {
                    if let Value::Array(arr) = value {
                        let items: Vec<String> = arr.iter().map(value_to_odata).collect();
                        Ok(format!(
                            "not search.in({odata_field}, '{}', ',')",
                            items.join(",")
                        ))
                    } else {
                        Err(MemoryError::FilterError {
                            message: "OData 'nin' operator requires array value".to_string(),
                        })
                    }
                }
                CompareOp::Contains => {
                    Ok(format!("search.ismatch('{val_str}', '{odata_field}')"))
                }
                CompareOp::IContains => {
                    Ok(format!("search.ismatch('{val_str}', '{odata_field}')"))
                }
            }
        }
    }
}

/// Format a JSON value for OData filter expressions.
fn value_to_odata(value: &Value) -> String {
    match value {
        Value::String(s) => format!("'{s}'"),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        _ => value.to_string(),
    }
}

#[async_trait]
impl VectorStore for AzureAiSearchVectorStore {
    async fn create_col(&self, name: &str, _dimension: usize) -> Result<()> {
        // Azure AI Search indexes must be pre-created.
        // Verify the index exists.
        let index = self.index_name(name);
        let url = self.index_url(index);

        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Azure AI Search create_col check failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status().is_success() {
            debug!("Azure AI Search: index '{index}' exists");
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
        let url = self.docs_url(index, "index");

        let mut documents = Vec::with_capacity(vectors.len());
        let mut ids = Vec::with_capacity(vectors.len());

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();
            let embedding: Vec<f64> = vec.iter().map(|&x| x as f64).collect();

            let content = payload
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();

            let mut doc = json!({
                "@search.action": "upload",
                "id": id,
                "content": content,
                &self.vector_field: embedding,
                "metadata": serde_json::to_value(payload).unwrap_or(json!({})),
            });

            // Merge extra payload fields as top-level document fields
            if let Some(obj) = doc.as_object_mut() {
                for (k, v) in payload {
                    if k != "content" && k != "metadata" && k != "id"
                        && k != &self.vector_field
                    {
                        obj.insert(k.clone(), v.clone());
                    }
                }
            }

            ids.push(id);
            documents.push(doc);
        }

        let body = json!({ "value": documents });

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Azure AI Search insert failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!(
            "Azure AI Search: inserted {} documents into '{index}'",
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
        let url = self.docs_url(index, "search");

        let query_vector: Vec<f64> = query.iter().map(|&x| x as f64).collect();

        let mut body = json!({
            "vectorQueries": [{
                "kind": "vector",
                "vector": query_vector,
                "fields": &self.vector_field,
                "k": limit,
            }],
            "top": limit,
            "select": "id,content,metadata",
        });

        if let Some(filter) = filters {
            let odata_filter = filter_to_odata(filter)?;
            body["filter"] = Value::String(odata_filter);
        }

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Azure AI Search search failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Azure AI Search search response parse error: {e}"),
            source: Box::new(e),
        })?;

        let results = data["value"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .map(|item| {
                        let id = item["id"].as_str().unwrap_or_default().to_string();
                        let score = item["@search.score"].as_f64().unwrap_or(0.0);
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
        let index = self.index_name(col);
        let url = self.docs_url(index, "index");

        let documents: Vec<Value> = ids
            .iter()
            .map(|id| {
                json!({
                    "@search.action": "delete",
                    "id": id,
                })
            })
            .collect();

        let body = json!({ "value": documents });

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Azure AI Search delete failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!(
            "Azure AI Search: deleted {} documents from '{index}'",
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
        let index = self.index_name(col);
        let url = self.docs_url(index, "index");

        let mut doc = json!({
            "@search.action": "merge",
            "id": id,
        });

        if let Some(v) = vector {
            let embedding: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            doc[&self.vector_field] = json!(embedding);
        }
        if let Some(p) = payload {
            doc["metadata"] = serde_json::to_value(p)?;
            if let Some(content) = p.get("content").and_then(|v| v.as_str()) {
                doc["content"] = json!(content);
            }
        }

        let body = json!({ "value": [doc] });

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Azure AI Search update failed: {e}"),
                source: Box::new(e),
            })?;

        check_response(resp).await?;
        debug!("Azure AI Search: updated document '{id}' in '{index}'");
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let index = self.index_name(col);
        let url = format!(
            "{}/indexes/{}/docs/{}?api-version={}&$select=id,content,metadata,{}",
            self.base_url, index, id, API_VERSION, self.vector_field
        );

        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Azure AI Search get failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }

        let resp = check_response(resp).await?;
        let item: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Azure AI Search get response parse error: {e}"),
            source: Box::new(e),
        })?;

        let vector: Option<Vec<f32>> = item[&self.vector_field]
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
        let index = self.index_name(col);
        let url = self.docs_url(index, "search");

        let top = limit.unwrap_or(100);
        let mut body = json!({
            "search": "*",
            "top": top,
            "select": format!("id,content,metadata,{}", self.vector_field),
        });

        if let Some(filter) = filters {
            let odata_filter = filter_to_odata(filter)?;
            body["filter"] = Value::String(odata_filter);
        }

        let resp = self
            .auth(self.client.post(&url))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Azure AI Search list failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Azure AI Search list response parse error: {e}"),
            source: Box::new(e),
        })?;

        let records = data["value"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .map(|item| {
                        let id = item["id"].as_str().unwrap_or_default().to_string();
                        let vector: Option<Vec<f32>> = item[&self.vector_field]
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
        let url = format!(
            "{}/indexes?api-version={}&$select=name",
            self.base_url, API_VERSION
        );

        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Azure AI Search list_cols failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Azure AI Search list_cols parse error: {e}"),
            source: Box::new(e),
        })?;

        Ok(data["value"]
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
        let url = self.index_url(index);

        let resp = self
            .auth(self.client.delete(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Azure AI Search delete_col failed: {e}"),
                source: Box::new(e),
            })?;

        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            warn!("Azure AI Search: index '{index}' not found during delete");
            return Ok(());
        }

        check_response(resp).await?;
        debug!("Azure AI Search: deleted index '{index}'");
        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let index = self.index_name(name);
        let url = self.index_url(index);

        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Azure AI Search col_info failed: {e}"),
                source: Box::new(e),
            })?;

        let resp = check_response(resp).await?;
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Azure AI Search col_info parse error: {e}"),
            source: Box::new(e),
        })?;

        // Extract vector dimension from field definition
        let dimension = data["fields"]
            .as_array()
            .and_then(|fields| {
                fields.iter().find(|f| {
                    f["name"].as_str() == Some(&self.vector_field)
                })
            })
            .and_then(|f| f["dimensions"].as_u64())
            .unwrap_or(0) as usize;

        // Get document count from stats endpoint
        let stats_url = format!(
            "{}/indexes/{}/stats?api-version={}",
            self.base_url, index, API_VERSION
        );
        let stats_resp = self
            .auth(self.client.get(&stats_url))
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Azure AI Search stats failed: {e}"),
                source: Box::new(e),
            })?;

        let count = if stats_resp.status().is_success() {
            let stats: Value = stats_resp.json().await.unwrap_or(json!({}));
            stats["documentCount"].as_u64().unwrap_or(0)
        } else {
            0
        };

        Ok(CollectionInfo {
            name: index.to_string(),
            dimension,
            count,
        })
    }

    async fn reset(&self) -> Result<()> {
        // Delete all documents by listing indexes and deleting each
        let cols = self.list_cols().await?;
        for col in cols {
            self.delete_col(&col).await?;
        }
        debug!("Azure AI Search: reset complete");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_filter_to_odata_eq() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "metadata.tag".to_string(),
            op: CompareOp::Eq,
            value: Value::String("rust".to_string()),
        };
        let result = filter_to_odata(&filter).unwrap();
        assert_eq!(result, "metadata/tag eq 'rust'");
    }

    #[test]
    fn test_filter_to_odata_gt_numeric() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Gt,
            value: Value::Number(serde_json::Number::from_f64(0.5).unwrap()),
        };
        let result = filter_to_odata(&filter).unwrap();
        assert_eq!(result, "score gt 0.5");
    }

    #[test]
    fn test_filter_to_odata_and() {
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
        let result = filter_to_odata(&filter).unwrap();
        assert_eq!(result, "(a eq 1 and b gt 2)");
    }

    #[test]
    fn test_filter_to_odata_or() {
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
        let result = filter_to_odata(&filter).unwrap();
        assert_eq!(result, "(x eq 'a' or y eq 'b')");
    }

    #[test]
    fn test_filter_to_odata_not() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "active".to_string(),
            op: CompareOp::Eq,
            value: Value::Bool(true),
        }));
        let result = filter_to_odata(&filter).unwrap();
        assert_eq!(result, "not (active eq true)");
    }

    #[test]
    fn test_filter_to_odata_in() {
        use memorus_core::filter::{CompareOp, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "category".to_string(),
            op: CompareOp::In,
            value: Value::Array(vec![
                Value::String("a".to_string()),
                Value::String("b".to_string()),
            ]),
        };
        let result = filter_to_odata(&filter).unwrap();
        assert_eq!(result, "search.in(category, ''a','b'', ',')");
    }

    #[test]
    fn test_azure_new_missing_url() {
        let config = VectorStoreConfig {
            provider: "azure-ai-search".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: Some("key".to_string()),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let result = AzureAiSearchVectorStore::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_azure_new_missing_api_key() {
        let config = VectorStoreConfig {
            provider: "azure-ai-search".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://example.search.windows.net".to_string()),
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let result = AzureAiSearchVectorStore::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_azure_new_success() {
        let config = VectorStoreConfig {
            provider: "azure-ai-search".to_string(),
            collection_name: "memorus-index".to_string(),
            url: Some("https://example.search.windows.net".to_string()),
            api_key: Some("test-key".to_string()),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };
        let store = AzureAiSearchVectorStore::new(&config).unwrap();
        assert_eq!(store.base_url, "https://example.search.windows.net");
        assert_eq!(store.default_index, "memorus-index");
        assert_eq!(store.vector_field, "contentVector");
    }

    #[test]
    fn test_azure_custom_vector_field() {
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "vector_field".to_string(),
            Value::String("myVector".to_string()),
        );
        let config = VectorStoreConfig {
            provider: "azure-ai-search".to_string(),
            collection_name: "test".to_string(),
            url: Some("https://example.search.windows.net".to_string()),
            api_key: Some("key".to_string()),
            path: None,
            embedding_dims: None,
            extra,
        };
        let store = AzureAiSearchVectorStore::new(&config).unwrap();
        assert_eq!(store.vector_field, "myVector");
    }

    #[tokio::test]
    #[ignore]
    async fn test_azure_ai_search_integration() {
        // Requires a real Azure AI Search instance
        let config = VectorStoreConfig {
            provider: "azure-ai-search".to_string(),
            collection_name: "memorus-index".to_string(),
            url: std::env::var("AZURE_SEARCH_URL").ok(),
            api_key: std::env::var("AZURE_SEARCH_API_KEY").ok(),
            path: None,
            embedding_dims: None,
            extra: Default::default(),
        };

        let store = AzureAiSearchVectorStore::new(&config).unwrap();
        store.create_col("memorus-index", 384).await.unwrap();

        let vecs = vec![vec![0.1_f32; 384]];
        let payloads = vec![{
            let mut p = Payload::new();
            p.insert("content".to_string(), Value::String("test".to_string()));
            p
        }];
        let ids = store.insert("memorus-index", &vecs, &payloads).await.unwrap();
        assert_eq!(ids.len(), 1);

        let results = store
            .search("memorus-index", &vec![0.1_f32; 384], 5, None)
            .await
            .unwrap();
        assert!(!results.is_empty());

        store.delete("memorus-index", &ids).await.unwrap();
    }
}
