//! Milvus VectorStore implementation via REST API v2.
//!
//! Communicates with Milvus 2.x through its RESTful HTTP endpoints
//! (`/v2/vectordb/...`), avoiding the need for proto compilation.
//!
//! # Collection Schema
//!
//! Each collection is created with:
//! - `id` — VARCHAR(64) primary key
//! - `embedding` — FLOAT_VECTOR(dimension)
//! - `payload` — VARCHAR(65535) storing JSON-serialised metadata

use async_trait::async_trait;
use reqwest::Client;
use serde_json::{json, Value};
use tracing::{debug, warn};

use memorus_core::config::VectorStoreConfig;
use memorus_core::error::{MemoryError, Result};
use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::traits::vector_store::{
    CollectionInfo, Payload, VectorRecord, VectorSearchResult, VectorStore,
};

use super::rest_utils::default_http_client;

const DEFAULT_MILVUS_URL: &str = "http://localhost:19530";
const EMBEDDING_FIELD: &str = "embedding";
const PAYLOAD_FIELD: &str = "payload";
const ID_FIELD: &str = "id";
const MAX_VARCHAR_LEN: usize = 65535;
const MAX_ID_LEN: usize = 64;

/// Milvus-backed VectorStore communicating via REST API v2.
pub struct MilvusVectorStore {
    client: Client,
    base_url: String,
    /// Optional database name (Milvus default: "default")
    db_name: String,
}

impl MilvusVectorStore {
    /// Create a new MilvusVectorStore from the given config.
    ///
    /// - `config.url` — Milvus REST endpoint (default `http://localhost:19530`)
    /// - `config.extra["db_name"]` — database name (default `"default"`)
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let base_url = config
            .url
            .clone()
            .unwrap_or_else(|| DEFAULT_MILVUS_URL.to_string())
            .trim_end_matches('/')
            .to_string();

        let db_name = config
            .extra
            .get("db_name")
            .and_then(|v| v.as_str())
            .unwrap_or("default")
            .to_string();

        let client = default_http_client()?;

        Ok(Self {
            client,
            base_url,
            db_name,
        })
    }

    // ------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------

    /// POST a JSON body to a Milvus REST v2 endpoint and return the
    /// parsed response JSON.  Returns an error when the response
    /// `code != 0` (Milvus convention).
    async fn post(&self, path: &str, body: &Value) -> Result<Value> {
        let url = format!("{}{}", self.base_url, path);
        let resp = self
            .client
            .post(&url)
            .json(body)
            .send()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Milvus request to {path} failed: {e}"),
                source: Box::new(e),
            })?;

        let status = resp.status();
        let data: Value = resp.json().await.map_err(|e| MemoryError::StorageError {
            message: format!("Milvus response parse error from {path}: {e}"),
            source: Box::new(e),
        })?;

        // Milvus REST v2 returns { code: 0, data: ... } on success
        let code = data.get("code").and_then(|v| v.as_i64()).unwrap_or(-1);
        if code != 0 || !status.is_success() {
            let msg = data
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown error");
            return Err(MemoryError::StorageError {
                message: format!("Milvus {path}: code={code}, message={msg}"),
                source: Box::new(std::io::Error::other(msg.to_string())),
            });
        }

        Ok(data)
    }

    /// Load a collection into memory so it becomes searchable.
    async fn load_collection(&self, name: &str) -> Result<()> {
        let body = json!({
            "dbName": self.db_name,
            "collectionName": name
        });
        // Loading is idempotent; ignore "already loaded" errors.
        let _ = self.post("/v2/vectordb/collections/load", &body).await;
        Ok(())
    }

    /// Encode a payload HashMap as a JSON string for storage in the
    /// VARCHAR `payload` column.
    fn encode_payload(payload: &Payload) -> String {
        serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string())
    }

    /// Decode a JSON string back into a Payload HashMap.
    fn decode_payload(raw: &str) -> Payload {
        serde_json::from_str(raw).unwrap_or_default()
    }
}

// ======================================================================
// FilterExpression -> Milvus boolean expression translation
// ======================================================================

/// Translate a `FilterExpression` tree into a Milvus boolean expression
/// string that can be passed as a `filter` parameter in REST requests.
///
/// The expression operates on the JSON-decoded `payload` field.  Since
/// Milvus stores the payload as a VARCHAR, callers that need rich
/// filtering should store filterable fields as dedicated Milvus scalar
/// columns.  For the generic VectorStore trait, we translate against
/// dynamic-field names which Milvus 2.4+ supports via JSON fields.
/// When dynamic fields are not available the filter is applied against
/// standard field names, expecting callers to have the matching schema.
pub fn filter_to_milvus(filter: &FilterExpression) -> Result<String> {
    match filter {
        FilterExpression::And(exprs) => {
            if exprs.is_empty() {
                return Ok(String::new());
            }
            let parts: Vec<String> = exprs
                .iter()
                .map(filter_to_milvus)
                .collect::<Result<_>>()?;
            Ok(format!("({})", parts.join(" and ")))
        }
        FilterExpression::Or(exprs) => {
            if exprs.is_empty() {
                return Ok(String::new());
            }
            let parts: Vec<String> = exprs
                .iter()
                .map(filter_to_milvus)
                .collect::<Result<_>>()?;
            Ok(format!("({})", parts.join(" or ")))
        }
        FilterExpression::Not(expr) => {
            let inner = filter_to_milvus(expr)?;
            Ok(format!("not ({inner})"))
        }
        FilterExpression::Comparison { field, op, value } => {
            comparison_to_milvus(field, op, value)
        }
    }
}

/// Translate a single comparison to a Milvus boolean expression fragment.
fn comparison_to_milvus(field: &str, op: &CompareOp, value: &Value) -> Result<String> {
    let rhs = value_to_milvus_literal(value)?;
    match op {
        CompareOp::Eq => Ok(format!("{field} == {rhs}")),
        CompareOp::Ne => Ok(format!("{field} != {rhs}")),
        CompareOp::Gt => Ok(format!("{field} > {rhs}")),
        CompareOp::Gte => Ok(format!("{field} >= {rhs}")),
        CompareOp::Lt => Ok(format!("{field} < {rhs}")),
        CompareOp::Lte => Ok(format!("{field} <= {rhs}")),
        CompareOp::In => {
            let arr = value_to_milvus_array(value)?;
            Ok(format!("{field} in {arr}"))
        }
        CompareOp::Nin => {
            let arr = value_to_milvus_array(value)?;
            Ok(format!("{field} not in {arr}"))
        }
        CompareOp::Contains | CompareOp::IContains => {
            // Milvus LIKE is case-sensitive; IContains is best-effort
            let s = match value {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            Ok(format!("{field} like \"%{s}%\""))
        }
    }
}

/// Convert a `serde_json::Value` to a Milvus literal string.
fn value_to_milvus_literal(value: &Value) -> Result<String> {
    match value {
        Value::String(s) => Ok(format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))),
        Value::Number(n) => Ok(n.to_string()),
        Value::Bool(b) => Ok(if *b { "true".to_string() } else { "false".to_string() }),
        Value::Null => Ok("\"\"".to_string()),
        Value::Array(_) => {
            // Arrays used as literal values: serialise to JSON string
            value_to_milvus_array(value)
        }
        Value::Object(_) => Err(MemoryError::FilterError {
            message: "Milvus filter does not support object literals".to_string(),
        }),
    }
}

/// Convert a JSON array value to a Milvus array literal: `[1, 2, 3]`
fn value_to_milvus_array(value: &Value) -> Result<String> {
    match value {
        Value::Array(arr) => {
            let items: Vec<String> = arr
                .iter()
                .map(value_to_milvus_literal)
                .collect::<Result<_>>()?;
            Ok(format!("[{}]", items.join(", ")))
        }
        _ => Err(MemoryError::FilterError {
            message: format!(
                "Expected array for in/not-in operator, got: {}",
                value
            ),
        }),
    }
}

// ======================================================================
// VectorStore trait implementation
// ======================================================================

#[async_trait]
impl VectorStore for MilvusVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        let body = json!({
            "dbName": self.db_name,
            "collectionName": name,
            "schema": {
                "autoId": false,
                "enableDynamicField": true,
                "fields": [
                    {
                        "fieldName": ID_FIELD,
                        "dataType": "VarChar",
                        "isPrimary": true,
                        "elementTypeParams": {
                            "max_length": MAX_ID_LEN.to_string()
                        }
                    },
                    {
                        "fieldName": EMBEDDING_FIELD,
                        "dataType": "FloatVector",
                        "elementTypeParams": {
                            "dim": dimension.to_string()
                        }
                    },
                    {
                        "fieldName": PAYLOAD_FIELD,
                        "dataType": "VarChar",
                        "elementTypeParams": {
                            "max_length": MAX_VARCHAR_LEN.to_string()
                        }
                    }
                ]
            },
            "indexParams": [
                {
                    "metricType": "COSINE",
                    "fieldName": EMBEDDING_FIELD,
                    "indexName": format!("idx_{name}_embedding"),
                    "indexConfig": {
                        "index_type": "AUTOINDEX"
                    }
                }
            ]
        });

        self.post("/v2/vectordb/collections/create", &body).await?;

        // Load collection into memory so it is immediately searchable
        self.load_collection(name).await?;

        debug!("Milvus: created collection '{name}' with dimension {dimension}");
        Ok(())
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let mut data_rows: Vec<Value> = Vec::with_capacity(vectors.len());
        let mut ids: Vec<String> = Vec::with_capacity(vectors.len());

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();
            // Truncate UUID to fit MAX_ID_LEN (36 chars fits in 64)
            data_rows.push(json!({
                ID_FIELD: id,
                EMBEDDING_FIELD: vec,
                PAYLOAD_FIELD: Self::encode_payload(payload)
            }));
            ids.push(id);
        }

        let body = json!({
            "dbName": self.db_name,
            "collectionName": col,
            "data": data_rows
        });

        self.post("/v2/vectordb/entities/insert", &body).await?;
        debug!("Milvus: inserted {} vectors into '{col}'", ids.len());
        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let mut body = json!({
            "dbName": self.db_name,
            "collectionName": col,
            "data": [query],
            "limit": limit,
            "outputFields": [ID_FIELD, PAYLOAD_FIELD],
            "annsField": EMBEDDING_FIELD
        });

        if let Some(filter) = filters {
            let expr = filter_to_milvus(filter)?;
            if !expr.is_empty() {
                body["filter"] = Value::String(expr);
            }
        }

        let resp = self
            .post("/v2/vectordb/entities/search", &body)
            .await?;

        let data = resp.get("data").and_then(|v| v.as_array());
        let mut results = Vec::new();

        if let Some(hits) = data {
            for hit in hits {
                let id = hit
                    .get(ID_FIELD)
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
                let score = hit
                    .get("distance")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let payload_str = hit
                    .get(PAYLOAD_FIELD)
                    .and_then(|v| v.as_str())
                    .unwrap_or("{}");
                let payload = Self::decode_payload(payload_str);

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

        let id_list: Vec<Value> = ids.iter().map(|id| Value::String(id.clone())).collect();
        let filter = format!(
            "{ID_FIELD} in [{}]",
            ids.iter()
                .map(|id| format!("\"{id}\""))
                .collect::<Vec<_>>()
                .join(", ")
        );

        let body = json!({
            "dbName": self.db_name,
            "collectionName": col,
            "filter": filter
        });

        // Milvus v2 delete supports both `ids` and `filter` forms.
        // Try the filter form which is more universally supported.
        let _ = id_list; // consumed into filter string above
        self.post("/v2/vectordb/entities/delete", &body).await?;
        debug!("Milvus: deleted {} vectors from '{col}'", ids.len());
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        // Milvus v2 REST API supports upsert. We first get the existing
        // record to merge, then upsert.
        let existing = self.get(col, id).await?;

        let merged_vector: Vec<f32> = match vector {
            Some(v) => v.to_vec(),
            None => existing
                .as_ref()
                .and_then(|r| r.vector.clone())
                .unwrap_or_default(),
        };

        let merged_payload = match payload {
            Some(p) => p.clone(),
            None => existing
                .as_ref()
                .map(|r| r.payload.clone())
                .unwrap_or_default(),
        };

        if merged_vector.is_empty() {
            return Err(MemoryError::StorageError {
                message: format!("Cannot update '{id}': no existing vector and no new vector provided"),
                source: Box::new(std::io::Error::other("missing vector")),
            });
        }

        let row = json!({
            ID_FIELD: id,
            EMBEDDING_FIELD: merged_vector,
            PAYLOAD_FIELD: Self::encode_payload(&merged_payload)
        });

        let body = json!({
            "dbName": self.db_name,
            "collectionName": col,
            "data": [row]
        });

        self.post("/v2/vectordb/entities/upsert", &body).await?;
        debug!("Milvus: updated vector '{id}' in '{col}'");
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let filter = format!("{ID_FIELD} == \"{id}\"");
        let body = json!({
            "dbName": self.db_name,
            "collectionName": col,
            "filter": filter,
            "outputFields": [ID_FIELD, EMBEDDING_FIELD, PAYLOAD_FIELD],
            "limit": 1
        });

        let resp = self.post("/v2/vectordb/entities/query", &body).await?;
        let data = resp.get("data").and_then(|v| v.as_array());

        match data {
            Some(rows) if !rows.is_empty() => {
                let row = &rows[0];
                let record_id = row
                    .get(ID_FIELD)
                    .and_then(|v| v.as_str())
                    .unwrap_or(id)
                    .to_string();
                let vector: Option<Vec<f32>> = row.get(EMBEDDING_FIELD).and_then(|v| {
                    v.as_array().map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_f64().map(|f| f as f32))
                            .collect()
                    })
                });
                let payload_str = row
                    .get(PAYLOAD_FIELD)
                    .and_then(|v| v.as_str())
                    .unwrap_or("{}");
                let payload = Self::decode_payload(payload_str);

                Ok(Some(VectorRecord {
                    id: record_id,
                    vector,
                    payload,
                }))
            }
            _ => Ok(None),
        }
    }

    async fn list(
        &self,
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        let effective_limit = limit.unwrap_or(1000);

        let filter_expr = match filters {
            Some(f) => filter_to_milvus(f)?,
            None => String::new(),
        };

        // Milvus query requires a non-empty filter; use a tautology when
        // no user filter is given.
        let query_filter = if filter_expr.is_empty() {
            format!("{ID_FIELD} != \"\"")
        } else {
            filter_expr
        };

        let body = json!({
            "dbName": self.db_name,
            "collectionName": col,
            "filter": query_filter,
            "outputFields": [ID_FIELD, EMBEDDING_FIELD, PAYLOAD_FIELD],
            "limit": effective_limit
        });

        let resp = self.post("/v2/vectordb/entities/query", &body).await?;
        let data = resp.get("data").and_then(|v| v.as_array());

        let mut records = Vec::new();
        if let Some(rows) = data {
            for row in rows {
                let id = row
                    .get(ID_FIELD)
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
                let vector: Option<Vec<f32>> = row.get(EMBEDDING_FIELD).and_then(|v| {
                    v.as_array().map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_f64().map(|f| f as f32))
                            .collect()
                    })
                });
                let payload_str = row
                    .get(PAYLOAD_FIELD)
                    .and_then(|v| v.as_str())
                    .unwrap_or("{}");
                let payload = Self::decode_payload(payload_str);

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
        let body = json!({
            "dbName": self.db_name
        });

        let resp = self
            .post("/v2/vectordb/collections/list", &body)
            .await?;

        let names = resp
            .get("data")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();

        Ok(names)
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let body = json!({
            "dbName": self.db_name,
            "collectionName": name
        });

        // Milvus returns an error for non-existent collections; treat as
        // success for idempotent delete semantics.
        if let Err(e) = self.post("/v2/vectordb/collections/drop", &body).await {
            warn!("Milvus: drop collection '{name}' returned error (may not exist): {e}");
        } else {
            debug!("Milvus: dropped collection '{name}'");
        }
        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let body = json!({
            "dbName": self.db_name,
            "collectionName": name
        });

        let resp = self
            .post("/v2/vectordb/collections/describe", &body)
            .await?;

        let data = resp.get("data").unwrap_or(&Value::Null);

        // Extract dimension from the schema fields
        let dimension = data
            .get("fields")
            .and_then(|v| v.as_array())
            .and_then(|fields| {
                fields.iter().find(|f| {
                    f.get("name").and_then(|n| n.as_str()) == Some(EMBEDDING_FIELD)
                        || f.get("fieldName").and_then(|n| n.as_str()) == Some(EMBEDDING_FIELD)
                })
            })
            .and_then(|field| {
                // Try elementTypeParams.dim first, then params.dim
                field
                    .get("elementTypeParams")
                    .and_then(|p| p.get("dim"))
                    .or_else(|| field.get("params").and_then(|p| p.get("dim")))
                    .and_then(|d| d.as_str().and_then(|s| s.parse::<usize>().ok()).or_else(|| d.as_u64().map(|n| n as usize)))
            })
            .unwrap_or(0);

        // Milvus describe may include row_count or numRows
        let count = data
            .get("rowCount")
            .or_else(|| data.get("row_count"))
            .or_else(|| data.get("numRows"))
            .and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
            })
            .unwrap_or(0);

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
        debug!("Milvus: reset — dropped {} collections", cols.len());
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
    fn test_eq_string() {
        let f = FilterExpression::Comparison {
            field: "user_id".to_string(),
            op: CompareOp::Eq,
            value: Value::String("u1".to_string()),
        };
        let expr = filter_to_milvus(&f).unwrap();
        assert_eq!(expr, r#"user_id == "u1""#);
    }

    #[test]
    fn test_eq_number() {
        let f = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Eq,
            value: json!(42),
        };
        let expr = filter_to_milvus(&f).unwrap();
        assert_eq!(expr, "score == 42");
    }

    #[test]
    fn test_ne() {
        let f = FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::Ne,
            value: Value::String("deleted".to_string()),
        };
        let expr = filter_to_milvus(&f).unwrap();
        assert_eq!(expr, r#"status != "deleted""#);
    }

    #[test]
    fn test_gt_gte_lt_lte() {
        let cases = [
            (CompareOp::Gt, "age > 18"),
            (CompareOp::Gte, "age >= 18"),
            (CompareOp::Lt, "age < 18"),
            (CompareOp::Lte, "age <= 18"),
        ];
        for (op, expected) in &cases {
            let f = FilterExpression::Comparison {
                field: "age".to_string(),
                op: op.clone(),
                value: json!(18),
            };
            let expr = filter_to_milvus(&f).unwrap();
            assert_eq!(expr, *expected, "failed for op {op:?}");
        }
    }

    #[test]
    fn test_in() {
        let f = FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::In,
            value: json!(["active", "pending"]),
        };
        let expr = filter_to_milvus(&f).unwrap();
        assert_eq!(expr, r#"status in ["active", "pending"]"#);
    }

    #[test]
    fn test_nin() {
        let f = FilterExpression::Comparison {
            field: "id".to_string(),
            op: CompareOp::Nin,
            value: json!([1, 2, 3]),
        };
        let expr = filter_to_milvus(&f).unwrap();
        assert_eq!(expr, "id not in [1, 2, 3]");
    }

    #[test]
    fn test_contains_like() {
        let f = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::Contains,
            value: Value::String("test".to_string()),
        };
        let expr = filter_to_milvus(&f).unwrap();
        assert_eq!(expr, r#"name like "%test%""#);
    }

    #[test]
    fn test_and() {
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
        let expr = filter_to_milvus(&f).unwrap();
        assert_eq!(expr, "(a == 1 and b > 2)");
    }

    #[test]
    fn test_or() {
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
        let expr = filter_to_milvus(&f).unwrap();
        assert_eq!(expr, "(x == 1 or y == 2)");
    }

    #[test]
    fn test_not() {
        let f = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "active".to_string(),
            op: CompareOp::Eq,
            value: json!(true),
        }));
        let expr = filter_to_milvus(&f).unwrap();
        assert_eq!(expr, "not (active == true)");
    }

    #[test]
    fn test_nested_and_or_not() {
        let f = FilterExpression::And(vec![
            FilterExpression::Or(vec![
                FilterExpression::Comparison {
                    field: "score".to_string(),
                    op: CompareOp::Gte,
                    value: json!(80),
                },
                FilterExpression::Comparison {
                    field: "vip".to_string(),
                    op: CompareOp::Eq,
                    value: json!(true),
                },
            ]),
            FilterExpression::Not(Box::new(FilterExpression::Comparison {
                field: "banned".to_string(),
                op: CompareOp::Eq,
                value: json!(true),
            })),
        ]);
        let expr = filter_to_milvus(&f).unwrap();
        assert_eq!(
            expr,
            "((score >= 80 or vip == true) and not (banned == true))"
        );
    }

    #[test]
    fn test_empty_and() {
        let f = FilterExpression::And(vec![]);
        let expr = filter_to_milvus(&f).unwrap();
        assert!(expr.is_empty());
    }

    #[test]
    fn test_empty_or() {
        let f = FilterExpression::Or(vec![]);
        let expr = filter_to_milvus(&f).unwrap();
        assert!(expr.is_empty());
    }

    #[test]
    fn test_string_with_special_chars() {
        let f = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::Eq,
            value: Value::String(r#"hello "world""#.to_string()),
        };
        let expr = filter_to_milvus(&f).unwrap();
        assert_eq!(expr, r#"name == "hello \"world\"""#);
    }

    #[test]
    fn test_bool_literal() {
        let f = FilterExpression::Comparison {
            field: "active".to_string(),
            op: CompareOp::Eq,
            value: json!(false),
        };
        let expr = filter_to_milvus(&f).unwrap();
        assert_eq!(expr, "active == false");
    }

    #[test]
    fn test_object_literal_error() {
        let f = FilterExpression::Comparison {
            field: "meta".to_string(),
            op: CompareOp::Eq,
            value: json!({"key": "value"}),
        };
        let result = filter_to_milvus(&f);
        assert!(result.is_err());
    }

    #[test]
    fn test_in_with_non_array_error() {
        let f = FilterExpression::Comparison {
            field: "x".to_string(),
            op: CompareOp::In,
            value: json!(42),
        };
        let result = filter_to_milvus(&f);
        assert!(result.is_err());
    }
}
