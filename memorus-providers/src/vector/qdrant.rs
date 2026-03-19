//! Qdrant-based VectorStore implementation.
//!
//! Uses `qdrant-client` crate to connect to a Qdrant instance via gRPC.
//! Supports full CRUD, vector search with FilterExpression translation,
//! and automatic retry with exponential backoff.

use async_trait::async_trait;
use qdrant_client::qdrant::{
    point_id::PointIdOptions, points_selector::PointsSelectorOneOf,
    vectors_output::VectorsOptions, Condition, CreateCollectionBuilder,
    DeleteCollectionBuilder, DeletePointsBuilder, Distance, Filter, GetPointsBuilder, PointId,
    PointStruct, PointVectors, PointsIdsList, Range, ScrollPointsBuilder,
    SearchPointsBuilder, SetPayloadPointsBuilder, UpdatePointVectorsBuilder,
    UpsertPointsBuilder, VectorParamsBuilder,
};
use qdrant_client::Qdrant;
use serde_json::Value;
use std::collections::HashMap;
use std::time::Duration;

use memorus_core::config::VectorStoreConfig;
use memorus_core::error::{MemoryError, Result};
use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::traits::vector_store::{
    CollectionInfo, Payload, VectorRecord, VectorSearchResult, VectorStore,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const DEFAULT_URL: &str = "http://localhost:6334";
const MAX_RETRIES: u32 = 3;
const INITIAL_BACKOFF_MS: u64 = 200;

// ---------------------------------------------------------------------------
// QdrantVectorStore
// ---------------------------------------------------------------------------

/// Qdrant-backed VectorStore using gRPC transport.
pub struct QdrantVectorStore {
    client: Qdrant,
}

impl QdrantVectorStore {
    /// Create a new QdrantVectorStore from the given config.
    ///
    /// Config fields used:
    /// - `url`: Qdrant gRPC endpoint (default `http://localhost:6334`)
    /// - `api_key`: optional API key for authentication
    /// - `extra["timeout_secs"]`: request timeout in seconds (default 30)
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let url = config.url.as_deref().unwrap_or(DEFAULT_URL);
        let timeout_secs = config
            .extra
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .unwrap_or(30);

        let mut builder = Qdrant::from_url(url).timeout(Duration::from_secs(timeout_secs));
        if let Some(ref key) = config.api_key {
            builder = builder.api_key(key.as_str());
        }
        let client = builder.build().map_err(|e| MemoryError::ConfigError {
            message: format!("Failed to build Qdrant client: {e}"),
        })?;

        Ok(Self { client })
    }
}

// ---------------------------------------------------------------------------
// Retry helper
// ---------------------------------------------------------------------------

/// Execute an async operation with exponential backoff retry.
async fn with_retry<F, Fut, T>(op_name: &str, f: F) -> Result<T>
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = Result<T>>,
{
    let mut last_err = None;
    for attempt in 0..MAX_RETRIES {
        match f().await {
            Ok(val) => return Ok(val),
            Err(e) => {
                tracing::warn!(
                    op = op_name,
                    attempt = attempt + 1,
                    error = %e,
                    "Qdrant operation failed, retrying..."
                );
                last_err = Some(e);
                if attempt + 1 < MAX_RETRIES {
                    let backoff = INITIAL_BACKOFF_MS * 2u64.pow(attempt);
                    tokio::time::sleep(Duration::from_millis(backoff)).await;
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| MemoryError::StorageError {
        message: format!("Qdrant {op_name}: all {MAX_RETRIES} retries exhausted"),
        source: Box::new(std::io::Error::other("retries exhausted")),
    }))
}

// ---------------------------------------------------------------------------
// Qdrant error mapping
// ---------------------------------------------------------------------------

fn map_qdrant_err(e: qdrant_client::QdrantError, ctx: &str) -> MemoryError {
    MemoryError::StorageError {
        message: format!("Qdrant {ctx}: {e}"),
        source: Box::new(e),
    }
}

// ---------------------------------------------------------------------------
// ID helpers
// ---------------------------------------------------------------------------

/// Parse a memorus string ID into a Qdrant PointId.
fn str_to_point_id(id: &str) -> PointId {
    PointId {
        point_id_options: Some(PointIdOptions::Uuid(id.to_string())),
    }
}

/// Extract string ID from a Qdrant PointId.
fn point_id_to_str(pid: &PointId) -> String {
    match &pid.point_id_options {
        Some(PointIdOptions::Uuid(s)) => s.clone(),
        Some(PointIdOptions::Num(n)) => n.to_string(),
        None => String::new(),
    }
}

// ---------------------------------------------------------------------------
// Payload conversion: serde_json::Value <-> qdrant_client Payload
// ---------------------------------------------------------------------------

/// Convert a memorus Payload (HashMap<String, serde_json::Value>) to a Qdrant Payload.
fn payload_to_qdrant(payload: &Payload) -> qdrant_client::Payload {
    let json_obj = Value::Object(payload.iter().map(|(k, v)| (k.clone(), v.clone())).collect());
    qdrant_client::Payload::try_from(json_obj).unwrap_or_default()
}

/// Convert a Qdrant Payload back to a memorus Payload (HashMap<String, serde_json::Value>).
fn qdrant_to_payload(payload: qdrant_client::Payload) -> Payload {
    let json_val = Value::from(payload);
    match json_val {
        Value::Object(map) => map.into_iter().collect(),
        _ => HashMap::new(),
    }
}

/// Convert a raw HashMap<String, qdrant::Value> (from ScoredPoint/RetrievedPoint) to Payload.
fn qdrant_map_to_payload(map: HashMap<String, qdrant_client::qdrant::Value>) -> Payload {
    let qdrant_payload: qdrant_client::Payload = map.into();
    qdrant_to_payload(qdrant_payload)
}

// ---------------------------------------------------------------------------
// Vector extraction helper
// ---------------------------------------------------------------------------

/// Extract f32 vector from Qdrant VectorsOutput.
fn extract_vector(vectors_output: qdrant_client::qdrant::VectorsOutput) -> Option<Vec<f32>> {
    match vectors_output.vectors_options {
        Some(VectorsOptions::Vector(vector_output)) => {
            use qdrant_client::qdrant::vector_output::Vector;
            match vector_output.into_vector() {
                Vector::Dense(dense) => Some(dense.data),
                _ => None,
            }
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// FilterExpression -> Qdrant Filter translation
// ---------------------------------------------------------------------------

/// Translate a memorus FilterExpression to a Qdrant Filter.
pub fn filter_to_qdrant(expr: &FilterExpression) -> Filter {
    match expr {
        FilterExpression::And(conditions) => {
            let must: Vec<Condition> = conditions
                .iter()
                .map(filter_to_condition)
                .collect();
            Filter::must(must)
        }
        FilterExpression::Or(conditions) => {
            let should: Vec<Condition> = conditions
                .iter()
                .map(filter_to_condition)
                .collect();
            Filter::should(should)
        }
        FilterExpression::Not(inner) => {
            Filter::must_not([filter_to_condition(inner)])
        }
        FilterExpression::Comparison { field, op, value } => {
            comparison_to_filter(field, op, value)
        }
    }
}

/// Convert a single FilterExpression node to a Qdrant Condition.
fn filter_to_condition(expr: &FilterExpression) -> Condition {
    match expr {
        FilterExpression::And(_) | FilterExpression::Or(_) | FilterExpression::Not(_) => {
            // Nested logical operators: convert to Filter, then into Condition
            Condition::from(filter_to_qdrant(expr))
        }
        FilterExpression::Comparison { field, op, value } => {
            comparison_to_condition(field, op, value)
        }
    }
}

/// Translate a Comparison to a Qdrant Filter (used at top level).
fn comparison_to_filter(field: &str, op: &CompareOp, value: &Value) -> Filter {
    match op {
        CompareOp::Ne => {
            // Ne = must_not(Eq)
            Filter::must_not([comparison_to_condition(field, &CompareOp::Eq, value)])
        }
        CompareOp::Nin => {
            // Nin = must_not(In)
            Filter::must_not([comparison_to_condition(field, &CompareOp::In, value)])
        }
        _ => {
            Filter::must([comparison_to_condition(field, op, value)])
        }
    }
}

/// Translate a single comparison to a Qdrant Condition.
fn comparison_to_condition(field: &str, op: &CompareOp, value: &Value) -> Condition {
    match op {
        CompareOp::Eq => match value {
            Value::String(s) => Condition::matches(field, s.clone()),
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Condition::matches(field, i)
                } else if let Some(f) = n.as_f64() {
                    // For float equality, use a tight range
                    Condition::range(
                        field,
                        Range {
                            gte: Some(f),
                            lte: Some(f),
                            ..Default::default()
                        },
                    )
                } else {
                    Condition::matches(field, n.to_string())
                }
            }
            Value::Bool(b) => Condition::matches(field, *b),
            _ => Condition::matches(field, value.to_string()),
        },
        CompareOp::Ne => {
            // Ne at condition level: wrap in a filter must_not, then into Condition
            Condition::from(Filter::must_not([
                comparison_to_condition(field, &CompareOp::Eq, value),
            ]))
        }
        CompareOp::Gt => Condition::range(
            field,
            Range {
                gt: Some(value_to_f64(value)),
                ..Default::default()
            },
        ),
        CompareOp::Gte => Condition::range(
            field,
            Range {
                gte: Some(value_to_f64(value)),
                ..Default::default()
            },
        ),
        CompareOp::Lt => Condition::range(
            field,
            Range {
                lt: Some(value_to_f64(value)),
                ..Default::default()
            },
        ),
        CompareOp::Lte => Condition::range(
            field,
            Range {
                lte: Some(value_to_f64(value)),
                ..Default::default()
            },
        ),
        CompareOp::In => {
            // value must be an array
            match value {
                Value::Array(arr) => {
                    let strings: Vec<String> = arr
                        .iter()
                        .map(|v| match v {
                            Value::String(s) => s.clone(),
                            _ => v.to_string(),
                        })
                        .collect();
                    Condition::matches(field, strings)
                }
                _ => Condition::matches(field, value.to_string()),
            }
        }
        CompareOp::Nin => {
            // Nin at condition level: must_not(In)
            Condition::from(Filter::must_not([
                comparison_to_condition(field, &CompareOp::In, value),
            ]))
        }
        CompareOp::Contains | CompareOp::IContains => {
            // Qdrant full-text match is case-insensitive by default
            match value {
                Value::String(s) => Condition::matches_text(field, s),
                _ => Condition::matches_text(field, value.to_string()),
            }
        }
    }
}

/// Extract f64 from a JSON Value for range comparisons.
fn value_to_f64(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap_or(0.0),
        Value::String(s) => s.parse::<f64>().unwrap_or(0.0),
        _ => 0.0,
    }
}

// ---------------------------------------------------------------------------
// VectorStore trait implementation
// ---------------------------------------------------------------------------

#[async_trait]
impl VectorStore for QdrantVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        let name = name.to_string();
        let client = &self.client;
        with_retry("create_col", || {
            let name = name.clone();
            async move {
                client
                    .create_collection(
                        CreateCollectionBuilder::new(&name)
                            .vectors_config(VectorParamsBuilder::new(
                                dimension as u64,
                                Distance::Cosine,
                            )),
                    )
                    .await
                    .map_err(|e| map_qdrant_err(e, "create_col"))?;
                Ok(())
            }
        })
        .await
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        if vectors.is_empty() {
            return Ok(vec![]);
        }

        let mut ids = Vec::with_capacity(vectors.len());
        let mut points = Vec::with_capacity(vectors.len());

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();
            let point = PointStruct::new(
                str_to_point_id(&id),
                vec.clone(),
                payload_to_qdrant(payload),
            );
            ids.push(id);
            points.push(point);
        }

        let col = col.to_string();
        let client = &self.client;
        with_retry("insert", || {
            let col = col.clone();
            let points = points.clone();
            async move {
                client
                    .upsert_points(UpsertPointsBuilder::new(&col, points).wait(true))
                    .await
                    .map_err(|e| map_qdrant_err(e, "insert"))?;
                Ok(())
            }
        })
        .await?;

        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let col = col.to_string();
        let query = query.to_vec();
        let filter = filters.map(filter_to_qdrant);
        let client = &self.client;

        with_retry("search", || {
            let col = col.clone();
            let query = query.clone();
            let filter = filter.clone();
            async move {
                let mut builder =
                    SearchPointsBuilder::new(&col, query, limit as u64).with_payload(true);
                if let Some(f) = filter {
                    builder = builder.filter(f);
                }
                let response = client
                    .search_points(builder)
                    .await
                    .map_err(|e| map_qdrant_err(e, "search"))?;

                let results = response
                    .result
                    .into_iter()
                    .map(|sp| VectorSearchResult {
                        id: sp
                            .id
                            .as_ref()
                            .map(point_id_to_str)
                            .unwrap_or_default(),
                        score: sp.score as f64,
                        payload: qdrant_map_to_payload(sp.payload),
                    })
                    .collect();
                Ok(results)
            }
        })
        .await
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let col = col.to_string();
        let point_ids: Vec<PointId> = ids.iter().map(|id| str_to_point_id(id)).collect();
        let client = &self.client;

        with_retry("delete", || {
            let col = col.clone();
            let point_ids = point_ids.clone();
            async move {
                client
                    .delete_points(
                        DeletePointsBuilder::new(&col)
                            .points(PointsIdsList { ids: point_ids })
                            .wait(true),
                    )
                    .await
                    .map_err(|e| map_qdrant_err(e, "delete"))?;
                Ok(())
            }
        })
        .await
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        let col = col.to_string();
        let pid = str_to_point_id(id);
        let client = &self.client;

        // Update vector if provided
        if let Some(vec) = vector {
            let vec = vec.to_vec();
            let col2 = col.clone();
            let pid2 = pid.clone();
            with_retry("update_vector", || {
                let col2 = col2.clone();
                let pid2 = pid2.clone();
                let vec = vec.clone();
                async move {
                    client
                        .update_vectors(
                            UpdatePointVectorsBuilder::new(
                                &col2,
                                vec![PointVectors {
                                    id: Some(pid2),
                                    vectors: Some(vec.into()),
                                }],
                            )
                            .wait(true),
                        )
                        .await
                        .map_err(|e| map_qdrant_err(e, "update_vector"))?;
                    Ok(())
                }
            })
            .await?;
        }

        // Update payload if provided
        if let Some(p) = payload {
            let qdrant_payload = payload_to_qdrant(p);
            let col3 = col.clone();
            let pid3 = pid.clone();
            with_retry("update_payload", || {
                let col3 = col3.clone();
                let pid3 = pid3.clone();
                let qdrant_payload = qdrant_payload.clone();
                async move {
                    client
                        .set_payload(
                            SetPayloadPointsBuilder::new(&col3, qdrant_payload)
                                .points_selector(PointsSelectorOneOf::Points(
                                    PointsIdsList {
                                        ids: vec![pid3],
                                    },
                                ))
                                .wait(true),
                        )
                        .await
                        .map_err(|e| map_qdrant_err(e, "update_payload"))?;
                    Ok(())
                }
            })
            .await?;
        }

        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let col = col.to_string();
        let pid = str_to_point_id(id);
        let client = &self.client;

        with_retry("get", || {
            let col = col.clone();
            let pid = pid.clone();
            async move {
                let response = client
                    .get_points(
                        GetPointsBuilder::new(&col, vec![pid])
                            .with_payload(true)
                            .with_vectors(true),
                    )
                    .await
                    .map_err(|e| map_qdrant_err(e, "get"))?;

                let record = response.result.into_iter().next().map(|pt| {
                    let vector = pt.vectors.and_then(extract_vector);
                    VectorRecord {
                        id: pt.id.as_ref().map(point_id_to_str).unwrap_or_default(),
                        vector,
                        payload: qdrant_map_to_payload(pt.payload),
                    }
                });
                Ok(record)
            }
        })
        .await
    }

    async fn list(
        &self,
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        let col = col.to_string();
        let filter = filters.map(filter_to_qdrant);
        let scroll_limit = limit.unwrap_or(100) as u32;
        let client = &self.client;

        with_retry("list", || {
            let col = col.clone();
            let filter = filter.clone();
            async move {
                let mut builder = ScrollPointsBuilder::new(&col)
                    .limit(scroll_limit)
                    .with_payload(true)
                    .with_vectors(true);
                if let Some(f) = filter {
                    builder = builder.filter(f);
                }
                let response = client
                    .scroll(builder)
                    .await
                    .map_err(|e| map_qdrant_err(e, "list"))?;

                let records = response
                    .result
                    .into_iter()
                    .map(|pt| {
                        let vector = pt.vectors.and_then(extract_vector);
                        VectorRecord {
                            id: pt.id.as_ref().map(point_id_to_str).unwrap_or_default(),
                            vector,
                            payload: qdrant_map_to_payload(pt.payload),
                        }
                    })
                    .collect();
                Ok(records)
            }
        })
        .await
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        let client = &self.client;
        with_retry("list_cols", || async move {
            let response = client
                .list_collections()
                .await
                .map_err(|e| map_qdrant_err(e, "list_cols"))?;
            let names = response
                .collections
                .into_iter()
                .map(|c| c.name)
                .collect();
            Ok(names)
        })
        .await
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let name = name.to_string();
        let client = &self.client;
        with_retry("delete_col", || {
            let name = name.clone();
            async move {
                client
                    .delete_collection(DeleteCollectionBuilder::new(&name))
                    .await
                    .map_err(|e| map_qdrant_err(e, "delete_col"))?;
                Ok(())
            }
        })
        .await
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let name = name.to_string();
        let client = &self.client;
        with_retry("col_info", || {
            let name = name.clone();
            async move {
                let info = client
                    .collection_info(&name)
                    .await
                    .map_err(|e| map_qdrant_err(e, "col_info"))?;

                let count = info
                    .result
                    .as_ref()
                    .and_then(|r| r.points_count)
                    .unwrap_or(0);
                let dimension = info
                    .result
                    .as_ref()
                    .and_then(|r| r.config.as_ref())
                    .and_then(|c| c.params.as_ref())
                    .and_then(|p| {
                        use qdrant_client::qdrant::vectors_config::Config;
                        match &p.vectors_config {
                            Some(vc) => match &vc.config {
                                Some(Config::Params(params)) => Some(params.size as usize),
                                Some(Config::ParamsMap(map)) => map
                                    .map
                                    .values()
                                    .next()
                                    .map(|params| params.size as usize),
                                None => None,
                            },
                            None => None,
                        }
                    })
                    .unwrap_or(0);

                Ok(CollectionInfo {
                    name,
                    dimension,
                    count,
                })
            }
        })
        .await
    }

    async fn reset(&self) -> Result<()> {
        let cols = self.list_cols().await?;
        for col in cols {
            self.delete_col(&col).await?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // --- Unit tests for filter translation ---

    #[test]
    fn test_filter_eq_string() {
        let expr = FilterExpression::Comparison {
            field: "color".to_string(),
            op: CompareOp::Eq,
            value: Value::String("red".to_string()),
        };
        let filter = filter_to_qdrant(&expr);
        assert!(!filter.must.is_empty());
    }

    #[test]
    fn test_filter_ne() {
        let expr = FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::Ne,
            value: Value::String("deleted".to_string()),
        };
        let filter = filter_to_qdrant(&expr);
        assert!(!filter.must_not.is_empty());
    }

    #[test]
    fn test_filter_range_ops() {
        for op in [CompareOp::Gt, CompareOp::Gte, CompareOp::Lt, CompareOp::Lte] {
            let expr = FilterExpression::Comparison {
                field: "score".to_string(),
                op,
                value: Value::Number(serde_json::Number::from(85)),
            };
            let filter = filter_to_qdrant(&expr);
            assert!(!filter.must.is_empty());
        }
    }

    #[test]
    fn test_filter_in() {
        let expr = FilterExpression::Comparison {
            field: "section".to_string(),
            op: CompareOp::In,
            value: Value::Array(vec![
                Value::String("debugging".to_string()),
                Value::String("commands".to_string()),
            ]),
        };
        let filter = filter_to_qdrant(&expr);
        assert!(!filter.must.is_empty());
    }

    #[test]
    fn test_filter_nin() {
        let expr = FilterExpression::Comparison {
            field: "section".to_string(),
            op: CompareOp::Nin,
            value: Value::Array(vec![Value::String("archived".to_string())]),
        };
        let filter = filter_to_qdrant(&expr);
        assert!(!filter.must_not.is_empty());
    }

    #[test]
    fn test_filter_contains() {
        let expr = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::Contains,
            value: Value::String("rust".to_string()),
        };
        let filter = filter_to_qdrant(&expr);
        assert!(!filter.must.is_empty());
    }

    #[test]
    fn test_filter_icontains() {
        let expr = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::IContains,
            value: Value::String("RUST".to_string()),
        };
        let filter = filter_to_qdrant(&expr);
        assert!(!filter.must.is_empty());
    }

    #[test]
    fn test_filter_and() {
        let expr = FilterExpression::And(vec![
            FilterExpression::Comparison {
                field: "score".to_string(),
                op: CompareOp::Gte,
                value: Value::Number(80.into()),
            },
            FilterExpression::Comparison {
                field: "color".to_string(),
                op: CompareOp::Eq,
                value: Value::String("blue".to_string()),
            },
        ]);
        let filter = filter_to_qdrant(&expr);
        assert_eq!(filter.must.len(), 2);
    }

    #[test]
    fn test_filter_or() {
        let expr = FilterExpression::Or(vec![
            FilterExpression::Comparison {
                field: "score".to_string(),
                op: CompareOp::Gte,
                value: Value::Number(90.into()),
            },
            FilterExpression::Comparison {
                field: "color".to_string(),
                op: CompareOp::Eq,
                value: Value::String("red".to_string()),
            },
        ]);
        let filter = filter_to_qdrant(&expr);
        assert_eq!(filter.should.len(), 2);
    }

    #[test]
    fn test_filter_not() {
        let expr = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::Eq,
            value: Value::String("archived".to_string()),
        }));
        let filter = filter_to_qdrant(&expr);
        assert_eq!(filter.must_not.len(), 1);
    }

    #[test]
    fn test_filter_nested() {
        let expr = FilterExpression::And(vec![
            FilterExpression::Or(vec![
                FilterExpression::Comparison {
                    field: "score".to_string(),
                    op: CompareOp::Gte,
                    value: Value::Number(80.into()),
                },
                FilterExpression::Comparison {
                    field: "section".to_string(),
                    op: CompareOp::Eq,
                    value: Value::String("commands".to_string()),
                },
            ]),
            FilterExpression::Not(Box::new(FilterExpression::Comparison {
                field: "user_id".to_string(),
                op: CompareOp::Eq,
                value: Value::String("user2".to_string()),
            })),
        ]);
        let filter = filter_to_qdrant(&expr);
        assert_eq!(filter.must.len(), 2);
    }

    // --- Unit tests for ID conversion ---

    #[test]
    fn test_point_id_roundtrip() {
        let uuid_str = "550e8400-e29b-41d4-a716-446655440000";
        let pid = str_to_point_id(uuid_str);
        let back = point_id_to_str(&pid);
        assert_eq!(back, uuid_str);
    }

    // --- Unit tests for payload conversion ---

    #[test]
    fn test_payload_conversion() {
        let mut payload = Payload::new();
        payload.insert("key".to_string(), Value::String("value".to_string()));
        payload.insert("count".to_string(), Value::Number(42.into()));
        payload.insert("flag".to_string(), Value::Bool(true));

        let qdrant_payload = payload_to_qdrant(&payload);
        let back = qdrant_to_payload(qdrant_payload);

        assert_eq!(back.get("key"), Some(&Value::String("value".to_string())));
        assert_eq!(back.get("flag"), Some(&Value::Bool(true)));
    }

    #[test]
    fn test_value_to_f64_cases() {
        assert_eq!(value_to_f64(&Value::Number(42.into())), 42.0);
        assert_eq!(
            value_to_f64(&Value::String("3.14".to_string())),
            3.14
        );
        assert_eq!(value_to_f64(&Value::Null), 0.0);
    }
}

// ---------------------------------------------------------------------------
// Integration tests (require running Qdrant instance)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod integration_tests {
    use super::*;

    /// Helper to create a test store from QDRANT_URL env var.
    fn make_test_store() -> Option<QdrantVectorStore> {
        let url = std::env::var("QDRANT_URL").ok()?;
        let config = VectorStoreConfig {
            provider: "qdrant".to_string(),
            url: Some(url),
            api_key: std::env::var("QDRANT_API_KEY").ok(),
            collection_name: "test".to_string(),
            embedding_dims: None,
            path: None,
            extra: HashMap::new(),
        };
        QdrantVectorStore::new(&config).ok()
    }

    /// Generate a unique collection name for test isolation.
    fn test_col() -> String {
        format!(
            "test_{}",
            uuid::Uuid::new_v4().to_string().replace('-', "")
        )
    }

    #[tokio::test]
    #[ignore = "requires running Qdrant instance (set QDRANT_URL)"]
    async fn test_qdrant_crud() {
        let store = make_test_store().expect("QDRANT_URL not set");
        let col = test_col();

        // Create collection
        store.create_col(&col, 3).await.unwrap();

        // Insert
        let vecs = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let payloads = vec![
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), Value::String("red".to_string()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), Value::String("blue".to_string()));
                p
            },
        ];
        let ids = store.insert(&col, &vecs, &payloads).await.unwrap();
        assert_eq!(ids.len(), 2);

        // Get
        let record = store.get(&col, &ids[0]).await.unwrap();
        assert!(record.is_some());
        let rec = record.unwrap();
        assert_eq!(
            rec.payload.get("color"),
            Some(&Value::String("red".to_string()))
        );

        // Update payload
        let mut new_payload = Payload::new();
        new_payload.insert("color".to_string(), Value::String("green".to_string()));
        store
            .update(&col, &ids[0], None, Some(&new_payload))
            .await
            .unwrap();
        let updated = store.get(&col, &ids[0]).await.unwrap().unwrap();
        assert_eq!(
            updated.payload.get("color"),
            Some(&Value::String("green".to_string()))
        );

        // Delete
        store.delete(&col, &ids[0..1].to_vec()).await.unwrap();
        let deleted = store.get(&col, &ids[0]).await.unwrap();
        assert!(deleted.is_none());

        // Cleanup
        store.delete_col(&col).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires running Qdrant instance (set QDRANT_URL)"]
    async fn test_qdrant_search_with_filter() {
        let store = make_test_store().expect("QDRANT_URL not set");
        let col = test_col();

        store.create_col(&col, 3).await.unwrap();

        let vecs = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        let payloads = vec![
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), Value::String("red".to_string()));
                p.insert("score".to_string(), Value::Number(90.into()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), Value::String("blue".to_string()));
                p.insert("score".to_string(), Value::Number(70.into()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), Value::String("red".to_string()));
                p.insert("score".to_string(), Value::Number(80.into()));
                p
            },
        ];
        store.insert(&col, &vecs, &payloads).await.unwrap();

        // Search with Eq filter
        let filter = FilterExpression::Comparison {
            field: "color".to_string(),
            op: CompareOp::Eq,
            value: Value::String("red".to_string()),
        };
        let results = store
            .search(&col, &[1.0, 0.0, 0.0], 10, Some(&filter))
            .await
            .unwrap();
        assert_eq!(results.len(), 2);

        // Search with range filter
        let filter = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Gte,
            value: Value::Number(80.into()),
        };
        let results = store
            .search(&col, &[1.0, 0.0, 0.0], 10, Some(&filter))
            .await
            .unwrap();
        assert_eq!(results.len(), 2);

        // Cleanup
        store.delete_col(&col).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires running Qdrant instance (set QDRANT_URL)"]
    async fn test_qdrant_list_and_col_info() {
        let store = make_test_store().expect("QDRANT_URL not set");
        let col = test_col();

        store.create_col(&col, 4).await.unwrap();

        let vecs = vec![vec![1.0, 0.0, 0.0, 0.0]];
        let payloads = vec![Payload::new()];
        store.insert(&col, &vecs, &payloads).await.unwrap();

        // Col info
        let info = store.col_info(&col).await.unwrap();
        assert_eq!(info.name, col);
        assert_eq!(info.dimension, 4);
        assert_eq!(info.count, 1);

        // List cols
        let cols = store.list_cols().await.unwrap();
        assert!(cols.contains(&col));

        // List records
        let records = store.list(&col, None, None).await.unwrap();
        assert_eq!(records.len(), 1);

        // Cleanup
        store.delete_col(&col).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires running Qdrant instance (set QDRANT_URL)"]
    async fn test_qdrant_empty_insert() {
        let store = make_test_store().expect("QDRANT_URL not set");
        let col = test_col();
        store.create_col(&col, 3).await.unwrap();

        // Empty insert should be no-op
        let ids = store.insert(&col, &[], &[]).await.unwrap();
        assert!(ids.is_empty());

        store.delete_col(&col).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires running Qdrant instance (set QDRANT_URL)"]
    async fn test_qdrant_reset() {
        let store = make_test_store().expect("QDRANT_URL not set");
        let col1 = test_col();
        let col2 = test_col();

        store.create_col(&col1, 3).await.unwrap();
        store.create_col(&col2, 3).await.unwrap();

        store.reset().await.unwrap();

        let cols = store.list_cols().await.unwrap();
        assert!(!cols.contains(&col1));
        assert!(!cols.contains(&col2));
    }
}
