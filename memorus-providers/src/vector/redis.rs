//! Redis/Valkey VectorStore implementation via RediSearch.
//!
//! Uses the `redis` crate with async (Tokio) support to communicate with
//! Redis (or Valkey, which is protocol-compatible). Vector search uses the
//! RediSearch module (`FT.CREATE`, `FT.SEARCH`, etc.).
//!
//! # Storage Layout
//!
//! Each vector record is stored as a Redis Hash:
//! - Key: `{prefix}:{collection}:{id}`
//! - Fields:
//!   - `vector` — f32 vector as little-endian binary blob
//!   - `payload` — JSON-serialised metadata string
//!
//! A RediSearch index is created per collection:
//! - Index name: `{prefix}:{collection}`
//! - Schema: `vector VECTOR HNSW 6 TYPE FLOAT32 DIM {dim} DISTANCE_METRIC COSINE`
//!   `payload_json TAG SEPARATOR ,`

use async_trait::async_trait;
use redis::aio::MultiplexedConnection;
use redis::{AsyncCommands, Value as RedisValue};
use serde_json::Value;
use tracing::{debug, warn};

use memorus_core::config::VectorStoreConfig;
use memorus_core::error::{MemoryError, Result};
use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::traits::vector_store::{
    CollectionInfo, Payload, VectorRecord, VectorSearchResult, VectorStore,
};

const DEFAULT_REDIS_URL: &str = "redis://localhost:6379";
const DEFAULT_PREFIX: &str = "memorus";

/// Redis/Valkey-backed VectorStore using RediSearch module.
pub struct RedisVectorStore {
    conn: MultiplexedConnection,
    prefix: String,
}

/// Valkey is fully Redis-protocol compatible — use the same implementation.
pub type ValkeyVectorStore = RedisVectorStore;

impl RedisVectorStore {
    /// Create a new RedisVectorStore from the given config.
    ///
    /// Config fields used:
    /// - `url`: Redis connection URL (default `redis://localhost:6379`)
    /// - `extra["prefix"]`: key prefix (default `"memorus"`)
    pub async fn new(config: &VectorStoreConfig) -> Result<Self> {
        let url = config
            .url
            .as_deref()
            .unwrap_or(DEFAULT_REDIS_URL);

        let client = redis::Client::open(url).map_err(|e| MemoryError::ConfigError {
            message: format!("Failed to open Redis client: {e}"),
        })?;

        let conn = client
            .get_multiplexed_tokio_connection()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to connect to Redis: {e}"),
                source: Box::new(e),
            })?;

        let prefix = config
            .extra
            .get("prefix")
            .and_then(|v| v.as_str())
            .unwrap_or(DEFAULT_PREFIX)
            .to_string();

        Ok(Self { conn, prefix })
    }

    /// Synchronous constructor for factory registration (wraps the async new).
    /// This stores the config and defers connection to first use.
    pub fn new_sync(config: &VectorStoreConfig) -> Result<Self> {
        let url = config
            .url
            .as_deref()
            .unwrap_or(DEFAULT_REDIS_URL)
            .to_string();

        let prefix = config
            .extra
            .get("prefix")
            .and_then(|v| v.as_str())
            .unwrap_or(DEFAULT_PREFIX)
            .to_string();

        // Create client synchronously to validate URL
        let client = redis::Client::open(url.as_str()).map_err(|e| MemoryError::ConfigError {
            message: format!("Failed to open Redis client: {e}"),
        })?;

        // Get connection via tokio runtime
        let conn = tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(async {
                client.get_multiplexed_tokio_connection().await
            })
        })
        .map_err(|e| MemoryError::StorageError {
            message: format!("Failed to connect to Redis: {e}"),
            source: Box::new(e),
        })?;

        Ok(Self { conn, prefix })
    }

    /// Build the Redis key for a document.
    fn key(&self, col: &str, id: &str) -> String {
        format!("{}:{}:{}", self.prefix, col, id)
    }

    /// Build the key prefix for a collection (used in index PREFIX).
    fn col_prefix(&self, col: &str) -> String {
        format!("{}:{}:", self.prefix, col)
    }

    /// Build the RediSearch index name for a collection.
    fn index_name(&self, col: &str) -> String {
        format!("{}:{}", self.prefix, col)
    }

    /// Get a mutable connection clone for async operations.
    fn conn(&self) -> MultiplexedConnection {
        self.conn.clone()
    }

    /// Execute a raw Redis command.
    async fn raw_cmd(&self, args: &[&str]) -> Result<RedisValue> {
        let mut cmd = redis::cmd(args[0]);
        for arg in &args[1..] {
            cmd.arg(*arg);
        }
        let mut conn = self.conn();
        cmd.query_async(&mut conn)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Redis command '{}' failed: {e}", args[0]),
                source: Box::new(e),
            })
    }

    /// Encode a Payload to JSON string.
    fn encode_payload(payload: &Payload) -> String {
        serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string())
    }

    /// Decode a JSON string back to Payload.
    fn decode_payload(raw: &str) -> Payload {
        serde_json::from_str(raw).unwrap_or_default()
    }
}

// ======================================================================
// Vector binary encoding/decoding
// ======================================================================

/// Convert f32 vector to little-endian byte representation.
fn vec_f32_to_bytes(vec: &[f32]) -> Vec<u8> {
    vec.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Convert little-endian bytes back to f32 vector.
fn bytes_to_vec_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

// ======================================================================
// FilterExpression -> RediSearch filter syntax
// ======================================================================

/// Translate a `FilterExpression` tree into a RediSearch filter query string.
///
/// Returns a filter string suitable for prepending to a `FT.SEARCH` query.
/// Returns `"*"` if the filter is empty (matches all).
pub fn filter_to_redis(filter: &FilterExpression) -> Result<String> {
    match filter {
        FilterExpression::And(exprs) => {
            if exprs.is_empty() {
                return Ok("*".to_string());
            }
            let parts: Vec<String> = exprs
                .iter()
                .map(filter_to_redis)
                .collect::<Result<_>>()?;
            // RediSearch AND is implicit (space-separated)
            Ok(parts.join(" "))
        }
        FilterExpression::Or(exprs) => {
            if exprs.is_empty() {
                return Ok("*".to_string());
            }
            let parts: Vec<String> = exprs
                .iter()
                .map(filter_to_redis)
                .collect::<Result<_>>()?;
            // RediSearch OR uses | inside parentheses
            Ok(format!("({})", parts.join(" | ")))
        }
        FilterExpression::Not(expr) => {
            let inner = filter_to_redis(expr)?;
            Ok(format!("-({inner})"))
        }
        FilterExpression::Comparison { field, op, value } => {
            comparison_to_redis(field, op, value)
        }
    }
}

/// Translate a single comparison to RediSearch filter syntax.
fn comparison_to_redis(field: &str, op: &CompareOp, value: &Value) -> Result<String> {
    match op {
        CompareOp::Eq => {
            let val_str = redis_tag_value(value);
            Ok(format!("@{field}:{{{val_str}}}"))
        }
        CompareOp::Ne => {
            let val_str = redis_tag_value(value);
            Ok(format!("-@{field}:{{{val_str}}}"))
        }
        CompareOp::Gt => {
            let num = value_to_redis_num(value);
            Ok(format!("@{field}:[({num} +inf]"))
        }
        CompareOp::Gte => {
            let num = value_to_redis_num(value);
            Ok(format!("@{field}:[{num} +inf]"))
        }
        CompareOp::Lt => {
            let num = value_to_redis_num(value);
            Ok(format!("@{field}:[-inf ({num}]"))
        }
        CompareOp::Lte => {
            let num = value_to_redis_num(value);
            Ok(format!("@{field}:[-inf {num}]"))
        }
        CompareOp::In => match value {
            Value::Array(arr) => {
                let vals: Vec<String> = arr.iter().map(redis_tag_value).collect();
                Ok(format!("@{field}:{{{}}}", vals.join("|")))
            }
            _ => Err(MemoryError::FilterError {
                message: format!("Expected array for In operator, got: {value}"),
            }),
        },
        CompareOp::Nin => match value {
            Value::Array(arr) => {
                let vals: Vec<String> = arr.iter().map(redis_tag_value).collect();
                Ok(format!("-@{field}:{{{}}}", vals.join("|")))
            }
            _ => Err(MemoryError::FilterError {
                message: format!("Expected array for Nin operator, got: {value}"),
            }),
        },
        CompareOp::Contains | CompareOp::IContains => {
            // RediSearch text search with wildcard
            let s = match value {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            // Use text field search
            Ok(format!("@{field}:*{s}*"))
        }
    }
}

/// Convert a JSON value to a RediSearch TAG value (escaped).
fn redis_tag_value(value: &Value) -> String {
    match value {
        Value::String(s) => redis_escape_tag(s),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        other => redis_escape_tag(&other.to_string()),
    }
}

/// Escape special characters in RediSearch TAG values.
fn redis_escape_tag(s: &str) -> String {
    // RediSearch TAG special chars that need escaping
    s.replace('\\', "\\\\")
        .replace('{', "\\{")
        .replace('}', "\\}")
        .replace('|', "\\|")
        .replace(' ', "\\ ")
}

/// Convert a JSON value to a numeric string for range queries.
fn value_to_redis_num(value: &Value) -> String {
    match value {
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                f.to_string()
            } else {
                "0".to_string()
            }
        }
        Value::String(s) => s.clone(),
        _ => "0".to_string(),
    }
}

// ======================================================================
// Helper: parse FT.SEARCH response
// ======================================================================

/// Extract string from a RedisValue.
fn redis_value_to_string(v: &RedisValue) -> Option<String> {
    match v {
        RedisValue::BulkString(bytes) => String::from_utf8(bytes.clone()).ok(),
        RedisValue::SimpleString(s) => Some(s.clone()),
        RedisValue::Int(i) => Some(i.to_string()),
        _ => None,
    }
}

/// Extract bytes from a RedisValue.
fn redis_value_to_bytes(v: &RedisValue) -> Option<Vec<u8>> {
    match v {
        RedisValue::BulkString(bytes) => Some(bytes.clone()),
        _ => None,
    }
}

/// Parse a RediSearch FT.SEARCH result into VectorRecords.
/// FT.SEARCH returns: [total, key1, [field1, val1, field2, val2, ...], key2, ...]
fn parse_ft_search_records(result: &RedisValue) -> Vec<VectorRecord> {
    let arr = match result {
        RedisValue::Array(arr) => arr,
        _ => return vec![],
    };

    if arr.is_empty() {
        return vec![];
    }

    // First element is total count
    let mut records = Vec::new();
    let mut i = 1;
    while i + 1 < arr.len() {
        // key
        let full_key = redis_value_to_string(&arr[i]).unwrap_or_default();
        // Extract id from key (prefix:col:id -> id)
        let id = full_key
            .rsplit(':')
            .next()
            .unwrap_or(&full_key)
            .to_string();

        // field-value array
        i += 1;
        if let RedisValue::Array(fields) = &arr[i] {
            let mut vector: Option<Vec<f32>> = None;
            let mut payload = Payload::new();

            let mut j = 0;
            while j + 1 < fields.len() {
                let field_name = redis_value_to_string(&fields[j]).unwrap_or_default();
                match field_name.as_str() {
                    "vector" => {
                        if let Some(bytes) = redis_value_to_bytes(&fields[j + 1]) {
                            vector = Some(bytes_to_vec_f32(&bytes));
                        }
                    }
                    "payload" => {
                        if let Some(s) = redis_value_to_string(&fields[j + 1]) {
                            payload = RedisVectorStore::decode_payload(&s);
                        }
                    }
                    "__vector_score" | "__score" => {
                        // Skip score fields in record parsing
                    }
                    _ => {}
                }
                j += 2;
            }

            records.push(VectorRecord {
                id,
                vector,
                payload,
            });
        }
        i += 1;
    }

    records
}

/// Parse FT.SEARCH result into VectorSearchResults (with scores).
fn parse_ft_search_results(result: &RedisValue) -> Vec<VectorSearchResult> {
    let arr = match result {
        RedisValue::Array(arr) => arr,
        _ => return vec![],
    };

    if arr.is_empty() {
        return vec![];
    }

    let mut results = Vec::new();
    let mut i = 1;
    while i + 1 < arr.len() {
        // key
        let full_key = redis_value_to_string(&arr[i]).unwrap_or_default();
        let id = full_key
            .rsplit(':')
            .next()
            .unwrap_or(&full_key)
            .to_string();

        // field-value array
        i += 1;
        if let RedisValue::Array(fields) = &arr[i] {
            let mut score: f64 = 0.0;
            let mut payload = Payload::new();

            let mut j = 0;
            while j + 1 < fields.len() {
                let field_name = redis_value_to_string(&fields[j]).unwrap_or_default();
                match field_name.as_str() {
                    "__vector_score" | "__score" => {
                        if let Some(s) = redis_value_to_string(&fields[j + 1]) {
                            // RediSearch returns distance, convert to similarity
                            score = 1.0 - s.parse::<f64>().unwrap_or(1.0);
                        }
                    }
                    "payload" => {
                        if let Some(s) = redis_value_to_string(&fields[j + 1]) {
                            payload = RedisVectorStore::decode_payload(&s);
                        }
                    }
                    _ => {}
                }
                j += 2;
            }

            results.push(VectorSearchResult {
                id,
                score,
                payload,
            });
        }
        i += 1;
    }

    results
}

// ======================================================================
// VectorStore trait implementation
// ======================================================================

#[async_trait]
impl VectorStore for RedisVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        let index = self.index_name(name);
        let prefix = self.col_prefix(name);
        let dim_str = dimension.to_string();

        // FT.CREATE {index} ON HASH PREFIX 1 {prefix}
        //   SCHEMA
        //     vector VECTOR HNSW 6 TYPE FLOAT32 DIM {dim} DISTANCE_METRIC COSINE
        //     payload TEXT
        let result = self
            .raw_cmd(&[
                "FT.CREATE",
                &index,
                "ON",
                "HASH",
                "PREFIX",
                "1",
                &prefix,
                "SCHEMA",
                "vector",
                "VECTOR",
                "HNSW",
                "6",
                "TYPE",
                "FLOAT32",
                "DIM",
                &dim_str,
                "DISTANCE_METRIC",
                "COSINE",
                "payload",
                "TEXT",
            ])
            .await;

        match result {
            Ok(_) => {
                debug!("Redis: created index '{index}' with dimension {dimension}");
            }
            Err(e) => {
                // "Index already exists" is acceptable
                let msg = e.to_string();
                if msg.contains("Index already exists") {
                    debug!("Redis: index '{index}' already exists");
                } else {
                    return Err(e);
                }
            }
        }

        // Store dimension metadata
        let meta_key = format!("{}:{}:__meta__", self.prefix, name);
        let mut conn = self.conn();
        conn.hset::<_, _, _, ()>(&meta_key, "dimension", dimension.to_string())
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Redis: failed to store metadata: {e}"),
                source: Box::new(e),
            })?;

        Ok(())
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

        // Use pipeline for batch insert
        let mut pipe = redis::pipe();
        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();
            let key = self.key(col, &id);
            let vector_bytes = vec_f32_to_bytes(vec);
            let payload_json = Self::encode_payload(payload);

            pipe.cmd("HSET")
                .arg(&key)
                .arg("vector")
                .arg(vector_bytes)
                .arg("payload")
                .arg(&payload_json);

            ids.push(id);
        }

        let mut conn = self.conn();
        pipe.query_async::<Vec<RedisValue>>(&mut conn)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Redis insert into '{col}': {e}"),
                source: Box::new(e),
            })?;

        debug!("Redis: inserted {} vectors into '{col}'", ids.len());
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
        let query_bytes = vec_f32_to_bytes(query);
        let limit_str = limit.to_string();

        // Build filter expression
        let filter_str = match filters {
            Some(f) => filter_to_redis(f)?,
            None => "*".to_string(),
        };

        // FT.SEARCH {index} "{filter}=>[KNN {limit} @vector $BLOB]"
        //   PARAMS 2 BLOB {query_bytes}
        //   SORTBY __vector_score ASC
        //   LIMIT 0 {limit}
        //   RETURN 3 __vector_score payload vector
        let query_str = format!("{filter_str}=>[KNN {limit} @vector $BLOB]");

        let mut cmd = redis::cmd("FT.SEARCH");
        cmd.arg(&index)
            .arg(&query_str)
            .arg("PARAMS")
            .arg("2")
            .arg("BLOB")
            .arg(query_bytes)
            .arg("SORTBY")
            .arg("__vector_score")
            .arg("ASC")
            .arg("LIMIT")
            .arg("0")
            .arg(&limit_str)
            .arg("RETURN")
            .arg("2")
            .arg("__vector_score")
            .arg("payload")
            .arg("DIALECT")
            .arg("2");

        let mut conn = self.conn();
        let result: RedisValue = cmd.query_async(&mut conn).await.map_err(|e| {
            MemoryError::StorageError {
                message: format!("Redis search in '{col}': {e}"),
                source: Box::new(e),
            }
        })?;

        Ok(parse_ft_search_results(&result))
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }

        let mut pipe = redis::pipe();
        for id in ids {
            let key = self.key(col, id);
            pipe.del(&key);
        }

        let mut conn = self.conn();
        pipe.query_async::<Vec<RedisValue>>(&mut conn)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Redis delete from '{col}': {e}"),
                source: Box::new(e),
            })?;

        debug!("Redis: deleted {} vectors from '{col}'", ids.len());
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        let key = self.key(col, id);
        let mut pipe = redis::pipe();

        if let Some(vec) = vector {
            let vector_bytes = vec_f32_to_bytes(vec);
            pipe.cmd("HSET")
                .arg(&key)
                .arg("vector")
                .arg(vector_bytes);
        }
        if let Some(p) = payload {
            let payload_json = Self::encode_payload(p);
            pipe.cmd("HSET")
                .arg(&key)
                .arg("payload")
                .arg(&payload_json);
        }

        let mut conn = self.conn();
        pipe.query_async::<Vec<RedisValue>>(&mut conn)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Redis update '{id}' in '{col}': {e}"),
                source: Box::new(e),
            })?;

        debug!("Redis: updated vector '{id}' in '{col}'");
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let key = self.key(col, id);

        let mut conn = self.conn();
        let result: RedisValue = redis::cmd("HGETALL")
            .arg(&key)
            .query_async(&mut conn)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Redis get '{id}' from '{col}': {e}"),
                source: Box::new(e),
            })?;

        match &result {
            RedisValue::Array(arr) if arr.is_empty() => Ok(None),
            RedisValue::Array(fields) => {
                let mut vector: Option<Vec<f32>> = None;
                let mut payload = Payload::new();

                let mut j = 0;
                while j + 1 < fields.len() {
                    let field_name = redis_value_to_string(&fields[j]).unwrap_or_default();
                    match field_name.as_str() {
                        "vector" => {
                            if let Some(bytes) = redis_value_to_bytes(&fields[j + 1]) {
                                vector = Some(bytes_to_vec_f32(&bytes));
                            }
                        }
                        "payload" => {
                            if let Some(s) = redis_value_to_string(&fields[j + 1]) {
                                payload = Self::decode_payload(&s);
                            }
                        }
                        _ => {}
                    }
                    j += 2;
                }

                Ok(Some(VectorRecord {
                    id: id.to_string(),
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
        let index = self.index_name(col);
        let effective_limit = limit.unwrap_or(1000);
        let limit_str = effective_limit.to_string();

        let filter_str = match filters {
            Some(f) => filter_to_redis(f)?,
            None => "*".to_string(),
        };

        // FT.SEARCH {index} "{filter}" LIMIT 0 {limit} RETURN 2 payload vector
        let result = self
            .raw_cmd(&[
                "FT.SEARCH",
                &index,
                &filter_str,
                "LIMIT",
                "0",
                &limit_str,
                "RETURN",
                "2",
                "payload",
                "vector",
            ])
            .await?;

        Ok(parse_ft_search_records(&result))
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        // FT._LIST returns all index names
        let result = self.raw_cmd(&["FT._LIST"]).await?;

        let names = match result {
            RedisValue::Array(arr) => arr
                .iter()
                .filter_map(redis_value_to_string)
                .filter_map(|name| {
                    // Index names are prefix:col — extract col part
                    name.strip_prefix(&format!("{}:", self.prefix))
                        .map(String::from)
                })
                .collect(),
            _ => vec![],
        };

        Ok(names)
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let index = self.index_name(name);

        // FT.DROPINDEX with DD flag to also delete associated documents
        match self.raw_cmd(&["FT.DROPINDEX", &index, "DD"]).await {
            Ok(_) => {
                debug!("Redis: dropped index '{index}' with documents");
            }
            Err(e) => {
                warn!("Redis: drop index '{index}' error: {e}");
            }
        }

        // Also delete the metadata key
        let meta_key = format!("{}:{}:__meta__", self.prefix, name);
        let mut conn = self.conn();
        let _: std::result::Result<(), _> = conn.del(&meta_key).await;

        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let index = self.index_name(name);

        // FT.INFO {index} returns details about the index
        let result = self.raw_cmd(&["FT.INFO", &index]).await?;

        let mut dimension = 0_usize;
        let mut count = 0_u64;

        if let RedisValue::Array(arr) = &result {
            let mut i = 0;
            while i + 1 < arr.len() {
                if let Some(key) = redis_value_to_string(&arr[i]) {
                    if key.as_str() == "num_docs" {
                        if let Some(s) = redis_value_to_string(&arr[i + 1]) {
                            count = s.parse().unwrap_or(0);
                        }
                    }
                }
                i += 2;
            }
        }

        // Get dimension from metadata
        let meta_key = format!("{}:{}:__meta__", self.prefix, name);
        let mut conn = self.conn();
        let dim_str: std::result::Result<String, _> =
            conn.hget(&meta_key, "dimension").await;
        if let Ok(s) = dim_str {
            dimension = s.parse().unwrap_or(0);
        }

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
        debug!("Redis: reset - dropped {} indices", cols.len());
        Ok(())
    }
}

// ======================================================================
// Unit tests
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // --- Vector binary encoding tests ---

    #[test]
    fn test_vec_f32_roundtrip() {
        let original = vec![1.0_f32, 2.5, -3.7, 0.0];
        let bytes = vec_f32_to_bytes(&original);
        let decoded = bytes_to_vec_f32(&bytes);
        assert_eq!(original, decoded);
    }

    #[test]
    fn test_vec_f32_empty() {
        let empty: Vec<f32> = vec![];
        let bytes = vec_f32_to_bytes(&empty);
        assert!(bytes.is_empty());
        let decoded = bytes_to_vec_f32(&bytes);
        assert!(decoded.is_empty());
    }

    #[test]
    fn test_vec_f32_byte_length() {
        let vec = vec![1.0_f32, 2.0, 3.0];
        let bytes = vec_f32_to_bytes(&vec);
        assert_eq!(bytes.len(), 12); // 3 * 4 bytes
    }

    // --- Filter translation tests ---

    #[test]
    fn test_filter_eq() {
        let f = FilterExpression::Comparison {
            field: "user_id".to_string(),
            op: CompareOp::Eq,
            value: Value::String("u1".to_string()),
        };
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "@user_id:{u1}");
    }

    #[test]
    fn test_filter_ne() {
        let f = FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::Ne,
            value: Value::String("deleted".to_string()),
        };
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "-@status:{deleted}");
    }

    #[test]
    fn test_filter_gt() {
        let f = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Gt,
            value: json!(80),
        };
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "@score:[(80 +inf]");
    }

    #[test]
    fn test_filter_gte() {
        let f = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Gte,
            value: json!(80),
        };
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "@score:[80 +inf]");
    }

    #[test]
    fn test_filter_lt() {
        let f = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Lt,
            value: json!(80),
        };
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "@score:[-inf (80]");
    }

    #[test]
    fn test_filter_lte() {
        let f = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Lte,
            value: json!(80),
        };
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "@score:[-inf 80]");
    }

    #[test]
    fn test_filter_in() {
        let f = FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::In,
            value: json!(["active", "pending"]),
        };
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "@status:{active|pending}");
    }

    #[test]
    fn test_filter_nin() {
        let f = FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::Nin,
            value: json!(["deleted", "archived"]),
        };
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "-@status:{deleted|archived}");
    }

    #[test]
    fn test_filter_contains() {
        let f = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::Contains,
            value: Value::String("test".to_string()),
        };
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "@name:*test*");
    }

    #[test]
    fn test_filter_and() {
        let f = FilterExpression::And(vec![
            FilterExpression::Comparison {
                field: "a".to_string(),
                op: CompareOp::Eq,
                value: json!(1),
            },
            FilterExpression::Comparison {
                field: "b".to_string(),
                op: CompareOp::Eq,
                value: json!(2),
            },
        ]);
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "@a:{1} @b:{2}");
    }

    #[test]
    fn test_filter_or() {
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
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "(@x:{1} | @y:{2})");
    }

    #[test]
    fn test_filter_not() {
        let f = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "active".to_string(),
            op: CompareOp::Eq,
            value: json!(true),
        }));
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "-(@active:{true})");
    }

    #[test]
    fn test_filter_nested() {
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
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "(@score:[80 +inf] | @vip:{true}) -(@banned:{true})");
    }

    #[test]
    fn test_filter_empty_and() {
        let f = FilterExpression::And(vec![]);
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "*");
    }

    #[test]
    fn test_filter_empty_or() {
        let f = FilterExpression::Or(vec![]);
        let expr = filter_to_redis(&f).unwrap();
        assert_eq!(expr, "*");
    }

    #[test]
    fn test_filter_in_non_array_error() {
        let f = FilterExpression::Comparison {
            field: "x".to_string(),
            op: CompareOp::In,
            value: json!(42),
        };
        let result = filter_to_redis(&f);
        assert!(result.is_err());
    }

    #[test]
    fn test_redis_escape_tag() {
        assert_eq!(redis_escape_tag("hello"), "hello");
        assert_eq!(redis_escape_tag("a b"), "a\\ b");
        assert_eq!(redis_escape_tag("a|b"), "a\\|b");
        assert_eq!(redis_escape_tag("{test}"), "\\{test\\}");
    }

    #[test]
    fn test_encode_decode_payload() {
        let mut payload = Payload::new();
        payload.insert("name".to_string(), json!("test"));
        payload.insert("count".to_string(), json!(42));

        let encoded = RedisVectorStore::encode_payload(&payload);
        let decoded = RedisVectorStore::decode_payload(&encoded);

        assert_eq!(decoded.get("name"), Some(&json!("test")));
        assert_eq!(decoded.get("count"), Some(&json!(42)));
    }
}

// ======================================================================
// Integration tests (require running Redis with RediSearch)
// ======================================================================

#[cfg(test)]
mod integration_tests {
    use super::*;
    use std::collections::HashMap;

    async fn make_test_store() -> Option<RedisVectorStore> {
        let url = std::env::var("REDIS_URL").ok()?;
        let config = VectorStoreConfig {
            provider: "redis".to_string(),
            url: Some(url),
            api_key: None,
            collection_name: "test".to_string(),
            embedding_dims: None,
            path: None,
            extra: {
                let mut m = HashMap::new();
                m.insert("prefix".to_string(), Value::String("test_memorus".to_string()));
                m
            },
        };
        RedisVectorStore::new(&config).await.ok()
    }

    fn test_col() -> String {
        format!(
            "test_{}",
            uuid::Uuid::new_v4().to_string().replace('-', "")
        )
    }

    #[tokio::test]
    #[ignore = "requires running Redis with RediSearch (set REDIS_URL)"]
    async fn test_redis_crud() {
        let store = make_test_store().await.expect("REDIS_URL not set");
        let col = test_col();

        // Create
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
        store
            .delete(&col, &ids[0..1].to_vec())
            .await
            .unwrap();
        let deleted = store.get(&col, &ids[0]).await.unwrap();
        assert!(deleted.is_none());

        // Cleanup
        store.delete_col(&col).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires running Redis with RediSearch (set REDIS_URL)"]
    async fn test_redis_list_and_col_info() {
        let store = make_test_store().await.expect("REDIS_URL not set");
        let col = test_col();

        store.create_col(&col, 4).await.unwrap();

        let vecs = vec![vec![1.0, 0.0, 0.0, 0.0]];
        let payloads = vec![Payload::new()];
        store.insert(&col, &vecs, &payloads).await.unwrap();

        // Col info
        let info = store.col_info(&col).await.unwrap();
        assert_eq!(info.name, col);
        assert_eq!(info.dimension, 4);

        // List cols
        let cols = store.list_cols().await.unwrap();
        assert!(cols.contains(&col));

        // Cleanup
        store.delete_col(&col).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires running Redis with RediSearch (set REDIS_URL)"]
    async fn test_redis_empty_insert() {
        let store = make_test_store().await.expect("REDIS_URL not set");
        let col = test_col();
        store.create_col(&col, 3).await.unwrap();

        let ids = store.insert(&col, &[], &[]).await.unwrap();
        assert!(ids.is_empty());

        store.delete_col(&col).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires running Redis with RediSearch (set REDIS_URL)"]
    async fn test_redis_reset() {
        let store = make_test_store().await.expect("REDIS_URL not set");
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
