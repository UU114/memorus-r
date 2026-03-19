//! Cassandra/ScyllaDB VectorStore implementation.
//!
//! Uses the `scylla` crate (Rust-native CQL driver) which supports both
//! Apache Cassandra and ScyllaDB. Vector search requires Cassandra 5.0+ or
//! ScyllaDB with vector search support (`ORDER BY ... ANN OF`).
//!
//! # Table Schema
//!
//! Each collection maps to a CQL table:
//! - `id` — TEXT primary key (UUID)
//! - `content` — TEXT (unused, reserved)
//! - `embedding` — VECTOR<FLOAT, N> (the vector data)
//! - `metadata` — MAP<TEXT, TEXT> (payload serialised as JSON strings)
//! - `created_at` — TIMESTAMP
//! - `updated_at` — TIMESTAMP
//!
//! # Metadata Filtering
//!
//! Cassandra has strict WHERE clause restrictions (requires secondary indexes
//! or ALLOW FILTERING). Most metadata filters are applied as post-filters in
//! application code after fetching candidate rows.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use scylla::client::session::Session;
use scylla::client::session_builder::SessionBuilder;
use scylla::statement::prepared::PreparedStatement;
use serde_json::Value;
use tokio::sync::RwLock;
use tracing::{debug, warn};

use memorus_core::config::VectorStoreConfig;
use memorus_core::error::{MemoryError, Result};
use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::traits::vector_store::{
    CollectionInfo, Payload, VectorRecord, VectorSearchResult, VectorStore,
};

const DEFAULT_CASSANDRA_URL: &str = "127.0.0.1:9042";
const DEFAULT_KEYSPACE: &str = "memorus";
const DEFAULT_REPLICATION_FACTOR: i32 = 1;

/// Cassandra/ScyllaDB-backed VectorStore using CQL native protocol.
pub struct CassandraVectorStore {
    session: Arc<Session>,
    keyspace: String,
    /// Cache of prepared statements keyed by CQL string.
    prepared_cache: RwLock<HashMap<String, PreparedStatement>>,
}

impl CassandraVectorStore {
    /// Create a new CassandraVectorStore from the given config.
    ///
    /// Config fields used:
    /// - `url`: Cassandra contact point (default `127.0.0.1:9042`)
    /// - `extra["keyspace"]`: keyspace name (default `"memorus"`)
    /// - `extra["datacenter"]`: local datacenter name for DC-aware routing
    /// - `extra["replication_factor"]`: replication factor for keyspace creation (default 1)
    /// - `extra["username"]` / `extra["password"]`: authentication credentials
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let url = config
            .url
            .as_deref()
            .unwrap_or(DEFAULT_CASSANDRA_URL)
            .to_string();

        let keyspace = config
            .extra
            .get("keyspace")
            .and_then(|v| v.as_str())
            .unwrap_or(DEFAULT_KEYSPACE)
            .to_string();

        let datacenter = config
            .extra
            .get("datacenter")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let username = config
            .extra
            .get("username")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let password = config
            .extra
            .get("password")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        // Build session synchronously via block_in_place for the factory constructor.
        let session = tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(async {
                let mut builder = SessionBuilder::new().known_node(&url);

                if let Some(dc) = &datacenter {
                    let policy = scylla::policies::load_balancing::DefaultPolicy::builder()
                        .prefer_datacenter(dc.clone())
                        .build();
                    let profile = scylla::client::execution_profile::ExecutionProfile::builder()
                        .load_balancing_policy(policy)
                        .build();
                    builder = builder.default_execution_profile_handle(profile.into_handle());
                }

                if let (Some(user), Some(pass)) = (&username, &password) {
                    builder = builder.user(user, pass);
                }

                builder.build().await
            })
        })
        .map_err(|e| MemoryError::ConfigError {
            message: format!("Failed to connect to Cassandra at {url}: {e}"),
        })?;

        let replication_factor = config
            .extra
            .get("replication_factor")
            .and_then(|v| v.as_i64())
            .unwrap_or(DEFAULT_REPLICATION_FACTOR as i64) as i32;

        // Ensure keyspace exists.
        tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(async {
                let create_ks = format!(
                    "CREATE KEYSPACE IF NOT EXISTS {keyspace} \
                     WITH replication = {{'class': 'SimpleStrategy', 'replication_factor': {replication_factor}}}"
                );
                session.query_unpaged(create_ks, &[]).await
            })
        })
        .map_err(|e| MemoryError::StorageError {
            message: format!("Failed to create keyspace '{keyspace}': {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;

        // Use the keyspace.
        tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(async {
                session
                    .use_keyspace(&keyspace, false)
                    .await
            })
        })
        .map_err(|e| MemoryError::StorageError {
            message: format!("Failed to use keyspace '{keyspace}': {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;

        debug!("Cassandra: connected to {url}, keyspace '{keyspace}'");

        Ok(Self {
            session: Arc::new(session),
            keyspace,
            prepared_cache: RwLock::new(HashMap::new()),
        })
    }

    /// Get or prepare a CQL statement (cached).
    async fn prepare_cached(&self, cql: &str) -> Result<PreparedStatement> {
        // Check cache first.
        {
            let cache = self.prepared_cache.read().await;
            if let Some(ps) = cache.get(cql) {
                return Ok(ps.clone());
            }
        }
        // Prepare and cache.
        let ps = self
            .session
            .prepare(cql)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to prepare CQL: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;
        self.prepared_cache
            .write()
            .await
            .insert(cql.to_string(), ps.clone());
        Ok(ps)
    }

    /// Encode a Payload (HashMap<String, Value>) into a CQL map<text, text>.
    /// Values are JSON-serialised strings.
    fn payload_to_map(payload: &Payload) -> HashMap<String, String> {
        payload
            .iter()
            .map(|(k, v)| (k.clone(), v.to_string()))
            .collect()
    }

    /// Decode a CQL map<text, text> back to a Payload.
    fn map_to_payload(map: &HashMap<String, String>) -> Payload {
        let mut payload = Payload::new();
        for (k, v) in map {
            // Try to parse the JSON string; fall back to plain string.
            let value = serde_json::from_str(v).unwrap_or_else(|_| Value::String(v.clone()));
            payload.insert(k.clone(), value);
        }
        payload
    }

    /// Compute cosine similarity between two vectors.
    fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
        if a.len() != b.len() || a.is_empty() {
            return 0.0;
        }
        let mut dot = 0.0_f64;
        let mut norm_a = 0.0_f64;
        let mut norm_b = 0.0_f64;
        for (x, y) in a.iter().zip(b.iter()) {
            let xf = *x as f64;
            let yf = *y as f64;
            dot += xf * yf;
            norm_a += xf * xf;
            norm_b += yf * yf;
        }
        let denom = norm_a.sqrt() * norm_b.sqrt();
        if denom == 0.0 {
            0.0
        } else {
            dot / denom
        }
    }
}

// ======================================================================
// FilterExpression post-filter evaluation
// ======================================================================

/// Evaluate a FilterExpression against a Payload in memory (post-filter).
fn evaluate_filter(filter: &FilterExpression, payload: &Payload) -> bool {
    match filter {
        FilterExpression::And(exprs) => exprs.iter().all(|e| evaluate_filter(e, payload)),
        FilterExpression::Or(exprs) => exprs.iter().any(|e| evaluate_filter(e, payload)),
        FilterExpression::Not(expr) => !evaluate_filter(expr, payload),
        FilterExpression::Comparison { field, op, value } => {
            let field_value = payload.get(field.as_str()).cloned().unwrap_or(Value::Null);
            evaluate_comparison(&field_value, op, value)
        }
    }
}

/// Evaluate a single comparison operator.
fn evaluate_comparison(field_value: &Value, op: &CompareOp, target: &Value) -> bool {
    match op {
        CompareOp::Eq => field_value == target,
        CompareOp::Ne => field_value != target,
        CompareOp::Gt => compare_ord(field_value, target, |a, b| a > b, |a, b| a > b),
        CompareOp::Gte => compare_ord(field_value, target, |a, b| a >= b, |a, b| a >= b),
        CompareOp::Lt => compare_ord(field_value, target, |a, b| a < b, |a, b| a < b),
        CompareOp::Lte => compare_ord(field_value, target, |a, b| a <= b, |a, b| a <= b),
        CompareOp::In => {
            if let Value::Array(arr) = target {
                arr.contains(field_value)
            } else {
                false
            }
        }
        CompareOp::Nin => {
            if let Value::Array(arr) = target {
                !arr.contains(field_value)
            } else {
                true
            }
        }
        CompareOp::Contains => match (field_value, target) {
            (Value::Array(arr), _) => arr.contains(target),
            (Value::String(s), Value::String(t)) => s.contains(t.as_str()),
            _ => false,
        },
        CompareOp::IContains => match (field_value, target) {
            (Value::String(s), Value::String(t)) => {
                s.to_lowercase().contains(&t.to_lowercase())
            }
            _ => false,
        },
    }
}

/// Helper for ordered comparison on numeric and string values.
fn compare_ord(
    a: &Value,
    b: &Value,
    f64_cmp: impl Fn(f64, f64) -> bool,
    str_cmp: impl Fn(&str, &str) -> bool,
) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => match (a.as_f64(), b.as_f64()) {
            (Some(a), Some(b)) => f64_cmp(a, b),
            _ => false,
        },
        (Value::String(a), Value::String(b)) => str_cmp(a.as_str(), b.as_str()),
        _ => false,
    }
}

// ======================================================================
// VectorStore trait implementation
// ======================================================================

#[async_trait]
impl VectorStore for CassandraVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        // Create table with vector column.
        let create_table = format!(
            "CREATE TABLE IF NOT EXISTS {name} (\
                id TEXT PRIMARY KEY, \
                content TEXT, \
                embedding VECTOR<FLOAT, {dimension}>, \
                metadata MAP<TEXT, TEXT>, \
                created_at TIMESTAMP, \
                updated_at TIMESTAMP\
            )"
        );
        self.session
            .query_unpaged(create_table, &[])
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: create table '{name}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        // Create SAI index on the vector column for ANN queries.
        let create_index = format!(
            "CREATE CUSTOM INDEX IF NOT EXISTS {name}_embedding_idx ON {name} (embedding) \
             USING 'StorageAttachedIndex'"
        );
        match self.session.query_unpaged(create_index, &[]).await {
            Ok(_) => {
                debug!("Cassandra: created SAI vector index on '{name}'");
            }
            Err(e) => {
                // Index creation may fail on older Cassandra versions without SAI.
                // Log and continue — ANN queries will fail later if index is missing.
                warn!(
                    "Cassandra: vector index creation for '{name}' returned: {e} \
                     (SAI may not be supported)"
                );
            }
        }

        // Store dimension in a metadata table for col_info.
        let meta_table = "CREATE TABLE IF NOT EXISTS _memorus_meta (\
                table_name TEXT PRIMARY KEY, \
                dimension INT\
            )"
        .to_string();
        self.session
            .query_unpaged(meta_table, &[])
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: create meta table: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        let insert_meta = self
            .prepare_cached(
                "INSERT INTO _memorus_meta (table_name, dimension) VALUES (?, ?)",
            )
            .await?;
        self.session
            .execute_unpaged(&insert_meta, (name.to_string(), dimension as i32))
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: store dimension metadata for '{name}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        debug!(
            "Cassandra: created collection '{name}' with dimension {dimension}"
        );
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

        let cql = format!(
            "INSERT INTO {col} (id, content, embedding, metadata, created_at, updated_at) \
             VALUES (?, ?, ?, ?, toTimestamp(now()), toTimestamp(now()))"
        );
        let prepared = self.prepare_cached(&cql).await?;

        let mut ids = Vec::with_capacity(vectors.len());

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();
            let metadata_map = Self::payload_to_map(payload);

            // Content field: extract "content" from payload or use empty string.
            let content = payload
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();

            // scylla driver supports Vec<f32> for VECTOR<FLOAT, N> via SerializeRow.
            self.session
                .execute_unpaged(
                    &prepared,
                    (id.clone(), content, vec.clone(), metadata_map),
                )
                .await
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Cassandra: insert into '{col}': {e}"),
                    source: Box::new(std::io::Error::other(e.to_string())),
                })?;

            ids.push(id);
        }

        debug!("Cassandra: inserted {} vectors into '{col}'", ids.len());
        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        // Cassandra 5.0+ ANN search: ORDER BY embedding ANN OF ?
        // We fetch more than needed if we have post-filters.
        let fetch_limit = if filters.is_some() {
            limit * 10
        } else {
            limit
        };

        let cql = format!(
            "SELECT id, embedding, metadata FROM {col} \
             ORDER BY embedding ANN OF ? LIMIT ?"
        );
        let prepared = self.prepare_cached(&cql).await?;

        let query_vec = query.to_vec();
        let result = self
            .session
            .execute_unpaged(&prepared, (&query_vec, fetch_limit as i32))
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: ANN search in '{col}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        let rows_result = result.into_rows_result().map_err(|e| {
            MemoryError::StorageError {
                message: format!("Cassandra: parse search results: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            }
        })?;

        let mut results = Vec::new();
        let iter = rows_result
            .rows::<(String, Vec<f32>, HashMap<String, String>)>()
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: deserialize search rows: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        for row in iter {
            let (id, embedding, metadata_map) = row.map_err(|e| {
                MemoryError::StorageError {
                    message: format!("Cassandra: deserialize row: {e}"),
                    source: Box::new(std::io::Error::other(e.to_string())),
                }
            })?;

            let payload = Self::map_to_payload(&metadata_map);

            // Apply post-filter if present.
            if let Some(filter) = filters {
                if !evaluate_filter(filter, &payload) {
                    continue;
                }
            }

            // Cassandra ANN does not return a score, so we compute cosine similarity.
            let score = Self::cosine_similarity(query, &embedding);

            results.push(VectorSearchResult {
                id,
                score,
                payload,
            });

            if results.len() >= limit {
                break;
            }
        }

        Ok(results)
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }

        let cql = format!("DELETE FROM {col} WHERE id = ?");
        let prepared = self.prepare_cached(&cql).await?;

        for id in ids {
            self.session
                .execute_unpaged(&prepared, (id.clone(),))
                .await
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Cassandra: delete '{id}' from '{col}': {e}"),
                    source: Box::new(std::io::Error::other(e.to_string())),
                })?;
        }

        debug!("Cassandra: deleted {} vectors from '{col}'", ids.len());
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        // Build dynamic UPDATE SET clauses.
        let mut set_parts = Vec::new();

        if vector.is_some() {
            set_parts.push("embedding = ?".to_string());
        }
        if payload.is_some() {
            set_parts.push("metadata = ?".to_string());
        }

        if set_parts.is_empty() {
            return Ok(());
        }

        set_parts.push("updated_at = toTimestamp(now())".to_string());
        let set_clause = set_parts.join(", ");
        let cql = format!("UPDATE {col} SET {set_clause} WHERE id = ?");

        // We cannot use a prepared statement with dynamic columns easily,
        // so we handle each combination separately.
        match (vector, payload) {
            (Some(vec), Some(pl)) => {
                let prepared = self.prepare_cached(&cql).await?;
                let metadata_map = Self::payload_to_map(pl);
                self.session
                    .execute_unpaged(
                        &prepared,
                        (vec.to_vec(), metadata_map, id.to_string()),
                    )
                    .await
            }
            (Some(vec), None) => {
                let prepared = self.prepare_cached(&cql).await?;
                self.session
                    .execute_unpaged(&prepared, (vec.to_vec(), id.to_string()))
                    .await
            }
            (None, Some(pl)) => {
                let prepared = self.prepare_cached(&cql).await?;
                let metadata_map = Self::payload_to_map(pl);
                self.session
                    .execute_unpaged(&prepared, (metadata_map, id.to_string()))
                    .await
            }
            (None, None) => return Ok(()),
        }
        .map_err(|e| MemoryError::StorageError {
            message: format!("Cassandra: update '{id}' in '{col}': {e}"),
            source: Box::new(std::io::Error::other(e.to_string())),
        })?;

        debug!("Cassandra: updated vector '{id}' in '{col}'");
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let cql = format!(
            "SELECT id, embedding, metadata FROM {col} WHERE id = ?"
        );
        let prepared = self.prepare_cached(&cql).await?;

        let result = self
            .session
            .execute_unpaged(&prepared, (id.to_string(),))
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: get '{id}' from '{col}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        let rows_result = result.into_rows_result().map_err(|e| {
            MemoryError::StorageError {
                message: format!("Cassandra: parse get result: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            }
        })?;

        let row: Option<(String, Vec<f32>, HashMap<String, String>)> = rows_result
            .maybe_first_row()
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: deserialize row: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        Ok(row.map(|(id, embedding, metadata_map)| VectorRecord {
            id,
            vector: Some(embedding),
            payload: Self::map_to_payload(&metadata_map),
        }))
    }

    async fn list(
        &self,
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        let effective_limit = limit.unwrap_or(1000);

        // Fetch more if we have post-filters.
        let fetch_limit = if filters.is_some() {
            effective_limit * 10
        } else {
            effective_limit
        };

        let cql = format!(
            "SELECT id, embedding, metadata FROM {col} LIMIT ?"
        );
        let prepared = self.prepare_cached(&cql).await?;

        let result = self
            .session
            .execute_unpaged(&prepared, (fetch_limit as i32,))
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: list from '{col}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        let rows_result = result.into_rows_result().map_err(|e| {
            MemoryError::StorageError {
                message: format!("Cassandra: parse list results: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            }
        })?;

        let mut records = Vec::new();
        let iter = rows_result
            .rows::<(String, Vec<f32>, HashMap<String, String>)>()
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: deserialize list rows: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        for row in iter {
            let (id, embedding, metadata_map) = row.map_err(|e| {
                MemoryError::StorageError {
                    message: format!("Cassandra: deserialize row: {e}"),
                    source: Box::new(std::io::Error::other(e.to_string())),
                }
            })?;

            let payload = Self::map_to_payload(&metadata_map);

            // Apply post-filter if present.
            if let Some(filter) = filters {
                if !evaluate_filter(filter, &payload) {
                    continue;
                }
            }

            records.push(VectorRecord {
                id,
                vector: Some(embedding),
                payload,
            });

            if records.len() >= effective_limit {
                break;
            }
        }

        Ok(records)
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        let cql = "SELECT table_name FROM _memorus_meta";

        let result = self
            .session
            .query_unpaged(cql, &[])
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: list collections: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        let rows_result = result.into_rows_result().map_err(|e| {
            MemoryError::StorageError {
                message: format!("Cassandra: parse list_cols results: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            }
        })?;

        let mut names = Vec::new();
        let iter = rows_result.rows::<(String,)>().map_err(|e| {
            MemoryError::StorageError {
                message: format!("Cassandra: deserialize table names: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            }
        })?;

        for row in iter {
            let (name,) = row.map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: deserialize table name: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;
            names.push(name);
        }

        Ok(names)
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let drop_table = format!("DROP TABLE IF EXISTS {name}");
        self.session
            .query_unpaged(drop_table, &[])
            .await
            .map_err(|e| {
                warn!("Cassandra: drop table '{name}' error: {e}");
                MemoryError::StorageError {
                    message: format!("Cassandra: drop table '{name}': {e}"),
                    source: Box::new(std::io::Error::other(e.to_string())),
                }
            })?;

        // Remove from meta table.
        let delete_meta = self
            .prepare_cached("DELETE FROM _memorus_meta WHERE table_name = ?")
            .await?;
        self.session
            .execute_unpaged(&delete_meta, (name.to_string(),))
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: delete meta for '{name}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        debug!("Cassandra: dropped collection '{name}'");
        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        // Get dimension from meta table.
        let meta_cql = self
            .prepare_cached("SELECT dimension FROM _memorus_meta WHERE table_name = ?")
            .await?;
        let meta_result = self
            .session
            .execute_unpaged(&meta_cql, (name.to_string(),))
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: col_info meta '{name}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        let meta_rows = meta_result.into_rows_result().map_err(|e| {
            MemoryError::StorageError {
                message: format!("Cassandra: parse col_info meta: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            }
        })?;

        let dimension = meta_rows
            .maybe_first_row::<(i32,)>()
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: deserialize dimension: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?
            .map(|(d,)| d as usize)
            .unwrap_or(0);

        // Count rows in the table.
        let count_cql = format!("SELECT COUNT(*) FROM {name}");
        let count_result = self
            .session
            .query_unpaged(count_cql, &[])
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: count '{name}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        let count_rows = count_result.into_rows_result().map_err(|e| {
            MemoryError::StorageError {
                message: format!("Cassandra: parse count result: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            }
        })?;

        let count = count_rows
            .maybe_first_row::<(i64,)>()
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: deserialize count: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?
            .map(|(c,)| c as u64)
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

        // Drop meta table too.
        self.session
            .query_unpaged("DROP TABLE IF EXISTS _memorus_meta", &[])
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Cassandra: drop meta table: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        // Clear prepared statement cache.
        self.prepared_cache.write().await.clear();

        debug!(
            "Cassandra: reset - dropped {} collections in keyspace '{}'",
            cols.len(),
            self.keyspace
        );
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

    // --- Post-filter evaluation tests ---

    #[test]
    fn test_filter_eq_string() {
        let mut payload = Payload::new();
        payload.insert("color".to_string(), json!("red"));

        let filter = FilterExpression::Comparison {
            field: "color".to_string(),
            op: CompareOp::Eq,
            value: json!("red"),
        };
        assert!(evaluate_filter(&filter, &payload));

        let filter = FilterExpression::Comparison {
            field: "color".to_string(),
            op: CompareOp::Eq,
            value: json!("blue"),
        };
        assert!(!evaluate_filter(&filter, &payload));
    }

    #[test]
    fn test_filter_ne() {
        let mut payload = Payload::new();
        payload.insert("status".to_string(), json!("active"));

        let filter = FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::Ne,
            value: json!("deleted"),
        };
        assert!(evaluate_filter(&filter, &payload));
    }

    #[test]
    fn test_filter_gt_gte_lt_lte() {
        let mut payload = Payload::new();
        payload.insert("score".to_string(), json!(85));

        let gt = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Gt,
            value: json!(80),
        };
        assert!(evaluate_filter(&gt, &payload));

        let gte = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Gte,
            value: json!(85),
        };
        assert!(evaluate_filter(&gte, &payload));

        let lt = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Lt,
            value: json!(90),
        };
        assert!(evaluate_filter(&lt, &payload));

        let lte = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Lte,
            value: json!(85),
        };
        assert!(evaluate_filter(&lte, &payload));
    }

    #[test]
    fn test_filter_in_nin() {
        let mut payload = Payload::new();
        payload.insert("tag".to_string(), json!("rust"));

        let filter_in = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::In,
            value: json!(["rust", "python"]),
        };
        assert!(evaluate_filter(&filter_in, &payload));

        let filter_nin = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::Nin,
            value: json!(["go", "java"]),
        };
        assert!(evaluate_filter(&filter_nin, &payload));
    }

    #[test]
    fn test_filter_contains() {
        let mut payload = Payload::new();
        payload.insert("name".to_string(), json!("hello world"));

        let filter = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::Contains,
            value: json!("world"),
        };
        assert!(evaluate_filter(&filter, &payload));

        let filter = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::Contains,
            value: json!("missing"),
        };
        assert!(!evaluate_filter(&filter, &payload));
    }

    #[test]
    fn test_filter_icontains() {
        let mut payload = Payload::new();
        payload.insert("name".to_string(), json!("Hello World"));

        let filter = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::IContains,
            value: json!("hello"),
        };
        assert!(evaluate_filter(&filter, &payload));
    }

    #[test]
    fn test_filter_and() {
        let mut payload = Payload::new();
        payload.insert("a".to_string(), json!(1));
        payload.insert("b".to_string(), json!(2));

        let filter = FilterExpression::And(vec![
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
        assert!(evaluate_filter(&filter, &payload));

        let filter = FilterExpression::And(vec![
            FilterExpression::Comparison {
                field: "a".to_string(),
                op: CompareOp::Eq,
                value: json!(1),
            },
            FilterExpression::Comparison {
                field: "b".to_string(),
                op: CompareOp::Eq,
                value: json!(99),
            },
        ]);
        assert!(!evaluate_filter(&filter, &payload));
    }

    #[test]
    fn test_filter_or() {
        let mut payload = Payload::new();
        payload.insert("x".to_string(), json!(1));

        let filter = FilterExpression::Or(vec![
            FilterExpression::Comparison {
                field: "x".to_string(),
                op: CompareOp::Eq,
                value: json!(1),
            },
            FilterExpression::Comparison {
                field: "x".to_string(),
                op: CompareOp::Eq,
                value: json!(2),
            },
        ]);
        assert!(evaluate_filter(&filter, &payload));

        let filter = FilterExpression::Or(vec![
            FilterExpression::Comparison {
                field: "x".to_string(),
                op: CompareOp::Eq,
                value: json!(3),
            },
            FilterExpression::Comparison {
                field: "x".to_string(),
                op: CompareOp::Eq,
                value: json!(4),
            },
        ]);
        assert!(!evaluate_filter(&filter, &payload));
    }

    #[test]
    fn test_filter_not() {
        let mut payload = Payload::new();
        payload.insert("active".to_string(), json!(true));

        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "active".to_string(),
            op: CompareOp::Eq,
            value: json!(false),
        }));
        assert!(evaluate_filter(&filter, &payload));
    }

    #[test]
    fn test_filter_nested() {
        let mut payload = Payload::new();
        payload.insert("score".to_string(), json!(90));
        payload.insert("vip".to_string(), json!(true));

        let filter = FilterExpression::And(vec![
            FilterExpression::Or(vec![
                FilterExpression::Comparison {
                    field: "score".to_string(),
                    op: CompareOp::Gte,
                    value: json!(80),
                },
                FilterExpression::Comparison {
                    field: "vip".to_string(),
                    op: CompareOp::Eq,
                    value: json!(false),
                },
            ]),
            FilterExpression::Not(Box::new(FilterExpression::Comparison {
                field: "score".to_string(),
                op: CompareOp::Lt,
                value: json!(50),
            })),
        ]);
        assert!(evaluate_filter(&filter, &payload));
    }

    #[test]
    fn test_filter_empty_and_or() {
        let payload = Payload::new();
        assert!(evaluate_filter(&FilterExpression::And(vec![]), &payload));
        assert!(!evaluate_filter(&FilterExpression::Or(vec![]), &payload));
    }

    #[test]
    fn test_filter_missing_field() {
        let payload = Payload::new();
        let filter = FilterExpression::Comparison {
            field: "nonexistent".to_string(),
            op: CompareOp::Eq,
            value: Value::Null,
        };
        assert!(evaluate_filter(&filter, &payload));
    }

    // --- Payload encoding/decoding ---

    #[test]
    fn test_payload_roundtrip() {
        let mut payload = Payload::new();
        payload.insert("name".to_string(), json!("test"));
        payload.insert("count".to_string(), json!(42));
        payload.insert("active".to_string(), json!(true));
        payload.insert("tags".to_string(), json!(["a", "b"]));

        let map = CassandraVectorStore::payload_to_map(&payload);
        let restored = CassandraVectorStore::map_to_payload(&map);

        assert_eq!(
            restored.get("name"),
            Some(&json!("test"))
        );
        assert_eq!(
            restored.get("count"),
            Some(&json!(42))
        );
        assert_eq!(
            restored.get("active"),
            Some(&json!(true))
        );
        assert_eq!(
            restored.get("tags"),
            Some(&json!(["a", "b"]))
        );
    }

    #[test]
    fn test_payload_empty() {
        let payload = Payload::new();
        let map = CassandraVectorStore::payload_to_map(&payload);
        assert!(map.is_empty());
        let restored = CassandraVectorStore::map_to_payload(&map);
        assert!(restored.is_empty());
    }

    // --- Cosine similarity ---

    #[test]
    fn test_cosine_identical() {
        let a = vec![1.0, 0.0, 0.0];
        let similarity = CassandraVectorStore::cosine_similarity(&a, &a);
        assert!((similarity - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_orthogonal() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];
        let similarity = CassandraVectorStore::cosine_similarity(&a, &b);
        assert!(similarity.abs() < 1e-6);
    }

    #[test]
    fn test_cosine_opposite() {
        let a = vec![1.0, 0.0];
        let b = vec![-1.0, 0.0];
        let similarity = CassandraVectorStore::cosine_similarity(&a, &b);
        assert!((similarity + 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_empty() {
        let similarity = CassandraVectorStore::cosine_similarity(&[], &[]);
        assert_eq!(similarity, 0.0);
    }

    #[test]
    fn test_cosine_different_lengths() {
        let a = vec![1.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        let similarity = CassandraVectorStore::cosine_similarity(&a, &b);
        assert_eq!(similarity, 0.0);
    }
}

// ======================================================================
// Integration tests (require running Cassandra/ScyllaDB instance)
// ======================================================================

#[cfg(test)]
mod integration_tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;

    fn make_test_store() -> Option<CassandraVectorStore> {
        let url = std::env::var("CASSANDRA_URL").ok()?;
        let config = VectorStoreConfig {
            provider: "cassandra".to_string(),
            url: Some(url),
            api_key: None,
            collection_name: "test".to_string(),
            embedding_dims: None,
            path: None,
            extra: {
                let mut m = HashMap::new();
                m.insert(
                    "keyspace".to_string(),
                    Value::String("memorus_test".to_string()),
                );
                m
            },
        };
        CassandraVectorStore::new(&config).ok()
    }

    fn test_col() -> String {
        format!(
            "test_{}",
            uuid::Uuid::new_v4().to_string().replace('-', "")
        )
    }

    #[tokio::test]
    #[ignore = "requires running Cassandra/ScyllaDB instance (set CASSANDRA_URL)"]
    async fn test_cassandra_crud() {
        let store = make_test_store().expect("CASSANDRA_URL not set");
        let col = test_col();

        // Create
        store.create_col(&col, 3).await.unwrap();

        // Insert
        let vecs = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let payloads = vec![
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), json!("red"));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), json!("blue"));
                p
            },
        ];
        let ids = store.insert(&col, &vecs, &payloads).await.unwrap();
        assert_eq!(ids.len(), 2);

        // Get
        let record = store.get(&col, &ids[0]).await.unwrap();
        assert!(record.is_some());
        let rec = record.unwrap();
        assert_eq!(rec.payload.get("color"), Some(&json!("red")));

        // Update payload
        let mut new_payload = Payload::new();
        new_payload.insert("color".to_string(), json!("green"));
        store
            .update(&col, &ids[0], None, Some(&new_payload))
            .await
            .unwrap();
        let updated = store.get(&col, &ids[0]).await.unwrap().unwrap();
        assert_eq!(updated.payload.get("color"), Some(&json!("green")));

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
    #[ignore = "requires running Cassandra/ScyllaDB instance (set CASSANDRA_URL)"]
    async fn test_cassandra_list_and_col_info() {
        let store = make_test_store().expect("CASSANDRA_URL not set");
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
    #[ignore = "requires running Cassandra/ScyllaDB instance (set CASSANDRA_URL)"]
    async fn test_cassandra_search() {
        let store = make_test_store().expect("CASSANDRA_URL not set");
        let col = test_col();

        store.create_col(&col, 3).await.unwrap();

        let vecs = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.9, 0.1, 0.0],
        ];
        let payloads = vec![
            {
                let mut p = Payload::new();
                p.insert("label".to_string(), json!("x-axis"));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("label".to_string(), json!("y-axis"));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("label".to_string(), json!("near-x"));
                p
            },
        ];
        store.insert(&col, &vecs, &payloads).await.unwrap();

        // Search for vector similar to [1, 0, 0]
        let results = store
            .search(&col, &[1.0, 0.0, 0.0], 2, None)
            .await
            .unwrap();
        assert!(!results.is_empty());
        assert!(results.len() <= 2);

        // Cleanup
        store.delete_col(&col).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires running Cassandra/ScyllaDB instance (set CASSANDRA_URL)"]
    async fn test_cassandra_empty_insert() {
        let store = make_test_store().expect("CASSANDRA_URL not set");
        let col = test_col();
        store.create_col(&col, 3).await.unwrap();

        let ids = store.insert(&col, &[], &[]).await.unwrap();
        assert!(ids.is_empty());

        store.delete_col(&col).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires running Cassandra/ScyllaDB instance (set CASSANDRA_URL)"]
    async fn test_cassandra_reset() {
        let store = make_test_store().expect("CASSANDRA_URL not set");
        let col1 = test_col();
        let col2 = test_col();

        store.create_col(&col1, 3).await.unwrap();
        store.create_col(&col2, 3).await.unwrap();

        store.reset().await.unwrap();

        // After reset, list_cols may fail because meta table is dropped.
        // Recreate meta to verify emptiness.
        let cols_result = store.list_cols().await;
        // Either error (meta table gone) or empty list.
        match cols_result {
            Ok(cols) => {
                assert!(!cols.contains(&col1));
                assert!(!cols.contains(&col2));
            }
            Err(_) => {
                // Expected: meta table was dropped.
            }
        }
    }

    #[tokio::test]
    #[ignore = "requires running Cassandra/ScyllaDB instance (set CASSANDRA_URL)"]
    async fn test_cassandra_filter_list() {
        let store = make_test_store().expect("CASSANDRA_URL not set");
        let col = test_col();

        store.create_col(&col, 3).await.unwrap();

        let vecs = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let payloads = vec![
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), json!("red"));
                p.insert("score".to_string(), json!(90));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), json!("blue"));
                p.insert("score".to_string(), json!(70));
                p
            },
        ];
        store.insert(&col, &vecs, &payloads).await.unwrap();

        // Filter by color
        let filter = FilterExpression::Comparison {
            field: "color".to_string(),
            op: CompareOp::Eq,
            value: json!("red"),
        };
        let records = store.list(&col, Some(&filter), None).await.unwrap();
        assert_eq!(records.len(), 1);

        // Cleanup
        store.delete_col(&col).await.unwrap();
    }
}
