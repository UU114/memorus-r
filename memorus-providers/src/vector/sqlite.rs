//! SQLite-based VectorStore implementation using brute-force cosine similarity.

use async_trait::async_trait;
use r2d2::Pool;
use r2d2_sqlite::SqliteConnectionManager;
use rusqlite::params;
use rusqlite::OptionalExtension;
use serde_json::Value;

use memorus_core::config::VectorStoreConfig;
use memorus_core::error::{MemoryError, Result};
use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::traits::vector_store::{
    CollectionInfo, Payload, VectorRecord, VectorSearchResult, VectorStore,
};

/// SQLite-backed vector store with brute-force cosine similarity search.
pub struct SqliteVectorStore {
    pool: Pool<SqliteConnectionManager>,
}

impl SqliteVectorStore {
    /// Create a new SqliteVectorStore from the given config.
    /// Uses `config.path` for the database file, or `:memory:` if unset.
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let db_path = config
            .path
            .clone()
            .unwrap_or_else(|| ":memory:".to_string());

        let manager = SqliteConnectionManager::file(&db_path);
        let pool = Pool::builder()
            .max_size(4)
            .build(manager)
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to create SQLite pool: {e}"),
                source: Box::new(e),
            })?;

        // Initialize schema version table
        let conn = pool.get().map_err(|e| MemoryError::StorageError {
            message: format!("Failed to get connection: {e}"),
            source: Box::new(e),
        })?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS _memorus_schema (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            INSERT OR IGNORE INTO _memorus_schema (key, value) VALUES ('version', '1');",
        )
        .map_err(|e| MemoryError::StorageError {
            message: format!("Failed to initialize schema: {e}"),
            source: Box::new(e),
        })?;

        Ok(Self { pool })
    }

    /// Get the sanitized table name for a collection.
    fn table_name(col: &str) -> String {
        let sanitized: String = col
            .chars()
            .map(|c| if c.is_alphanumeric() || c == '_' { c } else { '_' })
            .collect();
        format!("vec_{sanitized}")
    }
}

/// Serialize f32 vector to little-endian bytes.
fn vector_to_blob(vec: &[f32]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

/// Deserialize little-endian bytes to f32 vector.
fn blob_to_vector(blob: &[u8]) -> Vec<f32> {
    blob.chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Compute cosine similarity between two vectors.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let x = *x as f64;
        let y = *y as f64;
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

/// Convert a FilterExpression into a SQL WHERE clause with parameters.
/// The field references are translated to json_extract(payload, '$.field').
fn filter_to_sql(filter: &FilterExpression) -> (String, Vec<Value>) {
    match filter {
        FilterExpression::And(exprs) => {
            if exprs.is_empty() {
                return ("1=1".to_string(), vec![]);
            }
            let mut clauses = Vec::new();
            let mut all_params = Vec::new();
            for expr in exprs {
                let (clause, params) = filter_to_sql(expr);
                clauses.push(clause);
                all_params.extend(params);
            }
            (format!("({})", clauses.join(" AND ")), all_params)
        }
        FilterExpression::Or(exprs) => {
            if exprs.is_empty() {
                return ("1=0".to_string(), vec![]);
            }
            let mut clauses = Vec::new();
            let mut all_params = Vec::new();
            for expr in exprs {
                let (clause, params) = filter_to_sql(expr);
                clauses.push(clause);
                all_params.extend(params);
            }
            (format!("({})", clauses.join(" OR ")), all_params)
        }
        FilterExpression::Not(expr) => {
            let (clause, params) = filter_to_sql(expr);
            (format!("NOT ({clause})"), params)
        }
        FilterExpression::Comparison { field, op, value } => {
            // Defense-in-depth against SQL injection: the field name is interpolated
            // into the query string (only op/value are parameterized), so neutralize
            // any characters that could break out of the '$.<field>' path literal.
            let safe_field = FilterExpression::sanitize_field_name(field);
            let json_path = format!("json_extract(payload, '$.{safe_field}')");
            comparison_to_sql(&json_path, op, value)
        }
    }
}

/// Convert a single comparison operation to SQL.
fn comparison_to_sql(json_path: &str, op: &CompareOp, value: &Value) -> (String, Vec<Value>) {
    match op {
        CompareOp::Eq => (format!("{json_path} = ?"), vec![value.clone()]),
        CompareOp::Ne => (format!("{json_path} != ?"), vec![value.clone()]),
        CompareOp::Gt => (format!("{json_path} > ?"), vec![value.clone()]),
        CompareOp::Gte => (format!("{json_path} >= ?"), vec![value.clone()]),
        CompareOp::Lt => (format!("{json_path} < ?"), vec![value.clone()]),
        CompareOp::Lte => (format!("{json_path} <= ?"), vec![value.clone()]),
        CompareOp::In => {
            if let Value::Array(arr) = value {
                if arr.is_empty() {
                    return ("1=0".to_string(), vec![]);
                }
                let placeholders: Vec<&str> = arr.iter().map(|_| "?").collect();
                (
                    format!("{json_path} IN ({})", placeholders.join(", ")),
                    arr.clone(),
                )
            } else {
                ("1=0".to_string(), vec![])
            }
        }
        CompareOp::Nin => {
            if let Value::Array(arr) = value {
                if arr.is_empty() {
                    return ("1=1".to_string(), vec![]);
                }
                let placeholders: Vec<&str> = arr.iter().map(|_| "?").collect();
                (
                    format!("{json_path} NOT IN ({})", placeholders.join(", ")),
                    arr.clone(),
                )
            } else {
                ("1=1".to_string(), vec![])
            }
        }
        CompareOp::Contains => {
            if let Value::String(s) = value {
                (
                    format!("{json_path} LIKE ?"),
                    vec![Value::String(format!("%{s}%"))],
                )
            } else {
                ("1=0".to_string(), vec![])
            }
        }
        CompareOp::IContains => {
            if let Value::String(s) = value {
                (
                    format!("{json_path} LIKE ? COLLATE NOCASE"),
                    vec![Value::String(format!("%{s}%"))],
                )
            } else {
                ("1=0".to_string(), vec![])
            }
        }
    }
}

/// Bind a serde_json::Value to a rusqlite parameter index.
fn bind_value(
    stmt: &mut rusqlite::Statement<'_>,
    idx: usize,
    value: &Value,
) -> std::result::Result<(), rusqlite::Error> {
    match value {
        Value::Null => stmt.raw_bind_parameter(idx, rusqlite::types::Null)?,
        Value::Bool(b) => stmt.raw_bind_parameter(idx, *b)?,
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                stmt.raw_bind_parameter(idx, i)?;
            } else if let Some(f) = n.as_f64() {
                stmt.raw_bind_parameter(idx, f)?;
            }
        }
        Value::String(s) => stmt.raw_bind_parameter(idx, s.as_str())?,
        Value::Array(_) | Value::Object(_) => {
            let s = serde_json::to_string(value).unwrap_or_default();
            stmt.raw_bind_parameter(idx, s.as_str())?;
        }
    }
    Ok(())
}

#[async_trait]
impl VectorStore for SqliteVectorStore {
    async fn create_col(&self, name: &str, _dimension: usize) -> Result<()> {
        let pool = self.pool.clone();
        let table = Self::table_name(name);
        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get connection: {e}"),
                source: Box::new(e),
            })?;
            conn.execute_batch(&format!(
                "CREATE TABLE IF NOT EXISTS [{table}] (
                    id TEXT PRIMARY KEY,
                    vector BLOB,
                    payload TEXT NOT NULL DEFAULT '{{}}',
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                )"
            ))
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to create collection table: {e}"),
                source: Box::new(e),
            })?;
            Ok(())
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            message: format!("Task join error: {e}"),
            source: Box::new(e),
        })?
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let pool = self.pool.clone();
        let table = Self::table_name(col);
        let vectors: Vec<Vec<f32>> = vectors.to_vec();
        let payloads: Vec<Payload> = payloads.to_vec();

        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get connection: {e}"),
                source: Box::new(e),
            })?;
            let mut ids = Vec::with_capacity(vectors.len());
            for (vec, payload) in vectors.iter().zip(payloads.iter()) {
                let id = uuid::Uuid::new_v4().to_string();
                let blob = vector_to_blob(vec);
                let payload_json = serde_json::to_string(payload)?;
                conn.execute(
                    &format!(
                        "INSERT INTO [{table}] (id, vector, payload) VALUES (?1, ?2, ?3)"
                    ),
                    params![id, blob, payload_json],
                )
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to insert record: {e}"),
                    source: Box::new(e),
                })?;
                ids.push(id);
            }
            Ok(ids)
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            message: format!("Task join error: {e}"),
            source: Box::new(e),
        })?
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let pool = self.pool.clone();
        let table = Self::table_name(col);
        let query_vec = query.to_vec();
        let filter_owned = filters.cloned();

        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get connection: {e}"),
                source: Box::new(e),
            })?;

            // Build SQL with optional filter
            let (where_clause, filter_params) = if let Some(ref f) = filter_owned {
                let (clause, params) = filter_to_sql(f);
                (format!(" WHERE {clause}"), params)
            } else {
                (String::new(), vec![])
            };

            let sql =
                format!("SELECT id, vector, payload FROM [{table}]{where_clause}");
            let mut stmt = conn.prepare(&sql).map_err(|e| MemoryError::StorageError {
                message: format!("Failed to prepare search query: {e}"),
                source: Box::new(e),
            })?;

            // Bind filter parameters
            for (i, val) in filter_params.iter().enumerate() {
                bind_value(&mut stmt, i + 1, val).map_err(|e| {
                    MemoryError::StorageError {
                        message: format!("Failed to bind parameter: {e}"),
                        source: Box::new(e),
                    }
                })?;
            }

            let rows = stmt
                .raw_query()
                .mapped(|row| {
                    let id: String = row.get(0)?;
                    let blob: Vec<u8> = row.get(1)?;
                    let payload_str: String = row.get(2)?;
                    Ok((id, blob, payload_str))
                })
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to read rows: {e}"),
                    source: Box::new(e),
                })?;

            // Compute cosine similarity and rank
            let mut scored: Vec<VectorSearchResult> = rows
                .into_iter()
                .map(|(id, blob, payload_str)| {
                    let vec = blob_to_vector(&blob);
                    let score = cosine_similarity(&query_vec, &vec);
                    let payload: Payload =
                        serde_json::from_str(&payload_str).unwrap_or_default();
                    VectorSearchResult {
                        id,
                        score,
                        payload,
                    }
                })
                .collect();

            scored.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            scored.truncate(limit);
            Ok(scored)
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            message: format!("Task join error: {e}"),
            source: Box::new(e),
        })?
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let pool = self.pool.clone();
        let table = Self::table_name(col);
        let ids = ids.to_vec();

        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get connection: {e}"),
                source: Box::new(e),
            })?;
            let placeholders: Vec<String> = ids.iter().enumerate().map(|(i, _)| format!("?{}", i + 1)).collect();
            let sql = format!(
                "DELETE FROM [{table}] WHERE id IN ({})",
                placeholders.join(", ")
            );
            let mut stmt = conn.prepare(&sql).map_err(|e| MemoryError::StorageError {
                message: format!("Failed to prepare delete: {e}"),
                source: Box::new(e),
            })?;
            for (i, id) in ids.iter().enumerate() {
                stmt.raw_bind_parameter(i + 1, id.as_str())
                    .map_err(|e| MemoryError::StorageError {
                        message: format!("Failed to bind parameter: {e}"),
                        source: Box::new(e),
                    })?;
            }
            stmt.raw_execute().map_err(|e| MemoryError::StorageError {
                message: format!("Failed to execute delete: {e}"),
                source: Box::new(e),
            })?;
            Ok(())
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            message: format!("Task join error: {e}"),
            source: Box::new(e),
        })?
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        let pool = self.pool.clone();
        let table = Self::table_name(col);
        let id = id.to_string();
        let vector = vector.map(|v| v.to_vec());
        let payload = payload.cloned();

        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get connection: {e}"),
                source: Box::new(e),
            })?;

            if let Some(ref vec) = vector {
                let blob = vector_to_blob(vec);
                conn.execute(
                    &format!(
                        "UPDATE [{table}] SET vector = ?1, updated_at = datetime('now') WHERE id = ?2"
                    ),
                    params![blob, id],
                )
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to update vector: {e}"),
                    source: Box::new(e),
                })?;
            }

            if let Some(ref pl) = payload {
                let payload_json = serde_json::to_string(pl)?;
                conn.execute(
                    &format!(
                        "UPDATE [{table}] SET payload = ?1, updated_at = datetime('now') WHERE id = ?2"
                    ),
                    params![payload_json, id],
                )
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to update payload: {e}"),
                    source: Box::new(e),
                })?;
            }

            Ok(())
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            message: format!("Task join error: {e}"),
            source: Box::new(e),
        })?
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let pool = self.pool.clone();
        let table = Self::table_name(col);
        let id = id.to_string();

        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get connection: {e}"),
                source: Box::new(e),
            })?;
            let mut stmt = conn
                .prepare(&format!(
                    "SELECT id, vector, payload FROM [{table}] WHERE id = ?1"
                ))
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to prepare get query: {e}"),
                    source: Box::new(e),
                })?;

            let result = stmt
                .query_row(params![id], |row| {
                    let id: String = row.get(0)?;
                    let blob: Vec<u8> = row.get(1)?;
                    let payload_str: String = row.get(2)?;
                    Ok((id, blob, payload_str))
                })
                .optional()
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to get record: {e}"),
                    source: Box::new(e),
                })?;

            match result {
                Some((id, blob, payload_str)) => {
                    let vector = blob_to_vector(&blob);
                    let payload: Payload =
                        serde_json::from_str(&payload_str).unwrap_or_default();
                    Ok(Some(VectorRecord {
                        id,
                        vector: Some(vector),
                        payload,
                    }))
                }
                None => Ok(None),
            }
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            message: format!("Task join error: {e}"),
            source: Box::new(e),
        })?
    }

    async fn list(
        &self,
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        let pool = self.pool.clone();
        let table = Self::table_name(col);
        let filter_owned = filters.cloned();
        let limit = limit.unwrap_or(usize::MAX);

        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get connection: {e}"),
                source: Box::new(e),
            })?;

            let (where_clause, filter_params) = if let Some(ref f) = filter_owned {
                let (clause, params) = filter_to_sql(f);
                (format!(" WHERE {clause}"), params)
            } else {
                (String::new(), vec![])
            };

            let sql = format!(
                "SELECT id, vector, payload FROM [{table}]{where_clause} LIMIT ?{}",
                filter_params.len() + 1
            );
            let mut stmt = conn.prepare(&sql).map_err(|e| MemoryError::StorageError {
                message: format!("Failed to prepare list query: {e}"),
                source: Box::new(e),
            })?;

            for (i, val) in filter_params.iter().enumerate() {
                bind_value(&mut stmt, i + 1, val).map_err(|e| {
                    MemoryError::StorageError {
                        message: format!("Failed to bind parameter: {e}"),
                        source: Box::new(e),
                    }
                })?;
            }
            // Bind limit
            stmt.raw_bind_parameter(filter_params.len() + 1, limit as i64)
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to bind limit: {e}"),
                    source: Box::new(e),
                })?;

            let rows = stmt
                .raw_query()
                .mapped(|row| {
                    let id: String = row.get(0)?;
                    let blob: Vec<u8> = row.get(1)?;
                    let payload_str: String = row.get(2)?;
                    Ok((id, blob, payload_str))
                })
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to read rows: {e}"),
                    source: Box::new(e),
                })?;

            let records = rows
                .into_iter()
                .map(|(id, blob, payload_str)| {
                    let vector = blob_to_vector(&blob);
                    let payload: Payload =
                        serde_json::from_str(&payload_str).unwrap_or_default();
                    VectorRecord {
                        id,
                        vector: Some(vector),
                        payload,
                    }
                })
                .collect();

            Ok(records)
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            message: format!("Task join error: {e}"),
            source: Box::new(e),
        })?
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        let pool = self.pool.clone();

        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get connection: {e}"),
                source: Box::new(e),
            })?;
            let mut stmt = conn
                .prepare(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'vec_%'",
                )
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to list collections: {e}"),
                    source: Box::new(e),
                })?;
            let names: Vec<String> = stmt
                .query_map([], |row| row.get::<_, String>(0))
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to query collections: {e}"),
                    source: Box::new(e),
                })?
                .filter_map(|r| r.ok())
                .map(|name| name.strip_prefix("vec_").unwrap_or(&name).to_string())
                .collect();
            Ok(names)
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            message: format!("Task join error: {e}"),
            source: Box::new(e),
        })?
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let pool = self.pool.clone();
        let table = Self::table_name(name);

        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get connection: {e}"),
                source: Box::new(e),
            })?;
            conn.execute_batch(&format!("DROP TABLE IF EXISTS [{table}]"))
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to drop collection: {e}"),
                    source: Box::new(e),
                })?;
            Ok(())
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            message: format!("Task join error: {e}"),
            source: Box::new(e),
        })?
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let pool = self.pool.clone();
        let table = Self::table_name(name);
        let col_name = name.to_string();

        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get connection: {e}"),
                source: Box::new(e),
            })?;

            // Check table exists
            let exists: bool = conn
                .prepare(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?1",
                )
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to check table: {e}"),
                    source: Box::new(e),
                })?
                .query_row(params![table], |row| row.get::<_, i64>(0))
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to check table: {e}"),
                    source: Box::new(e),
                })?
                > 0;

            if !exists {
                return Err(MemoryError::NotFound { id: col_name });
            }

            let count: u64 = conn
                .prepare(&format!("SELECT COUNT(*) FROM [{table}]"))
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to count: {e}"),
                    source: Box::new(e),
                })?
                .query_row([], |row| row.get::<_, i64>(0))
                .map(|c| c as u64)
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to count: {e}"),
                    source: Box::new(e),
                })?;

            // Get dimension from first record
            let dimension: usize = conn
                .prepare(&format!(
                    "SELECT vector FROM [{table}] LIMIT 1"
                ))
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to get dimension: {e}"),
                    source: Box::new(e),
                })?
                .query_row([], |row| {
                    let blob: Vec<u8> = row.get(0)?;
                    Ok(blob.len() / 4)
                })
                .unwrap_or(0);

            Ok(CollectionInfo {
                name: col_name,
                dimension,
                count,
            })
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            message: format!("Task join error: {e}"),
            source: Box::new(e),
        })?
    }

    async fn reset(&self) -> Result<()> {
        let pool = self.pool.clone();

        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get connection: {e}"),
                source: Box::new(e),
            })?;
            let mut stmt = conn
                .prepare(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'vec_%'",
                )
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to list tables for reset: {e}"),
                    source: Box::new(e),
                })?;
            let tables: Vec<String> = stmt
                .query_map([], |row| row.get::<_, String>(0))
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to query tables: {e}"),
                    source: Box::new(e),
                })?
                .filter_map(|r| r.ok())
                .collect();
            drop(stmt);

            for table in tables {
                conn.execute_batch(&format!("DROP TABLE IF EXISTS [{table}]"))
                    .map_err(|e| MemoryError::StorageError {
                        message: format!("Failed to drop table {table}: {e}"),
                        source: Box::new(e),
                    })?;
            }
            Ok(())
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            message: format!("Task join error: {e}"),
            source: Box::new(e),
        })?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use memorus_core::config::VectorStoreConfig;
    use std::collections::HashMap;

    fn make_test_config(path: &str) -> VectorStoreConfig {
        VectorStoreConfig {
            provider: "sqlite".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: None,
            path: Some(path.to_string()),
            embedding_dims: None,
            extra: HashMap::new(),
        }
    }

    fn make_memory_config() -> VectorStoreConfig {
        VectorStoreConfig {
            provider: "sqlite".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: HashMap::new(),
        }
    }

    #[tokio::test]
    async fn test_create_col() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        store.create_col("testcol", 3).await.unwrap();

        let cols = store.list_cols().await.unwrap();
        assert!(cols.contains(&"testcol".to_string()));
    }

    #[tokio::test]
    async fn test_insert_and_get() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        store.create_col("testcol", 3).await.unwrap();

        let mut payload = Payload::new();
        payload.insert("key".to_string(), Value::String("value".to_string()));
        let ids = store
            .insert("testcol", &[vec![1.0, 2.0, 3.0]], &[payload.clone()])
            .await
            .unwrap();
        assert_eq!(ids.len(), 1);

        let record = store.get("testcol", &ids[0]).await.unwrap().unwrap();
        assert_eq!(record.id, ids[0]);
        assert_eq!(record.vector.as_ref().unwrap(), &vec![1.0, 2.0, 3.0]);
        assert_eq!(record.payload.get("key").unwrap(), "value");
    }

    #[tokio::test]
    async fn test_search_cosine_similarity() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        store.create_col("testcol", 3).await.unwrap();

        // Insert vectors: one aligned with query, one orthogonal, one opposite
        let vecs = vec![
            vec![1.0, 0.0, 0.0], // aligned
            vec![0.0, 1.0, 0.0], // orthogonal
            vec![-1.0, 0.0, 0.0], // opposite
        ];
        let payloads = vec![
            {
                let mut p = Payload::new();
                p.insert("label".to_string(), Value::String("aligned".to_string()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert(
                    "label".to_string(),
                    Value::String("orthogonal".to_string()),
                );
                p
            },
            {
                let mut p = Payload::new();
                p.insert("label".to_string(), Value::String("opposite".to_string()));
                p
            },
        ];

        store
            .insert("testcol", &vecs, &payloads)
            .await
            .unwrap();

        let results = store
            .search("testcol", &[1.0, 0.0, 0.0], 3, None)
            .await
            .unwrap();

        assert_eq!(results.len(), 3);
        // Best match should be "aligned" with score ~1.0
        assert_eq!(
            results[0].payload.get("label").unwrap(),
            &Value::String("aligned".to_string())
        );
        assert!((results[0].score - 1.0).abs() < 1e-6);
        // Second should be "orthogonal" with score ~0.0
        assert_eq!(
            results[1].payload.get("label").unwrap(),
            &Value::String("orthogonal".to_string())
        );
        assert!(results[1].score.abs() < 1e-6);
        // Last should be "opposite" with score ~-1.0
        assert_eq!(
            results[2].payload.get("label").unwrap(),
            &Value::String("opposite".to_string())
        );
        assert!((results[2].score + 1.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn test_delete() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        store.create_col("testcol", 2).await.unwrap();

        let ids = store
            .insert("testcol", &[vec![1.0, 0.0], vec![0.0, 1.0]], &[Payload::new(), Payload::new()])
            .await
            .unwrap();
        assert_eq!(ids.len(), 2);

        store.delete("testcol", &[ids[0].clone()]).await.unwrap();

        let deleted = store.get("testcol", &ids[0]).await.unwrap();
        assert!(deleted.is_none());

        let remaining = store.get("testcol", &ids[1]).await.unwrap();
        assert!(remaining.is_some());
    }

    #[tokio::test]
    async fn test_update_vector_and_payload() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        store.create_col("testcol", 2).await.unwrap();

        let mut payload = Payload::new();
        payload.insert("key".to_string(), Value::String("old".to_string()));
        let ids = store
            .insert("testcol", &[vec![1.0, 0.0]], &[payload])
            .await
            .unwrap();

        // Update vector
        store
            .update("testcol", &ids[0], Some(&[0.0, 1.0]), None)
            .await
            .unwrap();
        let record = store.get("testcol", &ids[0]).await.unwrap().unwrap();
        assert_eq!(record.vector.as_ref().unwrap(), &vec![0.0, 1.0]);

        // Update payload
        let mut new_payload = Payload::new();
        new_payload.insert("key".to_string(), Value::String("new".to_string()));
        store
            .update("testcol", &ids[0], None, Some(&new_payload))
            .await
            .unwrap();
        let record = store.get("testcol", &ids[0]).await.unwrap().unwrap();
        assert_eq!(
            record.payload.get("key").unwrap(),
            &Value::String("new".to_string())
        );
    }

    #[tokio::test]
    async fn test_list_with_filters() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        store.create_col("testcol", 2).await.unwrap();

        let payloads: Vec<Payload> = (0..5)
            .map(|i| {
                let mut p = Payload::new();
                p.insert("index".to_string(), Value::Number(i.into()));
                p.insert(
                    "category".to_string(),
                    Value::String(if i % 2 == 0 { "even" } else { "odd" }.to_string()),
                );
                p
            })
            .collect();
        let vecs: Vec<Vec<f32>> = (0..5).map(|i| vec![i as f32, 0.0]).collect();

        store
            .insert("testcol", &vecs, &payloads)
            .await
            .unwrap();

        // List all
        let all = store.list("testcol", None, None).await.unwrap();
        assert_eq!(all.len(), 5);

        // List with limit
        let limited = store.list("testcol", None, Some(2)).await.unwrap();
        assert_eq!(limited.len(), 2);

        // List with filter: category == "even"
        let filter = FilterExpression::Comparison {
            field: "category".to_string(),
            op: CompareOp::Eq,
            value: Value::String("even".to_string()),
        };
        let evens = store.list("testcol", Some(&filter), None).await.unwrap();
        assert_eq!(evens.len(), 3); // indices 0, 2, 4
    }

    #[tokio::test]
    async fn test_list_cols() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        store.create_col("alpha", 3).await.unwrap();
        store.create_col("beta", 3).await.unwrap();

        let mut cols = store.list_cols().await.unwrap();
        cols.sort();
        assert_eq!(cols, vec!["alpha".to_string(), "beta".to_string()]);
    }

    #[tokio::test]
    async fn test_delete_col() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        store.create_col("to_delete", 3).await.unwrap();
        store.create_col("to_keep", 3).await.unwrap();

        let cols = store.list_cols().await.unwrap();
        assert_eq!(cols.len(), 2);

        store.delete_col("to_delete").await.unwrap();

        let cols = store.list_cols().await.unwrap();
        assert_eq!(cols.len(), 1);
        assert!(cols.contains(&"to_keep".to_string()));
    }

    #[tokio::test]
    async fn test_col_info() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        store.create_col("infocol", 3).await.unwrap();
        store
            .insert(
                "infocol",
                &[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]],
                &[Payload::new(), Payload::new()],
            )
            .await
            .unwrap();

        let info = store.col_info("infocol").await.unwrap();
        assert_eq!(info.name, "infocol");
        assert_eq!(info.dimension, 3);
        assert_eq!(info.count, 2);
    }

    #[tokio::test]
    async fn test_col_info_not_found() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        let result = store.col_info("nonexistent").await;
        assert!(matches!(result, Err(MemoryError::NotFound { .. })));
    }

    #[tokio::test]
    async fn test_reset() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        store.create_col("col1", 3).await.unwrap();
        store.create_col("col2", 3).await.unwrap();

        let cols = store.list_cols().await.unwrap();
        assert_eq!(cols.len(), 2);

        store.reset().await.unwrap();

        let cols = store.list_cols().await.unwrap();
        assert!(cols.is_empty());
    }

    #[tokio::test]
    async fn test_filter_and_or_not() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        store.create_col("filtercol", 2).await.unwrap();

        let payloads: Vec<Payload> = vec![
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), Value::String("red".to_string()));
                p.insert("size".to_string(), Value::Number(10.into()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), Value::String("blue".to_string()));
                p.insert("size".to_string(), Value::Number(20.into()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), Value::String("red".to_string()));
                p.insert("size".to_string(), Value::Number(30.into()));
                p
            },
        ];
        let vecs: Vec<Vec<f32>> = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
        store
            .insert("filtercol", &vecs, &payloads)
            .await
            .unwrap();

        // AND: color=red AND size>15
        let filter = FilterExpression::And(vec![
            FilterExpression::Comparison {
                field: "color".to_string(),
                op: CompareOp::Eq,
                value: Value::String("red".to_string()),
            },
            FilterExpression::Comparison {
                field: "size".to_string(),
                op: CompareOp::Gt,
                value: Value::Number(15.into()),
            },
        ]);
        let results = store.list("filtercol", Some(&filter), None).await.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].payload.get("size").unwrap(),
            &Value::Number(30.into())
        );

        // OR: color=blue OR size=10
        let filter = FilterExpression::Or(vec![
            FilterExpression::Comparison {
                field: "color".to_string(),
                op: CompareOp::Eq,
                value: Value::String("blue".to_string()),
            },
            FilterExpression::Comparison {
                field: "size".to_string(),
                op: CompareOp::Eq,
                value: Value::Number(10.into()),
            },
        ]);
        let results = store.list("filtercol", Some(&filter), None).await.unwrap();
        assert_eq!(results.len(), 2);

        // NOT: NOT color=red
        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "color".to_string(),
            op: CompareOp::Eq,
            value: Value::String("red".to_string()),
        }));
        let results = store.list("filtercol", Some(&filter), None).await.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].payload.get("color").unwrap(),
            &Value::String("blue".to_string())
        );
    }

    #[tokio::test]
    async fn test_filter_comparison_ops() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        store.create_col("opcol", 2).await.unwrap();

        let payloads: Vec<Payload> = vec![
            {
                let mut p = Payload::new();
                p.insert("score".to_string(), Value::Number(10.into()));
                p.insert("name".to_string(), Value::String("Alice".to_string()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("score".to_string(), Value::Number(20.into()));
                p.insert("name".to_string(), Value::String("Bob".to_string()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("score".to_string(), Value::Number(30.into()));
                p.insert("name".to_string(), Value::String("Charlie".to_string()));
                p
            },
        ];
        let vecs: Vec<Vec<f32>> = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
        store.insert("opcol", &vecs, &payloads).await.unwrap();

        // Eq
        let filter = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Eq,
            value: Value::Number(20.into()),
        };
        let results = store.list("opcol", Some(&filter), None).await.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].payload.get("name").unwrap(),
            &Value::String("Bob".to_string())
        );

        // Ne
        let filter = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Ne,
            value: Value::Number(20.into()),
        };
        let results = store.list("opcol", Some(&filter), None).await.unwrap();
        assert_eq!(results.len(), 2);

        // Gt
        let filter = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Gt,
            value: Value::Number(15.into()),
        };
        let results = store.list("opcol", Some(&filter), None).await.unwrap();
        assert_eq!(results.len(), 2);

        // Gte
        let filter = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Gte,
            value: Value::Number(20.into()),
        };
        let results = store.list("opcol", Some(&filter), None).await.unwrap();
        assert_eq!(results.len(), 2);

        // Lt
        let filter = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Lt,
            value: Value::Number(25.into()),
        };
        let results = store.list("opcol", Some(&filter), None).await.unwrap();
        assert_eq!(results.len(), 2);

        // Lte
        let filter = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Lte,
            value: Value::Number(20.into()),
        };
        let results = store.list("opcol", Some(&filter), None).await.unwrap();
        assert_eq!(results.len(), 2);

        // In
        let filter = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::In,
            value: Value::Array(vec![
                Value::String("Alice".to_string()),
                Value::String("Charlie".to_string()),
            ]),
        };
        let results = store.list("opcol", Some(&filter), None).await.unwrap();
        assert_eq!(results.len(), 2);

        // Nin
        let filter = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::Nin,
            value: Value::Array(vec![Value::String("Alice".to_string())]),
        };
        let results = store.list("opcol", Some(&filter), None).await.unwrap();
        assert_eq!(results.len(), 2);

        // Contains (string LIKE)
        let filter = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::Contains,
            value: Value::String("li".to_string()),
        };
        let results = store.list("opcol", Some(&filter), None).await.unwrap();
        assert_eq!(results.len(), 2); // Alice, Charlie

        // IContains (case-insensitive LIKE)
        let filter = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::IContains,
            value: Value::String("LI".to_string()),
        };
        let results = store.list("opcol", Some(&filter), None).await.unwrap();
        assert_eq!(results.len(), 2); // Alice, Charlie
    }

    #[tokio::test]
    async fn test_persistent_storage() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test.db");
        let path_str = db_path.to_str().unwrap().to_string();

        // Write data
        {
            let config = make_test_config(&path_str);
            let store = SqliteVectorStore::new(&config).unwrap();
            store.create_col("persist", 2).await.unwrap();
            store
                .insert("persist", &[vec![1.0, 2.0]], &[Payload::new()])
                .await
                .unwrap();
        }

        // Read data in new instance
        {
            let config = make_test_config(&path_str);
            let store = SqliteVectorStore::new(&config).unwrap();
            let info = store.col_info("persist").await.unwrap();
            assert_eq!(info.count, 1);
            assert_eq!(info.dimension, 2);
        }
    }

    #[tokio::test]
    async fn test_search_with_filter() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        store.create_col("searchfilt", 2).await.unwrap();

        let payloads: Vec<Payload> = vec![
            {
                let mut p = Payload::new();
                p.insert("tag".to_string(), Value::String("A".to_string()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("tag".to_string(), Value::String("B".to_string()));
                p
            },
        ];
        let vecs = vec![vec![1.0, 0.0], vec![0.9, 0.1]];
        store
            .insert("searchfilt", &vecs, &payloads)
            .await
            .unwrap();

        // Search with filter for tag=B only
        let filter = FilterExpression::Comparison {
            field: "tag".to_string(),
            op: CompareOp::Eq,
            value: Value::String("B".to_string()),
        };
        let results = store
            .search("searchfilt", &[1.0, 0.0], 10, Some(&filter))
            .await
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].payload.get("tag").unwrap(),
            &Value::String("B".to_string())
        );
    }

    // End-to-end proof that an object-valued scope Eq predicate matches a record
    // whose payload persists `scope` as a nested JSON object (the shape written
    // by `bullet_to_payload`: Project -> {"project":"..."}, Global -> "global").
    #[tokio::test]
    async fn test_search_object_scope_filter_e2e() {
        let config = make_memory_config();
        let store = SqliteVectorStore::new(&config).unwrap();
        store.create_col("scopecol", 2).await.unwrap();

        let project_scope = serde_json::json!({ "project": "demo" });
        let global_scope = Value::String("global".to_string());

        let payloads: Vec<Payload> = vec![
            {
                let mut p = Payload::new();
                p.insert("id".to_string(), Value::String("proj".to_string()));
                p.insert("scope".to_string(), project_scope.clone());
                p
            },
            {
                let mut p = Payload::new();
                p.insert("id".to_string(), Value::String("glob".to_string()));
                p.insert("scope".to_string(), global_scope.clone());
                p
            },
        ];
        let vecs = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        store.insert("scopecol", &vecs, &payloads).await.unwrap();

        // Project-scoped union filter: scope == {"project":"demo"} OR scope == "global".
        let union = FilterExpression::Or(vec![
            FilterExpression::Comparison {
                field: "scope".to_string(),
                op: CompareOp::Eq,
                value: project_scope.clone(),
            },
            FilterExpression::Comparison {
                field: "scope".to_string(),
                op: CompareOp::Eq,
                value: global_scope.clone(),
            },
        ]);
        let union_results = store
            .search("scopecol", &[1.0, 0.0], 10, Some(&union))
            .await
            .unwrap();
        // Both the project record and the global record are reachable.
        assert_eq!(union_results.len(), 2);
        assert!(union_results
            .iter()
            .any(|r| r.payload.get("scope") == Some(&project_scope)));
        assert!(union_results
            .iter()
            .any(|r| r.payload.get("scope") == Some(&global_scope)));

        // Project-only object Eq must match the project record specifically,
        // proving the object-valued predicate is not silently degrading to no-match.
        let proj_only = FilterExpression::Comparison {
            field: "scope".to_string(),
            op: CompareOp::Eq,
            value: project_scope.clone(),
        };
        let proj_results = store
            .search("scopecol", &[1.0, 0.0], 10, Some(&proj_only))
            .await
            .unwrap();
        assert_eq!(proj_results.len(), 1);
        assert_eq!(proj_results[0].payload.get("scope"), Some(&project_scope));

        // Global-only string Eq must NOT return the project record (union is
        // one-directional and applied above; faithful Eq excludes project here).
        let global_only = FilterExpression::Comparison {
            field: "scope".to_string(),
            op: CompareOp::Eq,
            value: global_scope.clone(),
        };
        let global_results = store
            .search("scopecol", &[1.0, 0.0], 10, Some(&global_only))
            .await
            .unwrap();
        assert_eq!(global_results.len(), 1);
        assert_eq!(global_results[0].payload.get("scope"), Some(&global_scope));
    }
}
