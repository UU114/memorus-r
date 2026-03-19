//! PGVector-based VectorStore implementation using sqlx + PostgreSQL pgvector extension.
//!
//! Uses cosine distance (`<=>`) operator for similarity search and JSONB for payload storage.
//! The connection pool is lazily initialized on first use to support synchronous factory construction.

use async_trait::async_trait;
use serde_json::Value;
use sqlx::postgres::{PgPool, PgPoolOptions, PgRow};
use sqlx::Row;
use std::sync::Arc;
use tokio::sync::OnceCell;

use memorus_core::config::VectorStoreConfig;
use memorus_core::error::{MemoryError, Result};
use memorus_core::filter::FilterExpression;
use memorus_core::traits::vector_store::{
    CollectionInfo, Payload, VectorRecord, VectorSearchResult, VectorStore,
};

use super::sql_utils::{filter_to_pg_sql, sanitize_table_name, PgParamCounter};

/// PGVector-backed vector store using PostgreSQL's pgvector extension.
pub struct PgVectorStore {
    config: VectorStoreConfig,
    pool: Arc<OnceCell<PgPool>>,
}

impl PgVectorStore {
    /// Create a new PgVectorStore. The actual database connection is deferred
    /// until the first operation (lazy initialization).
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        if config.url.is_none() {
            return Err(MemoryError::ConfigError {
                message: "PGVector requires a 'url' in VectorStoreConfig".to_string(),
            });
        }
        Ok(Self {
            config: config.clone(),
            pool: Arc::new(OnceCell::new()),
        })
    }

    /// Get or initialize the connection pool.
    async fn pool(&self) -> Result<&PgPool> {
        self.pool
            .get_or_try_init(|| async {
                let url = self.config.url.as_deref().unwrap_or("postgres://localhost/memorus");
                let max_connections: u32 = self
                    .config
                    .extra
                    .get("max_connections")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(10) as u32;

                let pool = PgPoolOptions::new()
                    .max_connections(max_connections)
                    .connect(url)
                    .await
                    .map_err(|e| MemoryError::StorageError {
                        message: format!("Failed to connect to PostgreSQL: {e}"),
                        source: Box::new(e),
                    })?;

                // Ensure pgvector extension is available
                sqlx::query("CREATE EXTENSION IF NOT EXISTS vector")
                    .execute(&pool)
                    .await
                    .map_err(|e| MemoryError::StorageError {
                        message: format!("Failed to enable pgvector extension: {e}"),
                        source: Box::new(e),
                    })?;

                Ok(pool)
            })
            .await
    }

    /// Get the sanitized table name for a collection.
    fn table_name(col: &str) -> Result<String> {
        sanitize_table_name(col)
    }

    /// Format an f32 slice as a pgvector literal string, e.g. "[1.0,2.0,3.0]".
    fn vector_to_pg_literal(vec: &[f32]) -> String {
        let inner: Vec<String> = vec.iter().map(|v| v.to_string()).collect();
        format!("[{}]", inner.join(","))
    }

    /// Parse a pgvector string literal back to Vec<f32>.
    fn pg_literal_to_vector(s: &str) -> Vec<f32> {
        let trimmed = s.trim_start_matches('[').trim_end_matches(']');
        if trimmed.is_empty() {
            return vec![];
        }
        trimmed
            .split(',')
            .filter_map(|v| v.trim().parse::<f32>().ok())
            .collect()
    }

    /// Bind serde_json::Value parameters to a sqlx query for PostgreSQL.
    /// This builds a raw SQL string with literal values for filter parameters
    /// because sqlx's dynamic binding requires compile-time type knowledge.
    fn build_filter_where(filter: &FilterExpression) -> Result<String> {
        let mut counter = PgParamCounter::new();
        let (sql_template, params) = filter_to_pg_sql(filter, &mut counter);

        // Replace positional placeholders with literal values (properly escaped)
        let mut result = sql_template;
        for (i, param) in params.iter().enumerate() {
            let placeholder = format!("${}", i + 1);
            let literal = Self::value_to_pg_literal(param);
            result = result.replacen(&placeholder, &literal, 1);
        }
        Ok(result)
    }

    /// Convert a serde_json::Value to a PostgreSQL literal string.
    fn value_to_pg_literal(v: &Value) -> String {
        match v {
            Value::String(s) => {
                // Escape single quotes for SQL injection prevention
                let escaped = s.replace('\'', "''");
                format!("'{escaped}'")
            }
            Value::Number(n) => n.to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Null => "NULL".to_string(),
            _ => {
                let s = v.to_string().replace('\'', "''");
                format!("'{s}'")
            }
        }
    }
}

#[async_trait]
impl VectorStore for PgVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        let pool = self.pool().await?;
        let table = Self::table_name(name)?;

        let sql = format!(
            "CREATE TABLE IF NOT EXISTS {table} (
                id TEXT PRIMARY KEY,
                embedding vector({dimension}),
                payload JSONB NOT NULL DEFAULT '{{}}',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )"
        );

        sqlx::query(&sql)
            .execute(pool)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to create collection '{name}': {e}"),
                source: Box::new(e),
            })?;

        // Create index for faster similarity search
        let idx_sql = format!(
            "CREATE INDEX IF NOT EXISTS idx_{table}_embedding ON {table} USING ivfflat (embedding vector_cosine_ops)"
        );
        // Ignore index creation errors (may fail if not enough rows for ivfflat)
        let _ = sqlx::query(&idx_sql).execute(pool).await;

        Ok(())
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        let pool = self.pool().await?;
        let table = Self::table_name(col)?;
        let mut ids = Vec::with_capacity(vectors.len());

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();
            let vec_literal = Self::vector_to_pg_literal(vec);
            let payload_json = serde_json::to_value(payload).unwrap_or_default();

            let sql = format!(
                "INSERT INTO {table} (id, embedding, payload) VALUES ($1, $2::vector, $3)"
            );
            sqlx::query(&sql)
                .bind(&id)
                .bind(&vec_literal)
                .bind(&payload_json)
                .execute(pool)
                .await
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to insert into '{col}': {e}"),
                    source: Box::new(e),
                })?;

            ids.push(id);
        }

        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let pool = self.pool().await?;
        let table = Self::table_name(col)?;
        let query_literal = Self::vector_to_pg_literal(query);

        let where_clause = match filters {
            Some(f) => format!("WHERE {}", Self::build_filter_where(f)?),
            None => String::new(),
        };

        // Use cosine distance operator (<=>), convert to similarity (1 - distance)
        let sql = format!(
            "SELECT id, embedding::text, payload, 1 - (embedding <=> $1::vector) AS score \
             FROM {table} {where_clause} \
             ORDER BY embedding <=> $1::vector \
             LIMIT {limit}"
        );

        let rows: Vec<PgRow> = sqlx::query(&sql)
            .bind(&query_literal)
            .fetch_all(pool)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to search in '{col}': {e}"),
                source: Box::new(e),
            })?;

        let results = rows
            .iter()
            .map(|row| {
                let id: String = row.get("id");
                let score: f64 = row.get("score");
                let payload: Value = row.get("payload");
                let payload_map: Payload = match payload {
                    Value::Object(map) => map.into_iter().collect(),
                    _ => Payload::new(),
                };
                VectorSearchResult {
                    id,
                    score,
                    payload: payload_map,
                }
            })
            .collect();

        Ok(results)
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        let pool = self.pool().await?;
        let table = Self::table_name(col)?;

        for id in ids {
            let sql = format!("DELETE FROM {table} WHERE id = $1");
            sqlx::query(&sql)
                .bind(id)
                .execute(pool)
                .await
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to delete from '{col}': {e}"),
                    source: Box::new(e),
                })?;
        }

        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        let pool = self.pool().await?;
        let table = Self::table_name(col)?;

        if let Some(vec) = vector {
            let vec_literal = Self::vector_to_pg_literal(vec);
            let sql = format!(
                "UPDATE {table} SET embedding = $1::vector, updated_at = NOW() WHERE id = $2"
            );
            sqlx::query(&sql)
                .bind(&vec_literal)
                .bind(id)
                .execute(pool)
                .await
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to update vector in '{col}': {e}"),
                    source: Box::new(e),
                })?;
        }

        if let Some(p) = payload {
            let payload_json = serde_json::to_value(p).unwrap_or_default();
            let sql =
                format!("UPDATE {table} SET payload = $1, updated_at = NOW() WHERE id = $2");
            sqlx::query(&sql)
                .bind(&payload_json)
                .bind(id)
                .execute(pool)
                .await
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to update payload in '{col}': {e}"),
                    source: Box::new(e),
                })?;
        }

        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let pool = self.pool().await?;
        let table = Self::table_name(col)?;

        let sql = format!("SELECT id, embedding::text, payload FROM {table} WHERE id = $1");
        let row: Option<PgRow> = sqlx::query(&sql)
            .bind(id)
            .fetch_optional(pool)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get from '{col}': {e}"),
                source: Box::new(e),
            })?;

        Ok(row.map(|r| {
            let id: String = r.get("id");
            let embedding_str: String = r.get("embedding");
            let payload: Value = r.get("payload");
            let payload_map: Payload = match payload {
                Value::Object(map) => map.into_iter().collect(),
                _ => Payload::new(),
            };
            VectorRecord {
                id,
                vector: Some(Self::pg_literal_to_vector(&embedding_str)),
                payload: payload_map,
            }
        }))
    }

    async fn list(
        &self,
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        let pool = self.pool().await?;
        let table = Self::table_name(col)?;

        let where_clause = match filters {
            Some(f) => format!("WHERE {}", Self::build_filter_where(f)?),
            None => String::new(),
        };

        let limit_clause = match limit {
            Some(l) => format!("LIMIT {l}"),
            None => String::new(),
        };

        let sql = format!(
            "SELECT id, embedding::text, payload FROM {table} {where_clause} ORDER BY created_at DESC {limit_clause}"
        );

        let rows: Vec<PgRow> = sqlx::query(&sql)
            .fetch_all(pool)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to list from '{col}': {e}"),
                source: Box::new(e),
            })?;

        let records = rows
            .iter()
            .map(|r| {
                let id: String = r.get("id");
                let embedding_str: String = r.get("embedding");
                let payload: Value = r.get("payload");
                let payload_map: Payload = match payload {
                    Value::Object(map) => map.into_iter().collect(),
                    _ => Payload::new(),
                };
                VectorRecord {
                    id,
                    vector: Some(Self::pg_literal_to_vector(&embedding_str)),
                    payload: payload_map,
                }
            })
            .collect();

        Ok(records)
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        let pool = self.pool().await?;

        let sql = "SELECT table_name FROM information_schema.tables \
                   WHERE table_schema = 'public' AND table_name LIKE 'vec_%'";
        let rows: Vec<PgRow> = sqlx::query(sql)
            .fetch_all(pool)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to list collections: {e}"),
                source: Box::new(e),
            })?;

        let names: Vec<String> = rows
            .iter()
            .map(|r| {
                let table_name: String = r.get("table_name");
                table_name
                    .strip_prefix("vec_")
                    .unwrap_or(&table_name)
                    .to_string()
            })
            .collect();

        Ok(names)
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let pool = self.pool().await?;
        let table = Self::table_name(name)?;

        let sql = format!("DROP TABLE IF EXISTS {table}");
        sqlx::query(&sql)
            .execute(pool)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to delete collection '{name}': {e}"),
                source: Box::new(e),
            })?;

        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let pool = self.pool().await?;
        let table = Self::table_name(name)?;

        // Get row count
        let count_sql = format!("SELECT COUNT(*) as cnt FROM {table}");
        let count_row: PgRow = sqlx::query(&count_sql)
            .fetch_one(pool)
            .await
            .map_err(|_e| MemoryError::NotFound {
                id: name.to_string(),
            })?;
        let count: i64 = count_row.get("cnt");

        // Get dimension from first row or column definition
        let dim_sql = format!(
            "SELECT embedding::text FROM {table} LIMIT 1"
        );
        let dim_row: Option<PgRow> = sqlx::query(&dim_sql)
            .fetch_optional(pool)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get dimension for '{name}': {e}"),
                source: Box::new(e),
            })?;

        let dimension = match dim_row {
            Some(r) => {
                let embedding_str: String = r.get("embedding");
                Self::pg_literal_to_vector(&embedding_str).len()
            }
            None => 0,
        };

        Ok(CollectionInfo {
            name: name.to_string(),
            dimension,
            count: count as u64,
        })
    }

    async fn reset(&self) -> Result<()> {
        let cols = self.list_cols().await?;
        for col in &cols {
            self.delete_col(col).await?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_to_pg_literal() {
        let vec = vec![1.0f32, 2.5, -3.0];
        let lit = PgVectorStore::vector_to_pg_literal(&vec);
        assert_eq!(lit, "[1,2.5,-3]");
    }

    #[test]
    fn test_pg_literal_to_vector() {
        let lit = "[1,2.5,-3]";
        let vec = PgVectorStore::pg_literal_to_vector(lit);
        assert_eq!(vec, vec![1.0f32, 2.5, -3.0]);
    }

    #[test]
    fn test_pg_literal_roundtrip() {
        let original = vec![0.0f32, 1.5, -2.25, 100.0];
        let lit = PgVectorStore::vector_to_pg_literal(&original);
        let parsed = PgVectorStore::pg_literal_to_vector(&lit);
        assert_eq!(original, parsed);
    }

    #[test]
    fn test_value_to_pg_literal_string() {
        let val = Value::String("hello".to_string());
        assert_eq!(PgVectorStore::value_to_pg_literal(&val), "'hello'");
    }

    #[test]
    fn test_value_to_pg_literal_string_escape() {
        let val = Value::String("it's".to_string());
        assert_eq!(PgVectorStore::value_to_pg_literal(&val), "'it''s'");
    }

    #[test]
    fn test_value_to_pg_literal_number() {
        let val = Value::Number(42.into());
        assert_eq!(PgVectorStore::value_to_pg_literal(&val), "42");
    }

    #[test]
    fn test_new_requires_url() {
        let config = VectorStoreConfig {
            provider: "pgvector".to_string(),
            url: None,
            ..Default::default()
        };
        let result = PgVectorStore::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_new_with_url() {
        let config = VectorStoreConfig {
            provider: "pgvector".to_string(),
            url: Some("postgres://localhost/test".to_string()),
            ..Default::default()
        };
        let result = PgVectorStore::new(&config);
        assert!(result.is_ok());
    }
}
