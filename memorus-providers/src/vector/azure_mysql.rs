//! Azure MySQL-based VectorStore implementation using sqlx + application-layer cosine similarity.
//!
//! Vectors are stored as BLOB (little-endian f32[]) and similarity is computed at the
//! application layer since MySQL does not have native vector operators.
//! The connection pool is lazily initialized on first use.

use async_trait::async_trait;
use serde_json::Value;
use sqlx::mysql::{MySqlPool, MySqlPoolOptions, MySqlRow};
use sqlx::Row;
use std::sync::Arc;
use tokio::sync::OnceCell;

use memorus_core::config::VectorStoreConfig;
use memorus_core::error::{MemoryError, Result};
use memorus_core::filter::FilterExpression;
use memorus_core::traits::vector_store::{
    CollectionInfo, Payload, VectorRecord, VectorSearchResult, VectorStore,
};

use super::sql_utils::{
    blob_to_vector, cosine_similarity, filter_to_mysql_sql, sanitize_table_name, vector_to_blob,
};

/// Azure MySQL-backed vector store with application-layer cosine similarity.
pub struct AzureMysqlVectorStore {
    config: VectorStoreConfig,
    pool: Arc<OnceCell<MySqlPool>>,
}

impl AzureMysqlVectorStore {
    /// Create a new AzureMysqlVectorStore. The actual database connection is deferred
    /// until the first operation (lazy initialization).
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        if config.url.is_none() {
            return Err(MemoryError::ConfigError {
                message: "Azure MySQL requires a 'url' in VectorStoreConfig".to_string(),
            });
        }
        Ok(Self {
            config: config.clone(),
            pool: Arc::new(OnceCell::new()),
        })
    }

    /// Get or initialize the connection pool.
    async fn pool(&self) -> Result<&MySqlPool> {
        self.pool
            .get_or_try_init(|| async {
                let url = self
                    .config
                    .url
                    .as_deref()
                    .unwrap_or("mysql://localhost/memorus");
                let max_connections: u32 = self
                    .config
                    .extra
                    .get("max_connections")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(10) as u32;

                let pool = MySqlPoolOptions::new()
                    .max_connections(max_connections)
                    .connect(url)
                    .await
                    .map_err(|e| MemoryError::StorageError {
                        message: format!("Failed to connect to MySQL: {e}"),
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

    /// Build a WHERE clause from a FilterExpression, inlining literal values.
    /// MySQL uses `?` placeholders, but for dynamic filter queries we inline
    /// escaped literal values to avoid the complexity of runtime-dynamic binding.
    fn build_filter_where(filter: &FilterExpression) -> Result<String> {
        let (sql_template, params) = filter_to_mysql_sql(filter);

        // Replace ? placeholders with literal values (properly escaped)
        let mut result = String::new();
        let mut param_idx = 0;
        for ch in sql_template.chars() {
            if ch == '?' && param_idx < params.len() {
                result.push_str(&Self::value_to_mysql_literal(&params[param_idx]));
                param_idx += 1;
            } else {
                result.push(ch);
            }
        }
        Ok(result)
    }

    /// Convert a serde_json::Value to a MySQL literal string.
    fn value_to_mysql_literal(v: &Value) -> String {
        match v {
            Value::String(s) => {
                // Escape single quotes and backslashes for SQL injection prevention
                let escaped = s.replace('\\', "\\\\").replace('\'', "\\'");
                format!("'{escaped}'")
            }
            Value::Number(n) => n.to_string(),
            Value::Bool(b) => {
                if *b {
                    "1".to_string()
                } else {
                    "0".to_string()
                }
            }
            Value::Null => "NULL".to_string(),
            _ => {
                let s = v.to_string().replace('\\', "\\\\").replace('\'', "\\'");
                format!("'{s}'")
            }
        }
    }
}

#[async_trait]
impl VectorStore for AzureMysqlVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        let pool = self.pool().await?;
        let table = Self::table_name(name)?;

        // Store dimension in a metadata table for later retrieval
        let meta_sql = "CREATE TABLE IF NOT EXISTS _memorus_collections (
            name VARCHAR(255) PRIMARY KEY,
            dimension INT NOT NULL,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
        )";
        sqlx::query(meta_sql)
            .execute(pool)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to create metadata table: {e}"),
                source: Box::new(e),
            })?;

        let sql = format!(
            "CREATE TABLE IF NOT EXISTS {table} (
                id VARCHAR(255) PRIMARY KEY,
                embedding BLOB,
                payload JSON NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
            )"
        );
        sqlx::query(&sql)
            .execute(pool)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to create collection '{name}': {e}"),
                source: Box::new(e),
            })?;

        // Record the dimension
        let insert_meta = "INSERT INTO _memorus_collections (name, dimension) VALUES (?, ?) \
                           ON DUPLICATE KEY UPDATE dimension = VALUES(dimension)";
        sqlx::query(insert_meta)
            .bind(name)
            .bind(dimension as i32)
            .execute(pool)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to record collection metadata: {e}"),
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
        let pool = self.pool().await?;
        let table = Self::table_name(col)?;
        let mut ids = Vec::with_capacity(vectors.len());

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();
            let blob = vector_to_blob(vec);
            let payload_json = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());

            let sql = format!(
                "INSERT INTO {table} (id, embedding, payload) VALUES (?, ?, CAST(? AS JSON))"
            );
            sqlx::query(&sql)
                .bind(&id)
                .bind(&blob)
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

        let where_clause = match filters {
            Some(f) => format!("WHERE {}", Self::build_filter_where(f)?),
            None => String::new(),
        };

        // Fetch all matching rows and compute similarity at application layer
        let sql = format!(
            "SELECT id, embedding, payload FROM {table} {where_clause}"
        );

        let rows: Vec<MySqlRow> = sqlx::query(&sql)
            .fetch_all(pool)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to search in '{col}': {e}"),
                source: Box::new(e),
            })?;

        let mut scored: Vec<VectorSearchResult> = rows
            .iter()
            .map(|row| {
                let id: String = row.get("id");
                let embedding_blob: Vec<u8> = row.get("embedding");
                let payload_str: String = row.get("payload");
                let payload_map: Payload =
                    serde_json::from_str(&payload_str).unwrap_or_default();

                let embedding = blob_to_vector(&embedding_blob);
                let score = cosine_similarity(query, &embedding);

                VectorSearchResult {
                    id,
                    score,
                    payload: payload_map,
                }
            })
            .collect();

        // Sort by score descending
        scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(limit);

        Ok(scored)
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        let pool = self.pool().await?;
        let table = Self::table_name(col)?;

        for id in ids {
            let sql = format!("DELETE FROM {table} WHERE id = ?");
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
            let blob = vector_to_blob(vec);
            let sql = format!("UPDATE {table} SET embedding = ? WHERE id = ?");
            sqlx::query(&sql)
                .bind(&blob)
                .bind(id)
                .execute(pool)
                .await
                .map_err(|e| MemoryError::StorageError {
                    message: format!("Failed to update vector in '{col}': {e}"),
                    source: Box::new(e),
                })?;
        }

        if let Some(p) = payload {
            let payload_json = serde_json::to_string(p).unwrap_or_else(|_| "{}".to_string());
            let sql = format!("UPDATE {table} SET payload = CAST(? AS JSON) WHERE id = ?");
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

        let sql = format!("SELECT id, embedding, payload FROM {table} WHERE id = ?");
        let row: Option<MySqlRow> = sqlx::query(&sql)
            .bind(id)
            .fetch_optional(pool)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get from '{col}': {e}"),
                source: Box::new(e),
            })?;

        Ok(row.map(|r| {
            let id: String = r.get("id");
            let embedding_blob: Vec<u8> = r.get("embedding");
            let payload_str: String = r.get("payload");
            let payload_map: Payload =
                serde_json::from_str(&payload_str).unwrap_or_default();

            VectorRecord {
                id,
                vector: Some(blob_to_vector(&embedding_blob)),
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
            "SELECT id, embedding, payload FROM {table} {where_clause} ORDER BY created_at DESC {limit_clause}"
        );

        let rows: Vec<MySqlRow> = sqlx::query(&sql)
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
                let embedding_blob: Vec<u8> = r.get("embedding");
                let payload_str: String = r.get("payload");
                let payload_map: Payload =
                    serde_json::from_str(&payload_str).unwrap_or_default();

                VectorRecord {
                    id,
                    vector: Some(blob_to_vector(&embedding_blob)),
                    payload: payload_map,
                }
            })
            .collect();

        Ok(records)
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        let pool = self.pool().await?;

        // Query the metadata table for registered collections
        let sql = "SELECT name FROM _memorus_collections ORDER BY name";
        let rows: Vec<MySqlRow> = sqlx::query(sql)
            .fetch_all(pool)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to list collections: {e}"),
                source: Box::new(e),
            })?;

        let names: Vec<String> = rows.iter().map(|r| r.get("name")).collect();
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

        // Remove from metadata
        let meta_sql = "DELETE FROM _memorus_collections WHERE name = ?";
        let _ = sqlx::query(meta_sql).bind(name).execute(pool).await;

        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let pool = self.pool().await?;
        let table = Self::table_name(name)?;

        // Get row count
        let count_sql = format!("SELECT COUNT(*) as cnt FROM {table}");
        let count_row: MySqlRow = sqlx::query(&count_sql)
            .fetch_one(pool)
            .await
            .map_err(|_e| MemoryError::NotFound {
                id: name.to_string(),
            })?;
        let count: i64 = count_row.get("cnt");

        // Get dimension from metadata table
        let dim_sql = "SELECT dimension FROM _memorus_collections WHERE name = ?";
        let dim_row: Option<MySqlRow> = sqlx::query(dim_sql)
            .bind(name)
            .fetch_optional(pool)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to get dimension for '{name}': {e}"),
                source: Box::new(e),
            })?;

        let dimension = match dim_row {
            Some(r) => {
                let dim: i32 = r.get("dimension");
                dim as usize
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
    fn test_value_to_mysql_literal_string() {
        let val = Value::String("hello".to_string());
        assert_eq!(
            AzureMysqlVectorStore::value_to_mysql_literal(&val),
            "'hello'"
        );
    }

    #[test]
    fn test_value_to_mysql_literal_escape() {
        let val = Value::String("it's a \\test".to_string());
        assert_eq!(
            AzureMysqlVectorStore::value_to_mysql_literal(&val),
            "'it\\'s a \\\\test'"
        );
    }

    #[test]
    fn test_value_to_mysql_literal_bool() {
        assert_eq!(
            AzureMysqlVectorStore::value_to_mysql_literal(&Value::Bool(true)),
            "1"
        );
        assert_eq!(
            AzureMysqlVectorStore::value_to_mysql_literal(&Value::Bool(false)),
            "0"
        );
    }

    #[test]
    fn test_value_to_mysql_literal_null() {
        assert_eq!(
            AzureMysqlVectorStore::value_to_mysql_literal(&Value::Null),
            "NULL"
        );
    }

    #[test]
    fn test_new_requires_url() {
        let config = VectorStoreConfig {
            provider: "azure-mysql".to_string(),
            url: None,
            ..Default::default()
        };
        let result = AzureMysqlVectorStore::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_new_with_url() {
        let config = VectorStoreConfig {
            provider: "azure-mysql".to_string(),
            url: Some("mysql://localhost/test".to_string()),
            ..Default::default()
        };
        let result = AzureMysqlVectorStore::new(&config);
        assert!(result.is_ok());
    }
}
