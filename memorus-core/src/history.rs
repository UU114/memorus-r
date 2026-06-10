//! SQLite-backed history tracking for memory operations.
//!
//! Records Add, Update, and Delete events with old/new content snapshots,
//! enabling full audit trail and undo capabilities.

use r2d2::Pool;
use r2d2_sqlite::SqliteConnectionManager;
use serde::{Deserialize, Serialize};

use crate::config::HistoryConfig;
use crate::error::{MemoryError, Result};

// ---------------------------------------------------------------------------
// HistoryEvent enum
// ---------------------------------------------------------------------------

/// Type of history event recorded for a memory operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HistoryEvent {
    Add,
    Update,
    Delete,
}

impl HistoryEvent {
    /// Return the canonical uppercase string representation.
    pub fn as_str(&self) -> &'static str {
        match self {
            HistoryEvent::Add => "ADD",
            HistoryEvent::Update => "UPDATE",
            HistoryEvent::Delete => "DELETE",
        }
    }
}

impl std::str::FromStr for HistoryEvent {
    type Err = MemoryError;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_uppercase().as_str() {
            "ADD" => Ok(HistoryEvent::Add),
            "UPDATE" => Ok(HistoryEvent::Update),
            "DELETE" => Ok(HistoryEvent::Delete),
            _ => Err(MemoryError::ConfigError {
                message: format!("Unknown history event type: '{s}'"),
            }),
        }
    }
}

impl Serialize for HistoryEvent {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for HistoryEvent {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse::<HistoryEvent>().map_err(serde::de::Error::custom)
    }
}

// ---------------------------------------------------------------------------
// HistoryRecord
// ---------------------------------------------------------------------------

/// A single history record capturing a memory change event.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryRecord {
    /// Auto-increment ID (filled on query, None on insert).
    pub id: Option<i64>,
    /// Associated memory UUID.
    pub memory_id: String,
    /// Content before the change (None for Add events).
    pub old_memory: Option<String>,
    /// Content after the change (None for Delete events).
    pub new_memory: Option<String>,
    /// Type of event.
    pub event: HistoryEvent,
    /// ISO timestamp of creation.
    pub created_at: String,
    /// ISO timestamp of last update.
    pub updated_at: String,
    /// Soft delete flag.
    pub is_deleted: bool,
    /// Identifier of who performed the operation.
    pub actor_id: Option<String>,
    /// Role of the actor.
    pub role: Option<String>,
}

// ---------------------------------------------------------------------------
// HistoryManager
// ---------------------------------------------------------------------------

/// Manages SQLite-backed history storage using a connection pool.
pub struct HistoryManager {
    pool: Pool<SqliteConnectionManager>,
}

impl HistoryManager {
    /// Create a new HistoryManager, initializing the SQLite database and schema.
    pub fn new(config: &HistoryConfig) -> Result<Self> {
        let db_path = if config.db_path.is_empty() {
            "history.db".to_string()
        } else {
            config.db_path.clone()
        };

        // Create parent directory if it does not exist.
        if let Some(parent) = std::path::Path::new(&db_path).parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                std::fs::create_dir_all(parent).map_err(|e| MemoryError::StorageError {
                    source: Box::new(e),
                    message: format!("Failed to create directory for history db: {db_path}"),
                })?;
            }
        }

        let manager = SqliteConnectionManager::file(&db_path);
        let pool = Pool::builder()
            .max_size(4)
            .build(manager)
            .map_err(|e| MemoryError::StorageError {
                source: Box::new(e),
                message: "Failed to create SQLite connection pool".to_string(),
            })?;

        // Initialize schema.
        let conn = pool.get().map_err(|e| MemoryError::StorageError {
            source: Box::new(e),
            message: "Failed to get connection from pool".to_string(),
        })?;

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS memory_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT NOT NULL,
                old_memory TEXT,
                new_memory TEXT,
                event TEXT NOT NULL CHECK(event IN ('ADD','UPDATE','DELETE')),
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                is_deleted INTEGER NOT NULL DEFAULT 0,
                actor_id TEXT,
                role TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_history_memory_id ON memory_history(memory_id);
            CREATE TABLE IF NOT EXISTS _history_schema (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT OR IGNORE INTO _history_schema VALUES ('version', '1');",
        )
        .map_err(|e| MemoryError::StorageError {
            source: Box::new(e),
            message: "Failed to initialize history schema".to_string(),
        })?;

        Ok(Self { pool })
    }

    /// Insert a history record into the database.
    pub async fn add_history(&self, record: HistoryRecord) -> Result<()> {
        let pool = self.pool.clone();
        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                source: Box::new(e),
                message: "Failed to get connection from pool".to_string(),
            })?;

            conn.execute(
                "INSERT INTO memory_history (memory_id, old_memory, new_memory, event, created_at, updated_at, is_deleted, actor_id, role)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                rusqlite::params![
                    record.memory_id,
                    record.old_memory,
                    record.new_memory,
                    record.event.as_str(),
                    record.created_at,
                    record.updated_at,
                    record.is_deleted as i32,
                    record.actor_id,
                    record.role,
                ],
            )
            .map_err(|e| MemoryError::StorageError {
                source: Box::new(e),
                message: "Failed to insert history record".to_string(),
            })?;

            Ok(())
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            source: Box::new(e),
            message: "Tokio task join error in add_history".to_string(),
        })?
    }

    /// Retrieve all history records for a given memory ID, ordered by created_at ascending.
    pub async fn get_history(&self, memory_id: &str) -> Result<Vec<HistoryRecord>> {
        let pool = self.pool.clone();
        let memory_id = memory_id.to_string();
        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                source: Box::new(e),
                message: "Failed to get connection from pool".to_string(),
            })?;

            let mut stmt = conn
                .prepare(
                    "SELECT id, memory_id, old_memory, new_memory, event, created_at, updated_at, is_deleted, actor_id, role
                     FROM memory_history
                     WHERE memory_id = ?1
                     ORDER BY created_at ASC",
                )
                .map_err(|e| MemoryError::StorageError {
                    source: Box::new(e),
                    message: "Failed to prepare history query".to_string(),
                })?;

            let rows = stmt
                .query_map(rusqlite::params![memory_id], |row| {
                    Ok(HistoryRecordRow {
                        id: row.get(0)?,
                        memory_id: row.get(1)?,
                        old_memory: row.get(2)?,
                        new_memory: row.get(3)?,
                        event: row.get(4)?,
                        created_at: row.get(5)?,
                        updated_at: row.get(6)?,
                        is_deleted: row.get(7)?,
                        actor_id: row.get(8)?,
                        role: row.get(9)?,
                    })
                })
                .map_err(|e| MemoryError::StorageError {
                    source: Box::new(e),
                    message: "Failed to query history records".to_string(),
                })?;

            let mut records = Vec::new();
            for row_result in rows {
                let row = row_result.map_err(|e| MemoryError::StorageError {
                    source: Box::new(e),
                    message: "Failed to read history row".to_string(),
                })?;
                let event: HistoryEvent = row.event.parse()?;
                records.push(HistoryRecord {
                    id: Some(row.id),
                    memory_id: row.memory_id,
                    old_memory: row.old_memory,
                    new_memory: row.new_memory,
                    event,
                    created_at: row.created_at,
                    updated_at: row.updated_at,
                    is_deleted: row.is_deleted != 0,
                    actor_id: row.actor_id,
                    role: row.role,
                });
            }

            Ok(records)
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            source: Box::new(e),
            message: "Tokio task join error in get_history".to_string(),
        })?
    }

    /// Purge every history record attributed to a given actor (user).
    ///
    /// This is the per-subject erasure primitive required for Right-to-Erasure
    /// (GDPR Art. 17): `reset()` only supports a global wipe, which cannot honor
    /// a single user's deletion request. Returns the number of rows removed.
    pub async fn delete_for_actor(&self, actor_id: &str) -> Result<usize> {
        let pool = self.pool.clone();
        let actor_id = actor_id.to_string();
        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                source: Box::new(e),
                message: "Failed to get connection from pool".to_string(),
            })?;

            let removed = conn
                .execute(
                    "DELETE FROM memory_history WHERE actor_id = ?1",
                    rusqlite::params![actor_id],
                )
                .map_err(|e| MemoryError::StorageError {
                    source: Box::new(e),
                    message: "Failed to delete history for actor".to_string(),
                })?;

            Ok(removed)
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            source: Box::new(e),
            message: "Tokio task join error in delete_for_actor".to_string(),
        })?
    }

    /// Purge every history record for the given memory IDs, regardless of actor.
    ///
    /// ADD/UPDATE rows may carry the original plaintext content with a NULL
    /// `actor_id`, so erasing a user requires purging by memory ID as well as by
    /// actor. Returns the number of rows removed.
    pub async fn delete_for_memory_ids(&self, memory_ids: &[String]) -> Result<usize> {
        if memory_ids.is_empty() {
            return Ok(0);
        }
        let pool = self.pool.clone();
        let memory_ids = memory_ids.to_vec();
        tokio::task::spawn_blocking(move || {
            let mut conn = pool.get().map_err(|e| MemoryError::StorageError {
                source: Box::new(e),
                message: "Failed to get connection from pool".to_string(),
            })?;

            let tx = conn.transaction().map_err(|e| MemoryError::StorageError {
                source: Box::new(e),
                message: "Failed to begin transaction".to_string(),
            })?;
            let mut removed = 0usize;
            {
                let mut stmt = tx
                    .prepare("DELETE FROM memory_history WHERE memory_id = ?1")
                    .map_err(|e| MemoryError::StorageError {
                        source: Box::new(e),
                        message: "Failed to prepare delete statement".to_string(),
                    })?;
                for id in &memory_ids {
                    removed +=
                        stmt.execute(rusqlite::params![id])
                            .map_err(|e| MemoryError::StorageError {
                                source: Box::new(e),
                                message: "Failed to delete history for memory id".to_string(),
                            })?;
                }
            }
            tx.commit().map_err(|e| MemoryError::StorageError {
                source: Box::new(e),
                message: "Failed to commit history deletion".to_string(),
            })?;

            Ok(removed)
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            source: Box::new(e),
            message: "Tokio task join error in delete_for_memory_ids".to_string(),
        })?
    }

    /// Delete all history records from the database.
    pub async fn reset(&self) -> Result<()> {
        let pool = self.pool.clone();
        tokio::task::spawn_blocking(move || {
            let conn = pool.get().map_err(|e| MemoryError::StorageError {
                source: Box::new(e),
                message: "Failed to get connection from pool".to_string(),
            })?;

            conn.execute("DELETE FROM memory_history", [])
                .map_err(|e| MemoryError::StorageError {
                    source: Box::new(e),
                    message: "Failed to reset history".to_string(),
                })?;

            Ok(())
        })
        .await
        .map_err(|e| MemoryError::StorageError {
            source: Box::new(e),
            message: "Tokio task join error in reset".to_string(),
        })?
    }
}

/// Internal row struct for reading from SQLite (avoids parsing in the query_map closure).
struct HistoryRecordRow {
    id: i64,
    memory_id: String,
    old_memory: Option<String>,
    new_memory: Option<String>,
    event: String,
    created_at: String,
    updated_at: String,
    is_deleted: i32,
    actor_id: Option<String>,
    role: Option<String>,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_config(dir: &tempfile::TempDir) -> HistoryConfig {
        HistoryConfig {
            enabled: true,
            db_path: dir.path().join("test_history.db").to_string_lossy().to_string(),
        }
    }

    fn make_record(memory_id: &str, event: HistoryEvent, old: Option<&str>, new: Option<&str>, ts: &str) -> HistoryRecord {
        HistoryRecord {
            id: None,
            memory_id: memory_id.to_string(),
            old_memory: old.map(|s| s.to_string()),
            new_memory: new.map(|s| s.to_string()),
            event,
            created_at: ts.to_string(),
            updated_at: ts.to_string(),
            is_deleted: false,
            actor_id: None,
            role: None,
        }
    }

    #[tokio::test]
    async fn test_add_history_event() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = HistoryManager::new(&make_config(&dir)).unwrap();

        let record = make_record("mem-1", HistoryEvent::Add, None, Some("new content"), "2026-01-01T00:00:00");
        mgr.add_history(record).await.unwrap();

        let history = mgr.get_history("mem-1").await.unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].memory_id, "mem-1");
        assert_eq!(history[0].event, HistoryEvent::Add);
        assert!(history[0].old_memory.is_none());
        assert_eq!(history[0].new_memory.as_deref(), Some("new content"));
        assert!(history[0].id.is_some());
    }

    #[tokio::test]
    async fn test_get_history_returns_ordered() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = HistoryManager::new(&make_config(&dir)).unwrap();

        let r1 = make_record("mem-2", HistoryEvent::Add, None, Some("v1"), "2026-01-01T00:00:00");
        let r2 = make_record("mem-2", HistoryEvent::Update, Some("v1"), Some("v2"), "2026-01-02T00:00:00");
        let r3 = make_record("mem-2", HistoryEvent::Update, Some("v2"), Some("v3"), "2026-01-03T00:00:00");

        mgr.add_history(r1).await.unwrap();
        mgr.add_history(r2).await.unwrap();
        mgr.add_history(r3).await.unwrap();

        let history = mgr.get_history("mem-2").await.unwrap();
        assert_eq!(history.len(), 3);
        assert!(history[0].created_at < history[1].created_at);
        assert!(history[1].created_at < history[2].created_at);
    }

    #[tokio::test]
    async fn test_update_event_with_old_and_new() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = HistoryManager::new(&make_config(&dir)).unwrap();

        let record = make_record("mem-3", HistoryEvent::Update, Some("old text"), Some("new text"), "2026-01-01T00:00:00");
        mgr.add_history(record).await.unwrap();

        let history = mgr.get_history("mem-3").await.unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].event, HistoryEvent::Update);
        assert_eq!(history[0].old_memory.as_deref(), Some("old text"));
        assert_eq!(history[0].new_memory.as_deref(), Some("new text"));
    }

    #[tokio::test]
    async fn test_delete_event_with_old_memory() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = HistoryManager::new(&make_config(&dir)).unwrap();

        let record = make_record("mem-4", HistoryEvent::Delete, Some("deleted content"), None, "2026-01-01T00:00:00");
        mgr.add_history(record).await.unwrap();

        let history = mgr.get_history("mem-4").await.unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].event, HistoryEvent::Delete);
        assert_eq!(history[0].old_memory.as_deref(), Some("deleted content"));
        assert!(history[0].new_memory.is_none());
    }

    #[tokio::test]
    async fn test_history_isolation_between_memories() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = HistoryManager::new(&make_config(&dir)).unwrap();

        let r1 = make_record("mem-a", HistoryEvent::Add, None, Some("a-content"), "2026-01-01T00:00:00");
        let r2 = make_record("mem-b", HistoryEvent::Add, None, Some("b-content"), "2026-01-01T00:00:00");
        let r3 = make_record("mem-a", HistoryEvent::Update, Some("a-content"), Some("a-v2"), "2026-01-02T00:00:00");

        mgr.add_history(r1).await.unwrap();
        mgr.add_history(r2).await.unwrap();
        mgr.add_history(r3).await.unwrap();

        let history_a = mgr.get_history("mem-a").await.unwrap();
        let history_b = mgr.get_history("mem-b").await.unwrap();

        assert_eq!(history_a.len(), 2);
        assert_eq!(history_b.len(), 1);
        assert_eq!(history_b[0].new_memory.as_deref(), Some("b-content"));
    }

    #[tokio::test]
    async fn test_reset_clears_all() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = HistoryManager::new(&make_config(&dir)).unwrap();

        let r1 = make_record("mem-x", HistoryEvent::Add, None, Some("x"), "2026-01-01T00:00:00");
        let r2 = make_record("mem-y", HistoryEvent::Add, None, Some("y"), "2026-01-01T00:00:00");

        mgr.add_history(r1).await.unwrap();
        mgr.add_history(r2).await.unwrap();

        mgr.reset().await.unwrap();

        let hx = mgr.get_history("mem-x").await.unwrap();
        let hy = mgr.get_history("mem-y").await.unwrap();
        assert!(hx.is_empty());
        assert!(hy.is_empty());
    }

    fn make_record_with_actor(
        memory_id: &str,
        actor: Option<&str>,
        new: Option<&str>,
    ) -> HistoryRecord {
        HistoryRecord {
            id: None,
            memory_id: memory_id.to_string(),
            old_memory: None,
            new_memory: new.map(|s| s.to_string()),
            event: HistoryEvent::Add,
            created_at: "2026-01-01T00:00:00".to_string(),
            updated_at: "2026-01-01T00:00:00".to_string(),
            is_deleted: false,
            actor_id: actor.map(|s| s.to_string()),
            role: None,
        }
    }

    #[tokio::test]
    async fn test_delete_for_actor_purges_only_that_user() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = HistoryManager::new(&make_config(&dir)).unwrap();

        mgr.add_history(make_record_with_actor("m1", Some("alice"), Some("a-secret")))
            .await
            .unwrap();
        mgr.add_history(make_record_with_actor("m2", Some("bob"), Some("b-data")))
            .await
            .unwrap();

        let removed = mgr.delete_for_actor("alice").await.unwrap();
        assert_eq!(removed, 1);

        // Alice's plaintext content is gone; Bob's survives.
        assert!(mgr.get_history("m1").await.unwrap().is_empty());
        assert_eq!(mgr.get_history("m2").await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_delete_for_memory_ids_purges_null_actor_rows() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = HistoryManager::new(&make_config(&dir)).unwrap();

        // ADD rows often have a NULL actor_id but still carry plaintext content.
        mgr.add_history(make_record_with_actor("m1", None, Some("a-secret")))
            .await
            .unwrap();
        mgr.add_history(make_record_with_actor("m2", None, Some("keep-me")))
            .await
            .unwrap();

        let removed = mgr
            .delete_for_memory_ids(&["m1".to_string()])
            .await
            .unwrap();
        assert_eq!(removed, 1);
        assert!(mgr.get_history("m1").await.unwrap().is_empty());
        assert_eq!(mgr.get_history("m2").await.unwrap().len(), 1);

        // Empty input is a no-op.
        assert_eq!(mgr.delete_for_memory_ids(&[]).await.unwrap(), 0);
    }

    #[tokio::test]
    async fn test_empty_history_returns_empty_vec() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = HistoryManager::new(&make_config(&dir)).unwrap();

        let history = mgr.get_history("nonexistent").await.unwrap();
        assert!(history.is_empty());
    }

    #[test]
    fn test_history_event_as_str() {
        assert_eq!(HistoryEvent::Add.as_str(), "ADD");
        assert_eq!(HistoryEvent::Update.as_str(), "UPDATE");
        assert_eq!(HistoryEvent::Delete.as_str(), "DELETE");
    }

    #[test]
    fn test_history_event_serde() {
        // Serialize
        let add_json = serde_json::to_string(&HistoryEvent::Add).unwrap();
        assert_eq!(add_json, "\"ADD\"");

        let update_json = serde_json::to_string(&HistoryEvent::Update).unwrap();
        assert_eq!(update_json, "\"UPDATE\"");

        let delete_json = serde_json::to_string(&HistoryEvent::Delete).unwrap();
        assert_eq!(delete_json, "\"DELETE\"");

        // Deserialize
        let add: HistoryEvent = serde_json::from_str("\"ADD\"").unwrap();
        assert_eq!(add, HistoryEvent::Add);

        let update: HistoryEvent = serde_json::from_str("\"UPDATE\"").unwrap();
        assert_eq!(update, HistoryEvent::Update);

        let delete: HistoryEvent = serde_json::from_str("\"DELETE\"").unwrap();
        assert_eq!(delete, HistoryEvent::Delete);

        // Case-insensitive deserialize
        let add_lower: HistoryEvent = serde_json::from_str("\"add\"").unwrap();
        assert_eq!(add_lower, HistoryEvent::Add);
    }
}
