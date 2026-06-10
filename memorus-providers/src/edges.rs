//! SQLite-backed bullet-edge storage for graph-aware retrieval (STORY-R096).
//!
//! Stores directed, typed, weighted edges between bullets. The schema is
//! identical to the Python implementation (`memorus/core/storage/edges.py`)
//! so the two can share a single SQLite file.
//!
//! Schema:
//! ```sql
//! CREATE TABLE bullet_edges (
//!     from_id TEXT NOT NULL,
//!     to_id TEXT NOT NULL,
//!     edge_type TEXT NOT NULL,   -- 'supersedes' | 'co_recalled_with' | 'derived_from'
//!     weight REAL NOT NULL,      -- clamped to [0.0, 1.0]
//!     updated_at TEXT NOT NULL,  -- ISO-8601 UTC
//!     PRIMARY KEY (from_id, to_id, edge_type)
//! );
//! CREATE INDEX idx_edges_from ON bullet_edges(from_id);
//! CREATE INDEX idx_edges_to   ON bullet_edges(to_id);
//! ```

use std::collections::HashSet;

use chrono::{DateTime, Utc};
use r2d2::Pool;
use r2d2_sqlite::SqliteConnectionManager;
use rusqlite::params;

use memorus_core::error::{MemoryError, Result};
use memorus_core::models::SourceRef;

// ---------------------------------------------------------------------------
// Edge type + data
// ---------------------------------------------------------------------------

/// Type of bullet-to-bullet edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeType {
    /// An old bullet replaced by a newer one (weight = 1.0).
    Supersedes,
    /// Two bullets appeared in the same retrieved top-K (incremental, decays).
    CoRecalledWith,
    /// Two bullets share SourceRef overlap (weight = Jaccard, recomputed).
    DerivedFrom,
}

impl EdgeType {
    /// Canonical string used in the SQLite `edge_type` column.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Supersedes => "supersedes",
            Self::CoRecalledWith => "co_recalled_with",
            Self::DerivedFrom => "derived_from",
        }
    }

    /// Parse a string back into an `EdgeType`.
    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "supersedes" => Some(Self::Supersedes),
            "co_recalled_with" => Some(Self::CoRecalledWith),
            "derived_from" => Some(Self::DerivedFrom),
            _ => None,
        }
    }
}

/// A single directed edge between two bullets.
#[derive(Debug, Clone, PartialEq)]
pub struct BulletEdge {
    pub from_id: String,
    pub to_id: String,
    pub edge_type: EdgeType,
    pub weight: f64,
    pub updated_at: DateTime<Utc>,
}

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

/// Clamp *value* to the `[0.0, 1.0]` interval.
pub fn clamp_weight(value: f64) -> f64 {
    value.clamp(0.0, 1.0)
}

/// Adamic-Adar normalization: `edge_weight / ln(degree + 2)`. Safe for
/// `degree = 0` (denominator = ln(2) > 0).
pub fn adamic_adar_weight(edge_weight: f64, neighbor_degree: u64) -> f64 {
    let denom = (neighbor_degree as f64 + 2.0).ln();
    if denom <= 0.0 {
        0.0
    } else {
        edge_weight / denom
    }
}

/// Jaccard similarity of two `SourceRef` slices over `(conversation_id,
/// turn_offset)` keys. Returns 0.0 for empty inputs.
pub fn compute_sources_jaccard(a: &[SourceRef], b: &[SourceRef]) -> f64 {
    let set_a: HashSet<(String, u32)> = a
        .iter()
        .map(|s| (s.conversation_id.clone(), s.turn_offset))
        .collect();
    let set_b: HashSet<(String, u32)> = b
        .iter()
        .map(|s| (s.conversation_id.clone(), s.turn_offset))
        .collect();
    if set_a.is_empty() || set_b.is_empty() {
        return 0.0;
    }
    let inter = set_a.intersection(&set_b).count() as f64;
    let union = set_a.union(&set_b).count() as f64;
    if union == 0.0 {
        0.0
    } else {
        inter / union
    }
}

// ---------------------------------------------------------------------------
// SQLite store
// ---------------------------------------------------------------------------

const CREATE_TABLE_SQL: &str = "
CREATE TABLE IF NOT EXISTS bullet_edges (
    from_id TEXT NOT NULL,
    to_id TEXT NOT NULL,
    edge_type TEXT NOT NULL,
    weight REAL NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (from_id, to_id, edge_type)
);
CREATE INDEX IF NOT EXISTS idx_edges_from ON bullet_edges(from_id);
CREATE INDEX IF NOT EXISTS idx_edges_to   ON bullet_edges(to_id);
";

/// SQLite-backed storage for [`BulletEdge`]s.
///
/// Uses an `r2d2` connection pool so multiple threads can share the
/// same store. The schema is initialised on construction (idempotent
/// `CREATE TABLE IF NOT EXISTS`) — callers never need to run migrations
/// separately.
pub struct SqliteEdgeStore {
    pool: Pool<SqliteConnectionManager>,
}

impl SqliteEdgeStore {
    /// Create a new edge store backed by the file at *path* (or
    /// `:memory:` when *path* is empty).
    pub fn new(path: &str) -> Result<Self> {
        let db_path = if path.is_empty() { ":memory:" } else { path };
        let manager = SqliteConnectionManager::file(db_path);
        let pool = Pool::builder()
            .max_size(4)
            .build(manager)
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to build SQLite pool: {e}"),
                source: Box::new(e),
            })?;

        // Run the schema migration up front.
        let conn = pool.get().map_err(|e| MemoryError::StorageError {
            message: format!("Failed to get connection: {e}"),
            source: Box::new(e),
        })?;
        conn.execute_batch(CREATE_TABLE_SQL)
            .map_err(|e| MemoryError::StorageError {
                message: format!("Edge schema migration failed: {e}"),
                source: Box::new(e),
            })?;

        Ok(Self { pool })
    }

    // -- writes ---------------------------------------------------------

    /// Insert or replace an edge (clamps *weight* to `[0, 1]`).
    pub fn upsert_edge(
        &self,
        from_id: &str,
        to_id: &str,
        edge_type: EdgeType,
        weight: f64,
    ) -> Result<BulletEdge> {
        if from_id.is_empty() || to_id.is_empty() {
            return Err(MemoryError::StorageError {
                message: "from_id/to_id must be non-empty".to_string(),
                source: Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "empty id",
                )),
            });
        }
        if from_id == to_id {
            return Err(MemoryError::StorageError {
                message: "self-loops are not allowed".to_string(),
                source: Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "self loop",
                )),
            });
        }
        let w = clamp_weight(weight);
        let now = Utc::now();
        let conn = self.pool.get().map_err(map_pool_err)?;
        conn.execute(
            "INSERT OR REPLACE INTO bullet_edges \
             (from_id, to_id, edge_type, weight, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![from_id, to_id, edge_type.as_str(), w, now.to_rfc3339()],
        )
        .map_err(map_sqlite_err)?;

        Ok(BulletEdge {
            from_id: from_id.to_string(),
            to_id: to_id.to_string(),
            edge_type,
            weight: w,
            updated_at: now,
        })
    }

    /// Increment an edge's weight by *delta*, capped at *max_weight*
    /// (defaults to 1.0). Creates the edge when it is absent.
    pub fn increment_weight(
        &self,
        from_id: &str,
        to_id: &str,
        edge_type: EdgeType,
        delta: f64,
        max_weight: f64,
    ) -> Result<BulletEdge> {
        let current = self.get_weight(from_id, to_id, edge_type)?;
        let new_weight = clamp_weight((current + delta).min(max_weight));
        self.upsert_edge(from_id, to_id, edge_type, new_weight)
    }

    /// Multiply every weight (optionally of a given type) by *factor*.
    /// Returns the number of rows updated.
    pub fn decay_all(&self, factor: f64, edge_type: Option<EdgeType>) -> Result<usize> {
        if factor < 0.0 {
            return Err(MemoryError::StorageError {
                message: "decay factor must be >= 0".to_string(),
                source: Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "bad factor",
                )),
            });
        }
        let conn = self.pool.get().map_err(map_pool_err)?;
        let now = Utc::now().to_rfc3339();
        let rows = match edge_type {
            Some(kind) => conn
                .execute(
                    "UPDATE bullet_edges SET \
                     weight = MIN(1.0, MAX(0.0, weight * ?1)), updated_at = ?2 \
                     WHERE edge_type = ?3",
                    params![factor, now, kind.as_str()],
                )
                .map_err(map_sqlite_err)?,
            None => conn
                .execute(
                    "UPDATE bullet_edges SET \
                     weight = MIN(1.0, MAX(0.0, weight * ?1)), updated_at = ?2",
                    params![factor, now],
                )
                .map_err(map_sqlite_err)?,
        };
        Ok(rows)
    }

    /// Delete every edge incident to *bullet_id* (cascade cleanup).
    pub fn delete_by_bullet(&self, bullet_id: &str) -> Result<usize> {
        let conn = self.pool.get().map_err(map_pool_err)?;
        let rows = conn
            .execute(
                "DELETE FROM bullet_edges WHERE from_id = ?1 OR to_id = ?1",
                params![bullet_id],
            )
            .map_err(map_sqlite_err)?;
        Ok(rows)
    }

    // -- reads ----------------------------------------------------------

    /// Return the stored weight (or 0.0 if the edge is absent).
    pub fn get_weight(
        &self,
        from_id: &str,
        to_id: &str,
        edge_type: EdgeType,
    ) -> Result<f64> {
        let conn = self.pool.get().map_err(map_pool_err)?;
        let mut stmt = conn
            .prepare(
                "SELECT weight FROM bullet_edges \
                 WHERE from_id = ?1 AND to_id = ?2 AND edge_type = ?3",
            )
            .map_err(map_sqlite_err)?;
        let weight: Option<f64> = stmt
            .query_row(
                params![from_id, to_id, edge_type.as_str()],
                |row| row.get::<_, f64>(0),
            )
            .ok();
        Ok(weight.unwrap_or(0.0))
    }

    /// Return every edge leaving *from_id*.
    pub fn out_edges(&self, from_id: &str) -> Result<Vec<BulletEdge>> {
        self.query_edges(
            "SELECT from_id, to_id, edge_type, weight, updated_at \
             FROM bullet_edges WHERE from_id = ?1",
            from_id,
        )
    }

    /// Return every edge entering *to_id*.
    pub fn in_edges(&self, to_id: &str) -> Result<Vec<BulletEdge>> {
        self.query_edges(
            "SELECT from_id, to_id, edge_type, weight, updated_at \
             FROM bullet_edges WHERE to_id = ?1",
            to_id,
        )
    }

    /// Total number of incident edges (in + out).
    pub fn degree(&self, bullet_id: &str) -> Result<u64> {
        let conn = self.pool.get().map_err(map_pool_err)?;
        let mut stmt = conn
            .prepare(
                "SELECT COUNT(*) FROM bullet_edges \
                 WHERE from_id = ?1 OR to_id = ?1",
            )
            .map_err(map_sqlite_err)?;
        let count: u64 = stmt
            .query_row(params![bullet_id], |row| row.get::<_, i64>(0))
            .map_err(map_sqlite_err)? as u64;
        Ok(count)
    }

    /// Return every edge in the store (diagnostic helper).
    pub fn all_edges(&self) -> Result<Vec<BulletEdge>> {
        let conn = self.pool.get().map_err(map_pool_err)?;
        let mut stmt = conn
            .prepare(
                "SELECT from_id, to_id, edge_type, weight, updated_at \
                 FROM bullet_edges",
            )
            .map_err(map_sqlite_err)?;
        let rows = stmt
            .query_map([], row_to_edge)
            .map_err(map_sqlite_err)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(map_sqlite_err)?);
        }
        Ok(out)
    }

    fn query_edges(&self, sql: &str, id: &str) -> Result<Vec<BulletEdge>> {
        let conn = self.pool.get().map_err(map_pool_err)?;
        let mut stmt = conn.prepare(sql).map_err(map_sqlite_err)?;
        let rows = stmt
            .query_map(params![id], row_to_edge)
            .map_err(map_sqlite_err)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(map_sqlite_err)?);
        }
        Ok(out)
    }
}

fn row_to_edge(row: &rusqlite::Row<'_>) -> rusqlite::Result<BulletEdge> {
    let from_id: String = row.get(0)?;
    let to_id: String = row.get(1)?;
    let type_str: String = row.get(2)?;
    let weight: f64 = row.get(3)?;
    let updated_str: String = row.get(4)?;
    let updated_at = DateTime::parse_from_rfc3339(&updated_str)
        .map(|dt| dt.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now());
    let edge_type = EdgeType::parse_str(&type_str).unwrap_or(EdgeType::Supersedes);
    Ok(BulletEdge {
        from_id,
        to_id,
        edge_type,
        weight,
        updated_at,
    })
}

fn map_pool_err(e: r2d2::Error) -> MemoryError {
    MemoryError::StorageError {
        message: format!("SQLite pool error: {e}"),
        source: Box::new(e),
    }
}

fn map_sqlite_err(e: rusqlite::Error) -> MemoryError {
    MemoryError::StorageError {
        message: format!("SQLite error: {e}"),
        source: Box::new(e),
    }
}

// ---------------------------------------------------------------------------
// Edge-writing helpers (pure glue; callable from multiple writer paths)
// ---------------------------------------------------------------------------

/// Record an `old → new` Supersede edge with weight 1.0. Returns `Ok(None)`
/// when the IDs are equal or empty (no edge written).
///
/// Exposed as a free function so it can be invoked both from the Curator's
/// own Supersede code path and from R094's Idle Orchestrator Curator
/// executor without coupling the two implementations.
pub fn write_supersedes_edge(
    store: &SqliteEdgeStore,
    old_id: &str,
    new_id: &str,
) -> Result<Option<BulletEdge>> {
    if old_id.is_empty() || new_id.is_empty() || old_id == new_id {
        return Ok(None);
    }
    let edge = store.upsert_edge(old_id, new_id, EdgeType::Supersedes, 1.0)?;
    Ok(Some(edge))
}

/// Increment `co_recalled_with` edges for every unordered pair in
/// *bullet_ids* (both directions). Returns the total number of pair writes.
pub fn record_co_recall(
    store: &SqliteEdgeStore,
    bullet_ids: &[String],
    delta: f64,
    max_weight: f64,
) -> Result<usize> {
    // Dedup while preserving first-seen order.
    let mut seen: HashSet<String> = HashSet::new();
    let mut unique: Vec<&str> = Vec::new();
    for bid in bullet_ids {
        if bid.is_empty() || !seen.insert(bid.clone()) {
            continue;
        }
        unique.push(bid.as_str());
    }
    if unique.len() < 2 {
        return Ok(0);
    }
    let mut count = 0;
    for i in 0..unique.len() {
        for j in (i + 1)..unique.len() {
            store.increment_weight(
                unique[i],
                unique[j],
                EdgeType::CoRecalledWith,
                delta,
                max_weight,
            )?;
            store.increment_weight(
                unique[j],
                unique[i],
                EdgeType::CoRecalledWith,
                delta,
                max_weight,
            )?;
            count += 2;
        }
    }
    Ok(count)
}

/// Recompute `derived_from` edges from `BulletMetadata.sources` Jaccard
/// overlap. Pure function — the caller (typically R094's IdleOrchestrator)
/// decides when to run it. Returns the number of edges written.
pub fn recompute_derived_from_edges(
    store: &SqliteEdgeStore,
    bullets: &[(String, Vec<SourceRef>)],
    min_weight: f64,
) -> Result<usize> {
    // Precompute source key sets once.
    let keys: Vec<(String, HashSet<(String, u32)>)> = bullets
        .iter()
        .filter(|(id, _)| !id.is_empty())
        .map(|(id, sources)| {
            let set: HashSet<(String, u32)> = sources
                .iter()
                .map(|s| (s.conversation_id.clone(), s.turn_offset))
                .collect();
            (id.clone(), set)
        })
        .collect();

    let mut count = 0;
    for i in 0..keys.len() {
        if keys[i].1.is_empty() {
            continue;
        }
        for j in (i + 1)..keys.len() {
            if keys[j].1.is_empty() || keys[i].0 == keys[j].0 {
                continue;
            }
            let inter = keys[i].1.intersection(&keys[j].1).count();
            if inter == 0 {
                continue;
            }
            let union = keys[i].1.union(&keys[j].1).count();
            let w = inter as f64 / union as f64;
            if w <= min_weight {
                continue;
            }
            store.upsert_edge(&keys[i].0, &keys[j].0, EdgeType::DerivedFrom, w)?;
            store.upsert_edge(&keys[j].0, &keys[i].0, EdgeType::DerivedFrom, w)?;
            count += 2;
        }
    }
    Ok(count)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn new_store() -> SqliteEdgeStore {
        SqliteEdgeStore::new("").expect("in-memory store")
    }

    // --- pure helpers ------------------------------------------------------

    #[test]
    fn clamp_weight_in_range() {
        assert_eq!(clamp_weight(0.5), 0.5);
        assert_eq!(clamp_weight(-1.0), 0.0);
        assert_eq!(clamp_weight(2.5), 1.0);
    }

    #[test]
    fn adamic_adar_handles_zero_degree() {
        let w = adamic_adar_weight(1.0, 0);
        assert!(w > 0.0 && w.is_finite());
    }

    #[test]
    fn adamic_adar_decreases_with_degree() {
        let w_low = adamic_adar_weight(1.0, 1);
        let w_high = adamic_adar_weight(1.0, 100);
        assert!(w_low > w_high);
    }

    fn test_source(conv: &str, offset: u32) -> SourceRef {
        SourceRef {
            conversation_id: conv.to_string(),
            turn_hash: SourceRef::compute_turn_hash(&format!("{conv}:{offset}")),
            turn_offset: offset,
            timestamp: Utc::now(),
            role: "assistant".to_string(),
        }
    }

    #[test]
    fn jaccard_basic_cases() {
        let a = vec![test_source("c1", 0), test_source("c1", 1)];
        let b = vec![test_source("c1", 0), test_source("c2", 0)];
        let j = compute_sources_jaccard(&a, &b);
        assert!((j - 1.0 / 3.0).abs() < 1e-9);
        assert_eq!(compute_sources_jaccard(&[], &b), 0.0);
        assert_eq!(compute_sources_jaccard(&a, &[]), 0.0);
    }

    // --- CRUD --------------------------------------------------------------

    #[test]
    fn upsert_and_read_back() {
        let s = new_store();
        let e = s
            .upsert_edge("a", "b", EdgeType::Supersedes, 0.8)
            .expect("upsert");
        assert!((e.weight - 0.8).abs() < 1e-9);
        assert!(
            (s.get_weight("a", "b", EdgeType::Supersedes).unwrap() - 0.8).abs() < 1e-9
        );
    }

    #[test]
    fn upsert_replaces() {
        let s = new_store();
        s.upsert_edge("a", "b", EdgeType::Supersedes, 0.3).unwrap();
        s.upsert_edge("a", "b", EdgeType::Supersedes, 0.9).unwrap();
        assert_eq!(s.all_edges().unwrap().len(), 1);
        let w = s.get_weight("a", "b", EdgeType::Supersedes).unwrap();
        assert!((w - 0.9).abs() < 1e-9);
    }

    #[test]
    fn upsert_clamps_weight() {
        let s = new_store();
        s.upsert_edge("a", "b", EdgeType::Supersedes, 2.5).unwrap();
        assert_eq!(s.get_weight("a", "b", EdgeType::Supersedes).unwrap(), 1.0);
        s.upsert_edge("a", "b", EdgeType::Supersedes, -0.5).unwrap();
        assert_eq!(s.get_weight("a", "b", EdgeType::Supersedes).unwrap(), 0.0);
    }

    #[test]
    fn upsert_rejects_self_loop() {
        let s = new_store();
        assert!(s.upsert_edge("a", "a", EdgeType::Supersedes, 1.0).is_err());
    }

    #[test]
    fn upsert_rejects_empty_id() {
        let s = new_store();
        assert!(s.upsert_edge("", "b", EdgeType::Supersedes, 1.0).is_err());
        assert!(s.upsert_edge("a", "", EdgeType::Supersedes, 1.0).is_err());
    }

    #[test]
    fn increment_weight_accumulates_and_caps() {
        let s = new_store();
        for _ in 0..15 {
            s.increment_weight("a", "b", EdgeType::CoRecalledWith, 0.1, 1.0)
                .unwrap();
        }
        let w = s
            .get_weight("a", "b", EdgeType::CoRecalledWith)
            .unwrap();
        assert!((w - 1.0).abs() < 1e-9);
    }

    #[test]
    fn decay_all_multiplies() {
        let s = new_store();
        s.upsert_edge("a", "b", EdgeType::CoRecalledWith, 1.0)
            .unwrap();
        s.upsert_edge("c", "d", EdgeType::Supersedes, 0.8).unwrap();
        let n = s.decay_all(0.5, None).unwrap();
        assert_eq!(n, 2);
        assert!(
            (s.get_weight("a", "b", EdgeType::CoRecalledWith)
                .unwrap()
                - 0.5)
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn decay_all_by_type_filters() {
        let s = new_store();
        s.upsert_edge("a", "b", EdgeType::CoRecalledWith, 0.8)
            .unwrap();
        s.upsert_edge("c", "d", EdgeType::Supersedes, 0.8).unwrap();
        s.decay_all(0.5, Some(EdgeType::CoRecalledWith)).unwrap();
        let co = s.get_weight("a", "b", EdgeType::CoRecalledWith).unwrap();
        let sup = s.get_weight("c", "d", EdgeType::Supersedes).unwrap();
        assert!((co - 0.4).abs() < 1e-9);
        assert!((sup - 0.8).abs() < 1e-9);
    }

    #[test]
    fn out_and_in_edges() {
        let s = new_store();
        s.upsert_edge("a", "b", EdgeType::Supersedes, 1.0).unwrap();
        s.upsert_edge("a", "c", EdgeType::DerivedFrom, 0.5).unwrap();
        s.upsert_edge("d", "a", EdgeType::CoRecalledWith, 0.3)
            .unwrap();

        let out = s.out_edges("a").unwrap();
        let in_ = s.in_edges("a").unwrap();
        let out_ids: HashSet<&str> = out.iter().map(|e| e.to_id.as_str()).collect();
        let in_ids: HashSet<&str> = in_.iter().map(|e| e.from_id.as_str()).collect();
        assert_eq!(out_ids, HashSet::from(["b", "c"]));
        assert_eq!(in_ids, HashSet::from(["d"]));
    }

    #[test]
    fn degree_counts_both_directions() {
        let s = new_store();
        s.upsert_edge("a", "b", EdgeType::Supersedes, 1.0).unwrap();
        s.upsert_edge("c", "a", EdgeType::Supersedes, 1.0).unwrap();
        assert_eq!(s.degree("a").unwrap(), 2);
    }

    #[test]
    fn delete_by_bullet_cascades() {
        let s = new_store();
        s.upsert_edge("a", "b", EdgeType::Supersedes, 1.0).unwrap();
        s.upsert_edge("b", "c", EdgeType::DerivedFrom, 0.5).unwrap();
        s.upsert_edge("a", "c", EdgeType::CoRecalledWith, 0.3)
            .unwrap();
        let n = s.delete_by_bullet("b").unwrap();
        assert_eq!(n, 2);
        let remaining: Vec<(String, String)> = s
            .all_edges()
            .unwrap()
            .into_iter()
            .map(|e| (e.from_id, e.to_id))
            .collect();
        assert_eq!(remaining, vec![("a".into(), "c".into())]);
    }

    // --- Supersede / co-recall helpers -------------------------------------

    #[test]
    fn write_supersedes_edge_basic() {
        let s = new_store();
        let edge = write_supersedes_edge(&s, "old", "new")
            .unwrap()
            .expect("edge");
        assert_eq!(edge.edge_type, EdgeType::Supersedes);
        assert!((edge.weight - 1.0).abs() < 1e-9);
    }

    #[test]
    fn write_supersedes_edge_noop_on_self_loop() {
        let s = new_store();
        assert!(write_supersedes_edge(&s, "a", "a").unwrap().is_none());
        assert_eq!(write_supersedes_edge(&s, "", "b").unwrap(), None);
        assert_eq!(write_supersedes_edge(&s, "a", "").unwrap(), None);
    }

    #[test]
    fn record_co_recall_pairs() {
        let s = new_store();
        let ids = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let n = record_co_recall(&s, &ids, 0.1, 1.0).unwrap();
        assert_eq!(n, 6);
        let w = s.get_weight("a", "b", EdgeType::CoRecalledWith).unwrap();
        assert!((w - 0.1).abs() < 1e-9);
    }

    #[test]
    fn record_co_recall_singleton_noop() {
        let s = new_store();
        let ids = vec!["a".to_string()];
        assert_eq!(record_co_recall(&s, &ids, 0.1, 1.0).unwrap(), 0);
        assert!(s.all_edges().unwrap().is_empty());
    }

    #[test]
    fn recompute_derived_from_jaccard() {
        let s = new_store();
        let bullets = vec![
            ("b1".to_string(), vec![test_source("c1", 0), test_source("c1", 1)]),
            ("b2".to_string(), vec![test_source("c1", 0), test_source("c2", 0)]),
            ("b3".to_string(), vec![test_source("c9", 0)]),
        ];
        let n = recompute_derived_from_edges(&s, &bullets, 0.0).unwrap();
        assert_eq!(n, 2); // only b1 ↔ b2
        let w = s.get_weight("b1", "b2", EdgeType::DerivedFrom).unwrap();
        assert!((w - 1.0 / 3.0).abs() < 1e-9);
    }

    // --- shared-schema with Python ----------------------------------------

    #[test]
    fn schema_migration_is_idempotent() {
        // Opening twice must not error.
        let path = tempfile::NamedTempFile::new().unwrap();
        let p = path.path().to_str().unwrap().to_string();
        drop(path); // close the file; we just wanted a filename
        let s1 = SqliteEdgeStore::new(&p).unwrap();
        s1.upsert_edge("a", "b", EdgeType::Supersedes, 1.0).unwrap();
        // Second open on the same file must succeed and see the row.
        let s2 = SqliteEdgeStore::new(&p).unwrap();
        assert_eq!(
            s2.get_weight("a", "b", EdgeType::Supersedes).unwrap(),
            1.0
        );
    }
}
