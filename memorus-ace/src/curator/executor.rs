//! Consolidate executor — convert a [`ConsolidateResult`] into store side effects.
//!
//! Given the output of [`Curator::consolidate_corpus`], this module applies:
//!
//! * `merge_groups`  -> Supersede each group into the survivor bullet
//!   (highest `recall_count`, tie broken by latest `created_at`). Sources
//!   are merged via [`merge_sources`].
//! * `redundant_ids` -> Soft delete (sets `deleted_at` metadata; never
//!   physically removes the record).
//! * `conflicts`     -> Three-tier triage:
//!   - confidence >= `auto_supersede_min_confidence` -> auto Supersede
//!   - `review_queue_min_confidence` <= confidence < auto_supersede
//!     -> append to `.ace/review_queue.jsonl` with a pre-generated
//!     `memorus review <id>` hint
//!   - below that -> set `conflict_with: [id]` on both bullets'
//!     metadata (retrieval downweight)
//!
//! All adapter calls go through [`MemoryAdapter`] so the executor stays
//! backend-agnostic and STORY-R096's graph-edge hook can be layered on
//! without touching this file.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

use chrono::{DateTime, Timelike, Utc};
use memorus_core::config::ConsolidateConfig;
use memorus_core::models::{BulletMetadata, SourceRef, merge_sources};
use tracing::{debug, error, warn};
use uuid::Uuid;

use super::conflict::ConflictType;
use super::{ConsolidateResult, MergeGroup};

// ---------------------------------------------------------------------------
// Adapter trait and report types
// ---------------------------------------------------------------------------

/// Backend-agnostic shape of the operations the executor performs.
///
/// Implementations must be idempotent: `get_bullet` for an already-deleted
/// id returns `None`, and the executor skips without error.
pub trait MemoryAdapter {
    fn get_bullet(&self, id: &Uuid) -> Option<BulletMetadata>;

    /// Replace the bullet's sources, `updated_at`, and other metadata
    /// merges. Missing bullets are silently skipped (best effort).
    fn update_metadata(&self, id: &Uuid, patch: MetadataPatch);

    /// Set `metadata.deleted_at` to mark the bullet as soft-deleted.
    fn mark_deleted(&self, id: &Uuid, when: DateTime<Utc>);
}

/// Fields the executor may patch on a bullet. All are optional.
#[derive(Debug, Clone, Default)]
pub struct MetadataPatch {
    pub sources: Option<Vec<SourceRef>>,
    pub supersedes: Option<Vec<Uuid>>,
    pub superseded_by: Option<Uuid>,
    pub conflict_with: Option<Vec<Uuid>>,
    pub conflict_resolution: Option<ConflictResolutionInfo>,
    pub updated_at: Option<DateTime<Utc>>,
}

/// Audit trail of an auto-resolved conflict.
#[derive(Debug, Clone)]
pub struct ConflictResolutionInfo {
    pub conflict_type: ConflictType,
    pub reason: String,
    pub confidence: f64,
    pub resolved_at: DateTime<Utc>,
}

/// Summary of a single executor run. Used for `.ace/log.md`.
#[derive(Debug, Clone, Default)]
pub struct ExecutionReport {
    pub merged_groups: usize,
    pub merged_bullets_total: usize,
    pub soft_deleted: usize,
    pub auto_supersede: usize,
    pub queued_for_review: usize,
    pub marked_conflict: usize,
    pub duration_seconds: f64,
    pub errors: Vec<String>,
}

impl ExecutionReport {
    /// Render as Karpathy-style `.ace/log.md` block. Output matches the
    /// Python side byte-for-byte (apart from timestamp formatting which
    /// uses RFC3339 with second precision, same as Python).
    pub fn to_log_block(&self, timestamp: DateTime<Utc>) -> String {
        let ts = timestamp
            .with_nanosecond(0)
            .unwrap_or(timestamp)
            .format("%Y-%m-%dT%H:%M:%SZ");
        format!(
            "## {ts} consolidate\n\
             merged: {mg} groups ({mb} bullets -> {mg})\n\
             soft-deleted: {sd}\n\
             auto-supersede: {au}\n\
             queued-for-review: {qr}\n\
             marked-conflict: {mc}\n\
             duration: {dur:.1}s\n",
            ts = ts,
            mg = self.merged_groups,
            mb = self.merged_bullets_total,
            sd = self.soft_deleted,
            au = self.auto_supersede,
            qr = self.queued_for_review,
            mc = self.marked_conflict,
            dur = self.duration_seconds,
        )
    }
}

// ---------------------------------------------------------------------------
// Executor
// ---------------------------------------------------------------------------

/// Applies a [`ConsolidateResult`] to a memory store via [`MemoryAdapter`].
pub struct ConsolidateExecutor<'a, A: MemoryAdapter> {
    adapter: &'a A,
    config: &'a ConsolidateConfig,
}

impl<'a, A: MemoryAdapter> ConsolidateExecutor<'a, A> {
    pub fn new(adapter: &'a A, config: &'a ConsolidateConfig) -> Self {
        Self { adapter, config }
    }

    /// Apply all three kinds of effects and return a summary.
    pub fn execute(&self, result: &ConsolidateResult) -> ExecutionReport {
        let mut report = ExecutionReport::default();

        // 1. merge_groups -> Supersede
        for group in &result.merge_groups {
            report.merged_bullets_total += group.bullet_ids.len();
            match self.execute_merge(group) {
                Ok(true) => report.merged_groups += 1,
                Ok(false) => {}
                Err(e) => {
                    error!("executor: merge failed: {e}");
                    report.errors.push(format!("merge: {e}"));
                }
            }
        }

        // 2. redundant_ids -> soft delete
        let now = Utc::now();
        for id in &result.redundant_ids {
            if self.soft_delete(id, now) {
                report.soft_deleted += 1;
            }
        }

        // 3. conflicts -> three-tier triage
        let auto_min = self.config.conflict.auto_supersede_min_confidence;
        let review_min = self.config.conflict.review_queue_min_confidence;
        for conflict in &result.conflicts {
            let confidence = conflict_confidence(conflict);
            // Only auto-supersede when BOTH sides are identified. A `None`
            // candidate_id (e.g. a live-ingest candidate not yet persisted)
            // means we cannot safely pick a survivor, so we never take the
            // destructive action and defer to review instead.
            if confidence >= auto_min && conflict.candidate_id.is_some() {
                match self.auto_supersede_conflict(conflict, confidence) {
                    Ok(true) => report.auto_supersede += 1,
                    Ok(false) => {}
                    Err(e) => {
                        error!("executor: auto_supersede failed: {e}");
                        report.errors.push(format!("conflict: {e}"));
                    }
                }
            } else if confidence >= review_min {
                self.enqueue_review(conflict, confidence);
                report.queued_for_review += 1;
            } else {
                self.mark_conflict_with(conflict);
                report.marked_conflict += 1;
            }
        }

        report
    }

    // ----- merge groups ------------------------------------------------

    fn execute_merge(
        &self,
        group: &MergeGroup,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        let mut records: Vec<BulletMetadata> = group
            .bullet_ids
            .iter()
            .filter_map(|id| self.adapter.get_bullet(id))
            .collect();
        if records.len() < 2 {
            debug!(
                "execute_merge: only {} live bullets, skipping",
                records.len()
            );
            return Ok(false);
        }

        let winner_idx = pick_winner_idx(&records);
        let winner = records.remove(winner_idx);
        let losers = records;

        let mut merged_sources = winner.sources.clone();
        for loser in &losers {
            merged_sources = merge_sources(&merged_sources, &loser.sources);
        }

        let now = Utc::now();
        let loser_ids: Vec<Uuid> = losers.iter().map(|l| l.id).collect();
        self.adapter.update_metadata(
            &winner.id,
            MetadataPatch {
                sources: Some(merged_sources),
                supersedes: Some(loser_ids.clone()),
                updated_at: Some(now),
                ..Default::default()
            },
        );
        for loser_id in &loser_ids {
            self.adapter.update_metadata(
                loser_id,
                MetadataPatch {
                    superseded_by: Some(winner.id),
                    updated_at: Some(now),
                    ..Default::default()
                },
            );
            self.adapter.mark_deleted(loser_id, now);
        }
        Ok(true)
    }

    // ----- soft delete -------------------------------------------------

    fn soft_delete(&self, id: &Uuid, when: DateTime<Utc>) -> bool {
        if self.adapter.get_bullet(id).is_none() {
            debug!("soft_delete: {id} already gone");
            return false;
        }
        self.adapter.mark_deleted(id, when);
        true
    }

    // ----- conflict triage ---------------------------------------------

    fn auto_supersede_conflict(
        &self,
        conflict: &super::conflict::ConflictInfo,
        confidence: f64,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        // Both sides must be resolvable so the survivor is chosen on merit
        // rather than by which bullet happened to be the "b" side. The dispatch
        // layer already gates on candidate_id.is_some(); re-check defensively.
        let candidate_id = match conflict.candidate_id {
            Some(id) => id,
            None => return Ok(false),
        };
        let a = match self.adapter.get_bullet(&candidate_id) {
            Some(a) => a,
            None => return Ok(false),
        };
        let b = match self.adapter.get_bullet(&conflict.existing_id) {
            Some(b) => b,
            None => return Ok(false),
        };

        // Delete ONLY the loser; the more authoritative bullet always survives.
        let loser_id = pick_conflict_loser(&a, &b, &conflict.conflict_type);
        let now = Utc::now();
        self.adapter.update_metadata(
            &loser_id,
            MetadataPatch {
                conflict_resolution: Some(ConflictResolutionInfo {
                    conflict_type: conflict.conflict_type.clone(),
                    reason: conflict.reason.clone(),
                    confidence,
                    resolved_at: now,
                }),
                updated_at: Some(now),
                ..Default::default()
            },
        );
        self.adapter.mark_deleted(&loser_id, now);
        Ok(true)
    }

    fn enqueue_review(
        &self,
        conflict: &super::conflict::ConflictInfo,
        confidence: f64,
    ) {
        let path = Path::new(&self.config.review_queue_path);
        if let Some(parent) = path.parent() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                warn!(
                    "enqueue_review: cannot create {}: {e} -> fallback mark",
                    parent.display()
                );
                self.mark_conflict_with(conflict);
                return;
            }
        }

        let row = serde_json::json!({
            "a_id": conflict.candidate_id.map(|u| u.to_string()),
            "b_id": conflict.existing_id.to_string(),
            "a_content": conflict.candidate_content,
            "b_content": conflict.existing_content,
            "similarity": conflict.similarity,
            "conflict_type": conflict.conflict_type.as_wire_str(),
            "reason": conflict.reason,
            "confidence": confidence,
            "enqueued_at": Utc::now().to_rfc3339(),
            "hint": format!("memorus review {}", conflict.existing_id),
        });

        let line = match serde_json::to_string(&row) {
            Ok(s) => s,
            Err(e) => {
                warn!("enqueue_review: serialize failed: {e}");
                self.mark_conflict_with(conflict);
                return;
            }
        };

        match OpenOptions::new().create(true).append(true).open(path) {
            Ok(mut fp) => {
                if let Err(e) = writeln!(fp, "{line}") {
                    warn!(
                        "enqueue_review: write failed {}: {e} -> fallback",
                        path.display()
                    );
                    self.mark_conflict_with(conflict);
                }
            }
            Err(e) => {
                warn!(
                    "enqueue_review: open failed {}: {e} -> fallback",
                    path.display()
                );
                self.mark_conflict_with(conflict);
            }
        }
    }

    fn mark_conflict_with(&self, conflict: &super::conflict::ConflictInfo) {
        let now = Utc::now();
        let b_id = conflict.existing_id;
        match conflict.candidate_id {
            Some(a_id) => {
                // Mark each side as conflicting with the OTHER (never itself).
                if self.adapter.get_bullet(&a_id).is_some() {
                    self.adapter.update_metadata(
                        &a_id,
                        MetadataPatch {
                            conflict_with: Some(vec![b_id]),
                            updated_at: Some(now),
                            ..Default::default()
                        },
                    );
                }
                if self.adapter.get_bullet(&b_id).is_some() {
                    self.adapter.update_metadata(
                        &b_id,
                        MetadataPatch {
                            conflict_with: Some(vec![a_id]),
                            updated_at: Some(now),
                            ..Default::default()
                        },
                    );
                }
            }
            None => {
                // a-side unknown: do not emit a self-referential patch.
                warn!(
                    "mark_conflict_with: candidate_id absent for existing {b_id}; \
                     skipping conflict_with patch"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Pick the survivor of a group: highest `recall_count`, tie-broken by
/// the most recent `created_at`. Panics if slice is empty (caller
/// guarantees len >= 2).
fn pick_winner_idx(records: &[BulletMetadata]) -> usize {
    let mut best_idx = 0;
    for (i, rec) in records.iter().enumerate().skip(1) {
        let best = &records[best_idx];
        if rec.recall_count > best.recall_count
            || (rec.recall_count == best.recall_count && rec.created_at > best.created_at)
        {
            best_idx = i;
        }
    }
    best_idx
}

/// Pick the bullet to delete (the "loser") in a two-way conflict. The survivor
/// is the more authoritative bullet, chosen on merit so the outcome never
/// depends on which side happened to be `existing_id`.
///
/// Policy:
/// * Anchor-mismatch: the `Stale` side loses to the `Verified` side.
/// * Otherwise (and for ambiguous anchor states): the bullet with the higher
///   `recall_count` survives, ties broken by the more recent `created_at`
///   (mirrors [`pick_winner_idx`]); the other is the loser.
fn pick_conflict_loser(
    a: &BulletMetadata,
    b: &BulletMetadata,
    conflict_type: &ConflictType,
) -> Uuid {
    use memorus_core::models::VerifiedStatus;
    if matches!(conflict_type, ConflictType::AnchorMismatch) {
        match (a.verified_status, b.verified_status) {
            (Some(VerifiedStatus::Stale), Some(VerifiedStatus::Verified)) => return a.id,
            (Some(VerifiedStatus::Verified), Some(VerifiedStatus::Stale)) => return b.id,
            _ => {}
        }
    }
    // a survives iff it strictly out-ranks b on (recall_count, created_at).
    let a_wins = (a.recall_count, a.created_at) > (b.recall_count, b.created_at);
    if a_wins { b.id } else { a.id }
}

/// Derive a [0,1] confidence for a detected conflict.
/// Mirrors Python's `_conflict_confidence`.
pub fn conflict_confidence(c: &super::conflict::ConflictInfo) -> f64 {
    let base = c.similarity.clamp(0.0, 1.0);
    let weight = match c.conflict_type {
        ConflictType::Negation => 1.0,
        ConflictType::Contradiction => 0.95,
        ConflictType::ValueDifference => 0.9,
        // STORY-R104: anchor_mismatch is a strong drift signal (one side
        // explicitly Stale, the other Verified). Score on par with negation.
        ConflictType::AnchorMismatch => 1.0,
    };
    (base * weight * 1_000_000.0).round() / 1_000_000.0
}

/// Append one consolidate block to `.ace/log.md`, creating parent dirs.
pub fn append_consolidate_log(
    log_path: impl AsRef<Path>,
    report: &ExecutionReport,
    timestamp: DateTime<Utc>,
) {
    let path = log_path.as_ref();
    if let Some(parent) = path.parent() {
        if let Err(e) = std::fs::create_dir_all(parent) {
            warn!(
                "append_consolidate_log: cannot create {}: {e}",
                parent.display()
            );
            return;
        }
    }
    let block = report.to_log_block(timestamp);
    match OpenOptions::new().create(true).append(true).open(path) {
        Ok(mut fp) => {
            // Separator newline if the file has content already
            if let Ok(meta) = std::fs::metadata(path) {
                if meta.len() > 0 {
                    let _ = writeln!(fp);
                }
            }
            if let Err(e) = fp.write_all(block.as_bytes()) {
                warn!("append_consolidate_log: write failed: {e}");
            }
        }
        Err(e) => warn!("append_consolidate_log: open failed: {e}"),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use chrono::TimeZone;

    use super::*;
    use crate::curator::conflict::{ConflictInfo, ConflictType};

    // -- Fake store ---------------------------------------------------------

    struct FakeStore {
        records: RefCell<Vec<BulletMetadata>>,
        updates: RefCell<Vec<(Uuid, MetadataPatch)>>,
        deletes: RefCell<Vec<(Uuid, DateTime<Utc>)>>,
    }

    impl FakeStore {
        fn new() -> Self {
            Self {
                records: RefCell::new(Vec::new()),
                updates: RefCell::new(Vec::new()),
                deletes: RefCell::new(Vec::new()),
            }
        }

        fn add(&self, rec: BulletMetadata) {
            self.records.borrow_mut().push(rec);
        }
    }

    impl MemoryAdapter for FakeStore {
        fn get_bullet(&self, id: &Uuid) -> Option<BulletMetadata> {
            self.records
                .borrow()
                .iter()
                .find(|b| b.id == *id)
                .cloned()
        }

        fn update_metadata(&self, id: &Uuid, patch: MetadataPatch) {
            self.updates.borrow_mut().push((*id, patch));
        }

        fn mark_deleted(&self, id: &Uuid, when: DateTime<Utc>) {
            self.deletes.borrow_mut().push((*id, when));
        }
    }

    fn mk(content: &str, recall: u32, secs: i64) -> BulletMetadata {
        let mut b = BulletMetadata::new(content.to_string());
        b.recall_count = recall;
        b.created_at = Utc
            .with_ymd_and_hms(2026, 1, 1, 0, 0, 0)
            .unwrap()
            + chrono::Duration::seconds(secs);
        b
    }

    // -- merge_groups -------------------------------------------------------

    #[test]
    fn test_merge_group_picks_highest_recall() {
        let store = FakeStore::new();
        let a = mk("a", 1, 0);
        let b = mk("b", 5, 10);
        let a_id = a.id;
        let b_id = b.id;
        store.add(a);
        store.add(b);

        let cfg = ConsolidateConfig::default();
        let result = ConsolidateResult {
            merge_groups: vec![MergeGroup {
                bullet_ids: vec![a_id, b_id],
                max_similarity: 0.9,
            }],
            ..Default::default()
        };
        let exec = ConsolidateExecutor::new(&store, &cfg);
        let report = exec.execute(&result);
        assert_eq!(report.merged_groups, 1);
        // a was the lower-recall side → deleted
        let deleted: Vec<Uuid> = store
            .deletes
            .borrow()
            .iter()
            .map(|(id, _)| *id)
            .collect();
        assert!(deleted.contains(&a_id));
        assert!(!deleted.contains(&b_id));
    }

    #[test]
    fn test_merge_group_single_live_is_noop() {
        let store = FakeStore::new();
        let a = mk("a", 1, 0);
        let missing = Uuid::new_v4();
        let a_id = a.id;
        store.add(a);

        let cfg = ConsolidateConfig::default();
        let result = ConsolidateResult {
            merge_groups: vec![MergeGroup {
                bullet_ids: vec![a_id, missing],
                max_similarity: 0.9,
            }],
            ..Default::default()
        };
        let exec = ConsolidateExecutor::new(&store, &cfg);
        let report = exec.execute(&result);
        assert_eq!(report.merged_groups, 0);
        assert!(report.errors.is_empty());
    }

    // -- soft delete --------------------------------------------------------

    #[test]
    fn test_soft_delete_counts_only_live() {
        let store = FakeStore::new();
        let a = mk("a", 0, 0);
        let a_id = a.id;
        store.add(a);
        let missing = Uuid::new_v4();

        let cfg = ConsolidateConfig::default();
        let result = ConsolidateResult {
            redundant_ids: vec![a_id, missing],
            ..Default::default()
        };
        let exec = ConsolidateExecutor::new(&store, &cfg);
        let report = exec.execute(&result);
        assert_eq!(report.soft_deleted, 1);
        let deleted_ids: Vec<Uuid> = store
            .deletes
            .borrow()
            .iter()
            .map(|(id, _)| *id)
            .collect();
        assert_eq!(deleted_ids, vec![a_id]);
    }

    // -- conflict triage ----------------------------------------------------

    fn mk_conflict(sim: f64, a: &BulletMetadata, b: &BulletMetadata) -> ConflictInfo {
        ConflictInfo {
            candidate_content: a.content.clone(),
            candidate_id: Some(a.id),
            existing_id: b.id,
            existing_content: b.content.clone(),
            similarity: sim,
            conflict_type: ConflictType::Negation,
            reason: "neg".into(),
        }
    }

    #[test]
    fn test_auto_supersede_deletes_loser_not_survivor() {
        // a is weaker (recall 0) than b (recall 2): auto-supersede must delete
        // the weaker bullet and keep the stronger one — never delete blindly.
        let store = FakeStore::new();
        let a = mk("aaa", 0, 0);
        let b = mk("bbb", 2, 0);
        let a_id = a.id;
        let b_id = b.id;
        store.add(a.clone());
        store.add(b.clone());

        let cfg = ConsolidateConfig::default();
        let result = ConsolidateResult {
            conflicts: vec![mk_conflict(0.9, &a, &b)],
            ..Default::default()
        };
        let exec = ConsolidateExecutor::new(&store, &cfg);
        let report = exec.execute(&result);
        assert_eq!(report.auto_supersede, 1);
        let deleted_ids: Vec<Uuid> = store
            .deletes
            .borrow()
            .iter()
            .map(|(id, _)| *id)
            .collect();
        assert!(deleted_ids.contains(&a_id), "weaker bullet (a) should be deleted");
        assert!(!deleted_ids.contains(&b_id), "stronger bullet (b) must survive");
    }

    #[test]
    fn test_no_auto_supersede_when_candidate_id_absent() {
        // A live-ingest candidate (candidate_id=None) must never trigger a
        // destructive supersede even at high confidence; it defers to review.
        let tmp = tempfile::tempdir().unwrap();
        let q_path = tmp.path().join("q.jsonl");
        let store = FakeStore::new();
        let b = mk("bbb", 2, 0);
        store.add(b.clone());

        let mut cfg = ConsolidateConfig::default();
        cfg.review_queue_path = q_path.to_string_lossy().to_string();

        let mut c = mk_conflict(0.9, &b, &b);
        c.candidate_id = None; // unknown a-side
        let result = ConsolidateResult { conflicts: vec![c], ..Default::default() };
        let exec = ConsolidateExecutor::new(&store, &cfg);
        let report = exec.execute(&result);
        assert_eq!(report.auto_supersede, 0, "must not auto-supersede without candidate_id");
        assert!(store.deletes.borrow().is_empty(), "nothing should be deleted");
    }

    #[test]
    fn test_review_queue_on_medium_confidence(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let q_path = tmp.path().join("q.jsonl");

        let store = FakeStore::new();
        let a = mk("a-content", 0, 0);
        let a_id = a.id;
        let b = mk("b-content", 0, 0);
        store.add(b.clone());

        let mut cfg = ConsolidateConfig::default();
        cfg.review_queue_path = q_path.to_string_lossy().to_string();

        // sim 0.6 with Negation weight 1.0 -> confidence 0.6: review queue
        let result = ConsolidateResult {
            conflicts: vec![mk_conflict(0.6, &a, &b)],
            ..Default::default()
        };
        let exec = ConsolidateExecutor::new(&store, &cfg);
        let report = exec.execute(&result);
        assert_eq!(report.queued_for_review, 1);
        let content = std::fs::read_to_string(&q_path)?;
        assert!(content.contains("\"b_id\""));
        // a_id must now be the real candidate UUID, not null (R-ACE-2-8).
        assert!(content.contains(&a_id.to_string()));
        assert!(content.contains("memorus review"));
        assert!(content.contains("\"confidence\":0.6"));
        Ok(())
    }

    #[test]
    fn test_mark_conflict_on_low_confidence() {
        let store = FakeStore::new();
        let b = mk("b", 0, 0);
        let b_id = b.id;
        store.add(b.clone());

        let a = mk("a", 0, 0);
        let a_id = a.id;
        let cfg = ConsolidateConfig::default();
        let result = ConsolidateResult {
            conflicts: vec![mk_conflict(0.2, &a, &b)],
            ..Default::default()
        };
        let exec = ConsolidateExecutor::new(&store, &cfg);
        let report = exec.execute(&result);
        assert_eq!(report.marked_conflict, 1);
        let updates = store.updates.borrow();
        // b must be marked as conflicting with a (the OTHER side), never itself.
        assert!(updates.iter().any(|(id, p)| *id == b_id
            && p.conflict_with.as_deref() == Some(&[a_id][..])));
    }

    // -- log format ---------------------------------------------------------

    #[test]
    fn test_log_block_format() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("log.md");
        let report = ExecutionReport {
            merged_groups: 3,
            merged_bullets_total: 8,
            soft_deleted: 1,
            auto_supersede: 1,
            queued_for_review: 1,
            marked_conflict: 1,
            duration_seconds: 1.2,
            errors: Vec::new(),
        };
        let ts = Utc.with_ymd_and_hms(2026, 4, 23, 3, 15, 12).unwrap();
        append_consolidate_log(&path, &report, ts);
        let content = std::fs::read_to_string(&path)?;
        assert!(content.contains("## 2026-04-23T03:15:12Z consolidate"));
        assert!(content.contains("merged: 3 groups (8 bullets -> 3)"));
        assert!(content.contains("soft-deleted: 1"));
        assert!(content.contains("auto-supersede: 1"));
        assert!(content.contains("queued-for-review: 1"));
        assert!(content.contains("marked-conflict: 1"));
        assert!(content.contains("duration: 1.2s"));
        Ok(())
    }

    #[test]
    fn test_conflict_confidence_weight() {
        let b = mk("b", 0, 0);
        let mut c = mk_conflict(0.8, &b, &b);
        c.conflict_type = ConflictType::Negation;
        let w_neg = conflict_confidence(&c);
        c.conflict_type = ConflictType::Contradiction;
        let w_con = conflict_confidence(&c);
        c.conflict_type = ConflictType::ValueDifference;
        let w_val = conflict_confidence(&c);
        assert!(w_neg > w_con);
        assert!(w_con > w_val);
    }

    #[test]
    fn test_pick_winner_idx_highest_recall_then_latest() {
        let r1 = mk("a", 1, 0);
        let r2 = mk("b", 5, 0);
        let r3 = mk("c", 5, 100); // same recall, later
        let records = vec![r1, r2, r3];
        let idx = pick_winner_idx(&records);
        assert_eq!(idx, 2);
    }
}
