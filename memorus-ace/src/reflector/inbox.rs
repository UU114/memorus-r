//! Inbox — append-only JSONL queue for deferred distillation (STORY-R095).
//!
//! Mirrors `memorus.core.engines.reflector.inbox` on the Python side. The
//! inbox holds one record per queued conversation turn and serves as the
//! input queue for [`BatchAnalyzer`](super::batch_analyzer::BatchAnalyzer).
//!
//! State machine:
//!
//! ```text
//! pending ----(claim)----> in_progress ----(success)----> consumed
//!     ^                         |
//!     |                         +--(crash / requeue)--> pending
//!     +---(skip)-----> skipped (removed)
//! ```

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tracing::{debug, info, warn};
use uuid::Uuid;

use memorus_core::error::{MemoryError, Result};

// ---------------------------------------------------------------------------
// Error helpers
// ---------------------------------------------------------------------------

fn storage_err(message: impl Into<String>, source: impl std::error::Error + Send + Sync + 'static) -> MemoryError {
    MemoryError::StorageError {
        source: Box::new(source),
        message: message.into(),
    }
}

fn serde_err(message: impl Into<String>, source: serde_json::Error) -> MemoryError {
    MemoryError::SerializationError {
        source: Box::new(source),
        message: message.into(),
    }
}

// ---------------------------------------------------------------------------
// Record
// ---------------------------------------------------------------------------

/// Lifecycle state of an inbox entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InboxStatus {
    Pending,
    InProgress,
    Consumed,
    Skipped,
}

/// One turn awaiting batch distillation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InboxEntry {
    pub id: String,
    pub conversation_id: String,
    pub turn_hash: String,
    pub turn_offset: u32,
    pub role: String,
    pub content: String,
    pub timestamp: DateTime<Utc>,
    pub status: InboxStatus,
    #[serde(default)]
    pub correction_detected: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assistant_message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consumed_at: Option<DateTime<Utc>>,
}

impl InboxEntry {
    /// Build a new pending entry from a user/assistant turn.
    pub fn new(
        conversation_id: impl Into<String>,
        turn_offset: u32,
        role: impl Into<String>,
        user_message: impl Into<String>,
        assistant_message: impl Into<String>,
        correction_detected: bool,
        timestamp: Option<DateTime<Utc>>,
    ) -> Self {
        let user_s = user_message.into();
        let asst_s = assistant_message.into();
        let turn_hash = Self::compute_turn_hash(&format!("{user_s}\n{asst_s}"));
        Self {
            id: Uuid::new_v4().to_string(),
            conversation_id: conversation_id.into(),
            turn_hash,
            turn_offset,
            role: role.into(),
            content: user_s,
            assistant_message: if asst_s.is_empty() { None } else { Some(asst_s) },
            timestamp: timestamp.unwrap_or_else(Utc::now),
            status: InboxStatus::Pending,
            correction_detected,
            consumed_at: None,
        }
    }

    /// 16-character SHA-256 prefix used as `turn_hash`. Matches the Python
    /// `SourceRef.compute_turn_hash`.
    pub fn compute_turn_hash(text: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(text.as_bytes());
        format!("{:x}", hasher.finalize())[..16].to_string()
    }
}

// ---------------------------------------------------------------------------
// Inbox
// ---------------------------------------------------------------------------

/// File-backed inbox queue.
pub struct Inbox {
    path: PathBuf,
    retention: Duration,
    lock: Mutex<()>,
}

impl Inbox {
    pub fn new<P: Into<PathBuf>>(path: P, retention_secs: u64) -> Result<Self> {
        let path = path.into();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                storage_err(format!("create inbox parent dir: {}", parent.display()), e)
            })?;
        }
        if !path.exists() {
            File::create(&path).map_err(|e| {
                storage_err(format!("create inbox file: {}", path.display()), e)
            })?;
        }
        Ok(Self {
            path,
            retention: Duration::seconds(retention_secs as i64),
            lock: Mutex::new(()),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    // -- Read ----------------------------------------------------------

    fn read_all_locked(&self) -> Result<Vec<InboxEntry>> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let file = File::open(&self.path).map_err(|e| {
            storage_err(format!("open inbox: {}", self.path.display()), e)
        })?;
        let reader = BufReader::new(file);
        let mut out = Vec::new();
        for (lineno, line) in reader.lines().enumerate() {
            let line = line.map_err(|e| {
                storage_err(format!("read inbox line {}", lineno + 1), e)
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<InboxEntry>(trimmed) {
                Ok(entry) => out.push(entry),
                Err(e) => warn!(
                    "Inbox: skip malformed line {} in {}: {}",
                    lineno + 1,
                    self.path.display(),
                    e,
                ),
            }
        }
        Ok(out)
    }

    pub fn list_all(&self) -> Result<Vec<InboxEntry>> {
        let _g = self.lock.lock().expect("inbox mutex poisoned");
        self.read_all_locked()
    }

    pub fn list_pending(&self) -> Result<Vec<InboxEntry>> {
        let all = self.list_all()?;
        Ok(all
            .into_iter()
            .filter(|e| e.status == InboxStatus::Pending)
            .collect())
    }

    pub fn oldest_pending_age_seconds(&self) -> Result<Option<f64>> {
        let pending = self.list_pending()?;
        let now = Utc::now();
        let age = pending
            .iter()
            .map(|e| (now - e.timestamp).num_milliseconds() as f64 / 1000.0)
            .fold(None, |acc, v| match acc {
                None => Some(v),
                Some(a) if v > a => Some(v),
                other => other,
            });
        Ok(age)
    }

    /// Summary counts suitable for the CLI `inbox status` subcommand.
    pub fn counts(&self) -> Result<InboxCounts> {
        let all = self.list_all()?;
        let cutoff = Utc::now() - Duration::hours(1);
        let mut counts = InboxCounts {
            total: all.len(),
            ..Default::default()
        };
        for e in &all {
            match e.status {
                InboxStatus::Pending => counts.pending += 1,
                InboxStatus::InProgress => counts.in_progress += 1,
                InboxStatus::Skipped => counts.skipped += 1,
                InboxStatus::Consumed => {
                    let when = e.consumed_at.unwrap_or(e.timestamp);
                    if when >= cutoff {
                        counts.consumed_last_hour += 1;
                    }
                }
            }
        }
        Ok(counts)
    }

    // -- Append --------------------------------------------------------

    pub fn append(&self, entry: &InboxEntry) -> Result<()> {
        let _g = self.lock.lock().expect("inbox mutex poisoned");
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| {
                storage_err(format!("open inbox for append: {}", self.path.display()), e)
            })?;
        let line = serde_json::to_string(entry)
            .map_err(|e| serde_err("serialize inbox entry", e))?;
        file.write_all(line.as_bytes())
            .map_err(|e| storage_err("write inbox entry", e))?;
        file.write_all(b"\n")
            .map_err(|e| storage_err("write inbox newline", e))?;
        debug!(
            "Inbox.append: id={} conv={} offset={} corr={}",
            entry.id, entry.conversation_id, entry.turn_offset, entry.correction_detected,
        );
        Ok(())
    }

    // -- State transitions --------------------------------------------

    fn rewrite_locked(&self, entries: &[InboxEntry]) -> Result<()> {
        let parent = self.path.parent().unwrap_or(Path::new("."));
        std::fs::create_dir_all(parent).map_err(|e| {
            storage_err(format!("ensure parent dir: {}", parent.display()), e)
        })?;
        let fname = self
            .path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "inbox.jsonl".into());
        let tmp = parent.join(format!("{}.{}.tmp", fname, Uuid::new_v4()));
        {
            let mut file = File::create(&tmp).map_err(|e| {
                storage_err(format!("create tmp inbox: {}", tmp.display()), e)
            })?;
            for e in entries {
                let line = serde_json::to_string(e)
                    .map_err(|err| serde_err("serialize inbox entry", err))?;
                file.write_all(line.as_bytes())
                    .map_err(|err| storage_err("write inbox entry", err))?;
                file.write_all(b"\n")
                    .map_err(|err| storage_err("write inbox newline", err))?;
            }
        }
        std::fs::rename(&tmp, &self.path).map_err(|e| {
            storage_err(
                format!("atomic rename {} -> {}", tmp.display(), self.path.display()),
                e,
            )
        })
    }

    /// Atomically move up to `batch_size` pending entries to `InProgress`.
    pub fn claim(&self, batch_size: usize) -> Result<Vec<InboxEntry>> {
        if batch_size == 0 {
            return Ok(Vec::new());
        }
        let _g = self.lock.lock().expect("inbox mutex poisoned");
        let mut entries = self.read_all_locked()?;
        let mut claimed = Vec::new();
        for e in entries.iter_mut() {
            if claimed.len() >= batch_size {
                break;
            }
            if e.status == InboxStatus::Pending {
                e.status = InboxStatus::InProgress;
                claimed.push(e.clone());
            }
        }
        if !claimed.is_empty() {
            self.rewrite_locked(&entries)?;
        }
        debug!("Inbox.claim: {} entries -> in_progress", claimed.len());
        Ok(claimed)
    }

    pub fn mark_consumed(&self, ids: &[String]) -> Result<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        let _g = self.lock.lock().expect("inbox mutex poisoned");
        let mut entries = self.read_all_locked()?;
        let now = Utc::now();
        let id_set: std::collections::HashSet<&String> = ids.iter().collect();
        let mut count = 0;
        for e in entries.iter_mut() {
            if id_set.contains(&e.id)
                && matches!(e.status, InboxStatus::Pending | InboxStatus::InProgress)
            {
                e.status = InboxStatus::Consumed;
                e.consumed_at = Some(now);
                count += 1;
            }
        }
        if count > 0 {
            self.prune_expired(&mut entries);
            self.rewrite_locked(&entries)?;
        }
        Ok(count)
    }

    /// Physically remove the given entries from the queue.
    ///
    /// Mirrors the Python `Inbox.mark_skipped` (physical-delete semantics): an
    /// entry the batch analyzer decided not to distill is dropped from the JSONL
    /// rather than left as a tombstone, so it never re-enters a `claim`. Returns
    /// the number of entries removed. Matching is by id only (any status),
    /// matching Python — a skipped turn is gone regardless of where it sat in the
    /// lifecycle. The dedicated `Skipped` state remains available for callers
    /// that want a tombstone instead of a delete.
    pub fn mark_skipped(&self, ids: &[String]) -> Result<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        let _g = self.lock.lock().expect("inbox mutex poisoned");
        let mut entries = self.read_all_locked()?;
        let id_set: std::collections::HashSet<&String> = ids.iter().collect();
        let before = entries.len();
        entries.retain(|e| !id_set.contains(&e.id));
        let removed = before - entries.len();
        if removed > 0 {
            self.rewrite_locked(&entries)?;
            debug!("Inbox.mark_skipped: {removed} entries removed");
        }
        Ok(removed)
    }

    pub fn requeue(&self, ids: &[String]) -> Result<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        let _g = self.lock.lock().expect("inbox mutex poisoned");
        let mut entries = self.read_all_locked()?;
        let id_set: std::collections::HashSet<&String> = ids.iter().collect();
        let mut count = 0;
        for e in entries.iter_mut() {
            if id_set.contains(&e.id) && e.status == InboxStatus::InProgress {
                e.status = InboxStatus::Pending;
                count += 1;
            }
        }
        if count > 0 {
            self.rewrite_locked(&entries)?;
        }
        Ok(count)
    }

    /// Roll back any `InProgress` entries to `Pending`. Idempotent.
    pub fn recover_crashed(&self) -> Result<usize> {
        let _g = self.lock.lock().expect("inbox mutex poisoned");
        let mut entries = self.read_all_locked()?;
        let mut count = 0;
        for e in entries.iter_mut() {
            if e.status == InboxStatus::InProgress {
                e.status = InboxStatus::Pending;
                count += 1;
            }
        }
        if count > 0 {
            self.rewrite_locked(&entries)?;
            info!("Inbox.recover_crashed: {count} in_progress entries reverted to pending");
        }
        Ok(count)
    }

    pub fn vacuum(&self) -> Result<usize> {
        let _g = self.lock.lock().expect("inbox mutex poisoned");
        let mut entries = self.read_all_locked()?;
        let before = entries.len();
        self.prune_expired(&mut entries);
        let removed = before - entries.len();
        if removed > 0 {
            self.rewrite_locked(&entries)?;
        }
        Ok(removed)
    }

    fn prune_expired(&self, entries: &mut Vec<InboxEntry>) {
        if self.retention.num_seconds() <= 0 {
            return;
        }
        let cutoff = Utc::now() - self.retention;
        entries.retain(|e| {
            if e.status != InboxStatus::Consumed {
                return true;
            }
            let when = e.consumed_at.unwrap_or(e.timestamp);
            when >= cutoff
        });
    }
}

/// Summary counts returned by [`Inbox::counts`].
#[derive(Debug, Default, Clone, Serialize)]
pub struct InboxCounts {
    pub pending: usize,
    pub in_progress: usize,
    pub consumed_last_hour: usize,
    pub skipped: usize,
    pub total: usize,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn build(dir: &tempfile::TempDir) -> Inbox {
        Inbox::new(dir.path().join("inbox.jsonl"), 7 * 24 * 3600).unwrap()
    }

    fn seed(inbox: &Inbox, n: u32) {
        for i in 0..n {
            let entry = InboxEntry::new(
                "conv1",
                i,
                "user",
                format!("user turn {i}"),
                format!("asst turn {i}"),
                false,
                None,
            );
            inbox.append(&entry).unwrap();
        }
    }

    #[test]
    fn append_and_list() {
        let dir = tempdir().unwrap();
        let inbox = build(&dir);
        seed(&inbox, 3);
        let pending = inbox.list_pending().unwrap();
        assert_eq!(pending.len(), 3);
        assert_eq!(pending[0].turn_offset, 0);
        assert_eq!(pending[2].turn_offset, 2);
    }

    #[test]
    fn claim_transitions_pending_to_in_progress() {
        let dir = tempdir().unwrap();
        let inbox = build(&dir);
        seed(&inbox, 5);
        let claimed = inbox.claim(3).unwrap();
        assert_eq!(claimed.len(), 3);
        assert_eq!(inbox.list_pending().unwrap().len(), 2);
        // Fresh handle still sees the state.
        let fresh = Inbox::new(inbox.path.clone(), 7 * 24 * 3600).unwrap();
        assert_eq!(fresh.list_pending().unwrap().len(), 2);
    }

    #[test]
    fn mark_consumed_and_counts() {
        let dir = tempdir().unwrap();
        let inbox = build(&dir);
        seed(&inbox, 3);
        let claimed = inbox.claim(2).unwrap();
        let ids: Vec<String> = claimed.iter().map(|e| e.id.clone()).collect();
        let n = inbox.mark_consumed(&ids).unwrap();
        assert_eq!(n, 2);
        let counts = inbox.counts().unwrap();
        assert_eq!(counts.pending, 1);
        assert_eq!(counts.consumed_last_hour, 2);
    }

    #[test]
    fn recover_crashed_reverts_in_progress() {
        let dir = tempdir().unwrap();
        let inbox = build(&dir);
        seed(&inbox, 4);
        inbox.claim(3).unwrap();
        let fresh = Inbox::new(inbox.path.clone(), 7 * 24 * 3600).unwrap();
        let n = fresh.recover_crashed().unwrap();
        assert_eq!(n, 3);
        assert_eq!(fresh.list_pending().unwrap().len(), 4);
    }

    #[test]
    fn malformed_lines_are_skipped() {
        let dir = tempdir().unwrap();
        let inbox = build(&dir);
        seed(&inbox, 2);
        std::fs::OpenOptions::new()
            .append(true)
            .open(inbox.path())
            .and_then(|mut f| f.write_all(b"{not json}\n\n"))
            .unwrap();
        let fresh = Inbox::new(inbox.path.clone(), 7 * 24 * 3600).unwrap();
        assert_eq!(fresh.list_pending().unwrap().len(), 2);
    }

    #[test]
    fn mark_skipped_physically_removes_entries() {
        let dir = tempdir().unwrap();
        let inbox = build(&dir);
        seed(&inbox, 3);
        let all = inbox.list_all().unwrap();
        let skip_ids = vec![all[0].id.clone(), all[2].id.clone()];
        let removed = inbox.mark_skipped(&skip_ids).unwrap();
        assert_eq!(removed, 2);
        // The skipped entries are gone from disk entirely, not tombstoned.
        let fresh = Inbox::new(inbox.path.clone(), 7 * 24 * 3600).unwrap();
        let remaining = fresh.list_all().unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, all[1].id);
        // No Skipped tombstones survive (physical-delete, like Python).
        assert!(remaining.iter().all(|e| e.status != InboxStatus::Skipped));
        // Re-skipping already-removed ids is a no-op.
        assert_eq!(inbox.mark_skipped(&skip_ids).unwrap(), 0);
    }

    #[test]
    fn requeue_restores_pending() {
        let dir = tempdir().unwrap();
        let inbox = build(&dir);
        seed(&inbox, 2);
        let claimed = inbox.claim(2).unwrap();
        let ids: Vec<String> = claimed.iter().map(|e| e.id.clone()).collect();
        let n = inbox.requeue(&ids).unwrap();
        assert_eq!(n, 2);
        assert_eq!(inbox.list_pending().unwrap().len(), 2);
    }
}
