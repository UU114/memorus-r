//! Inbox watcher: vault/memorus/inbox/*.md → memorus write path.
//!
//! Each inbox file is one draft. The watcher:
//!   1. parses frontmatter + body
//!   2. runs `Redactor::redact` locally with an auto-approve reviewer
//!   3. submits via `AceSyncClient::push_nomination`
//!   4. writes a `<file>.status.md` sidecar with the outcome
//!
//! Server-owned fields are stripped from frontmatter before submission so a
//! user cannot self-promote enforcement / governance_tier / status by editing
//! the markdown.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use memorus_team::nominator::NominationPayload;
use memorus_team::redactor::{AutoApproveCallback, Redactor};
use memorus_team::sync_client::AceSyncClient;
use serde_yaml::{Mapping, Value};
use tokio::fs;
use tokio::time::sleep;

use crate::frontmatter::{dump, parse};

const SERVER_OWNED: &[&str] = &[
    "enforcement",
    "status",
    "governance_tier",
    "upvotes",
    "downvotes",
    "nominated_at",
    "verified_at",
    "verified_status",
    "trust_score",
    "deleted_at",
    "origin_id",
];

/// Submission outcome for a single inbox file.
#[derive(Debug, Clone, PartialEq)]
pub enum SubmitState {
    Submitted,
    RejectedPii,
    Error,
    Skipped,
}

impl SubmitState {
    fn as_str(&self) -> &'static str {
        match self {
            SubmitState::Submitted => "submitted",
            SubmitState::RejectedPii => "rejected_pii",
            SubmitState::Error => "error",
            SubmitState::Skipped => "skipped",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SubmitResult {
    pub file: PathBuf,
    pub state: SubmitState,
    pub detail: String,
}

/// Polls the inbox directory and submits new/changed markdown drafts.
pub struct InboxWatcher<'a> {
    inbox: PathBuf,
    tombstones: PathBuf,
    sync: Option<&'a AceSyncClient>,
    redactor: Option<&'a Redactor>,
    team_id: String,
    author_id: String,
    seen: HashMap<PathBuf, SystemTime>,
}

impl<'a> InboxWatcher<'a> {
    pub fn new(vault_root: impl AsRef<Path>) -> Self {
        let root = vault_root.as_ref().join("memorus");
        Self {
            inbox: root.join("inbox"),
            tombstones: root.join(".tombstones"),
            sync: None,
            redactor: None,
            team_id: String::new(),
            author_id: String::new(),
            seen: HashMap::new(),
        }
    }

    pub fn with_sync_client(mut self, sync: &'a AceSyncClient, team_id: impl Into<String>) -> Self {
        self.sync = Some(sync);
        self.team_id = team_id.into();
        self
    }

    pub fn with_redactor(mut self, redactor: &'a Redactor) -> Self {
        self.redactor = Some(redactor);
        self
    }

    pub fn with_author(mut self, author_id: impl Into<String>) -> Self {
        self.author_id = author_id.into();
        self
    }

    /// Process every existing inbox file once and return outcomes.
    pub async fn run_once(&mut self) -> Vec<SubmitResult> {
        let mut out = Vec::new();
        let files = match list_md(&self.inbox).await {
            Ok(files) => files,
            Err(_) => return out,
        };
        for path in files {
            if is_sidecar(&path) {
                continue;
            }
            out.push(self.process_file(&path).await);
        }
        if let Ok(tombs) = list_md(&self.tombstones).await {
            for path in tombs {
                if is_sidecar(&path) {
                    continue;
                }
                out.push(self.process_tombstone(&path).await);
            }
        }
        out
    }

    /// Poll loop. Never returns; cancel by dropping the task.
    pub async fn run_forever(&mut self, interval: Duration) {
        loop {
            self.run_once().await;
            sleep(interval).await;
        }
    }

    async fn process_file(&mut self, path: &Path) -> SubmitResult {
        let mtime = match fs::metadata(path).await.and_then(|m| m.modified()) {
            Ok(t) => t,
            Err(e) => return self.record(path, SubmitState::Error, format!("stat: {e}")).await,
        };
        if self.seen.get(path) == Some(&mtime) {
            return SubmitResult {
                file: path.to_path_buf(),
                state: SubmitState::Skipped,
                detail: "unchanged".into(),
            };
        }
        self.seen.insert(path.to_path_buf(), mtime);

        let text = match fs::read_to_string(path).await {
            Ok(t) => t,
            Err(e) => return self.record(path, SubmitState::Error, format!("read: {e}")).await,
        };
        let doc = parse(&text);
        let mut body = doc.body.trim().to_string();
        if body.is_empty() {
            return self.record(path, SubmitState::Error, "empty body".into()).await;
        }

        if let Some(redactor) = self.redactor {
            match redactor.redact(&body, &AutoApproveCallback, None).await {
                Ok(Some(clean)) => body = clean,
                Ok(None) => {
                    return self
                        .record(path, SubmitState::RejectedPii, "reviewer rejected".into())
                        .await;
                }
                Err(e) => return self.record(path, SubmitState::Error, format!("redactor: {e}")).await,
            }
        }

        self.submit_team(path, &doc.meta, body).await
    }

    async fn submit_team(
        &mut self,
        path: &Path,
        meta: &Mapping,
        body: String,
    ) -> SubmitResult {
        let Some(sync) = self.sync else {
            return self
                .record(path, SubmitState::Error, "no sync_client configured".into())
                .await;
        };

        let tags = meta_strings(meta, "tags");
        let category = meta_string(meta, "section").unwrap_or_else(|| "general".to_string());
        let original_score = meta_f64(meta, "instructivity_score").unwrap_or(50.0);
        let recall_count = meta_u32(meta, "recall_count").unwrap_or(0);

        // Strip server-owned fields silently (audit by logging).
        for key in SERVER_OWNED {
            if meta.contains_key(Value::from(*key)) {
                tracing::warn!(
                    path = %path.display(),
                    key = key,
                    "stripping server-owned field from inbox submission"
                );
            }
        }

        let payload = NominationPayload {
            content: body,
            tags,
            category,
            original_score,
            recall_count,
        };

        match sync.push_nomination(&self.team_id, &payload).await {
            Ok(()) => {
                self.record(path, SubmitState::Submitted, "nominated".into())
                    .await
            }
            Err(e) => {
                self.record(path, SubmitState::Error, format!("nominate failed: {e}"))
                    .await
            }
        }
    }

    async fn process_tombstone(&mut self, path: &Path) -> SubmitResult {
        let text = match fs::read_to_string(path).await {
            Ok(t) => t,
            Err(e) => return self.record(path, SubmitState::Error, format!("read: {e}")).await,
        };
        let doc = parse(&text);
        let bid = meta_string(&doc.meta, "bullet_id")
            .or_else(|| meta_string(&doc.meta, "hash"))
            .unwrap_or_default();
        if bid.is_empty() {
            return self
                .record(path, SubmitState::Error, "missing bullet_id".into())
                .await;
        }
        // Tombstones are operator-driven on the server; we just record the
        // request so the user has audit context inside the vault.
        self.record(
            path,
            SubmitState::Submitted,
            format!("tombstone request recorded for {bid}; complete via server workflow"),
        )
        .await
    }

    async fn record(&self, path: &Path, state: SubmitState, detail: String) -> SubmitResult {
        let mut meta = Mapping::new();
        meta.insert(
            "source".into(),
            Value::from(
                path.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_string(),
            ),
        );
        meta.insert("state".into(), Value::from(state.as_str()));
        meta.insert("detail".into(), Value::from(detail.clone()));
        if !self.author_id.is_empty() {
            meta.insert("author_id".into(), Value::from(self.author_id.clone()));
        }
        let sidecar = sidecar_path(path);
        let text = dump(&meta, "");
        if let Err(e) = fs::write(&sidecar, text).await {
            tracing::warn!(
                path = %sidecar.display(),
                error = %e,
                "failed to write status sidecar"
            );
        }
        SubmitResult {
            file: path.to_path_buf(),
            state,
            detail,
        }
    }
}

fn is_sidecar(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.ends_with(".status.md"))
        .unwrap_or(false)
}

fn sidecar_path(path: &Path) -> PathBuf {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("draft");
    path.with_file_name(format!("{stem}.status.md"))
}

async fn list_md(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    let mut rd = fs::read_dir(dir).await?;
    while let Some(entry) = rd.next_entry().await? {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("md") {
            out.push(p);
        }
    }
    out.sort();
    Ok(out)
}

fn meta_string(meta: &Mapping, key: &str) -> Option<String> {
    meta.get(Value::from(key))
        .and_then(|v| v.as_str().map(|s| s.to_string()))
}

fn meta_strings(meta: &Mapping, key: &str) -> Vec<String> {
    meta.get(Value::from(key))
        .and_then(|v| v.as_sequence())
        .map(|seq| {
            seq.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default()
}

fn meta_f64(meta: &Mapping, key: &str) -> Option<f64> {
    meta.get(Value::from(key)).and_then(|v| v.as_f64())
}

fn meta_u32(meta: &Mapping, key: &str) -> Option<u32> {
    meta.get(Value::from(key))
        .and_then(|v| v.as_u64())
        .map(|n| n as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidecar_path_replaces_extension() {
        let p = Path::new("/tmp/foo.md");
        assert_eq!(sidecar_path(p), PathBuf::from("/tmp/foo.status.md"));
    }

    #[test]
    fn meta_helpers() {
        let mut m = Mapping::new();
        m.insert("section".into(), Value::from("ci"));
        m.insert(
            "tags".into(),
            Value::Sequence(vec![Value::from("a"), Value::from("b")]),
        );
        m.insert("instructivity_score".into(), Value::from(72.5));
        m.insert("recall_count".into(), Value::from(7u64));
        assert_eq!(meta_string(&m, "section"), Some("ci".into()));
        assert_eq!(meta_strings(&m, "tags"), vec!["a", "b"]);
        assert_eq!(meta_f64(&m, "instructivity_score"), Some(72.5));
        assert_eq!(meta_u32(&m, "recall_count"), Some(7));
    }
}
