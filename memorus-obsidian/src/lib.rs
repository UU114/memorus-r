//! memorus-obsidian: external Obsidian vault adapter for memorus.
//!
//! memorus stays the source of truth. The vault is a **read-only mirror** of
//! team and personal bullets, plus a **draft inbox** that funnels writes through
//! the existing nominator / Redactor / governance pipeline (AceSyncClient).
//!
//! No memorus-core or memorus-team code is modified by this crate — every
//! interaction is via already-public APIs (`TeamCacheStorage::all_bullets`,
//! `Redactor::redact`, `AceSyncClient::push_nomination`).

pub mod exporter;
pub mod frontmatter;
pub mod watcher;

pub use exporter::{ExportSummary, VaultExporter};
pub use watcher::{InboxWatcher, SubmitResult, SubmitState};
