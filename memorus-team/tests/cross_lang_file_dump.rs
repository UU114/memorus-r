//! Dump the golden output to a file so an external harness can diff it.
//!
//! Ignored by default — only runs when explicitly requested with
//! `cargo test -p memorus-team --test cross_lang_file_dump -- --ignored`.

use chrono::{TimeZone, Utc};
use memorus_team::export::{generate_index_md, IndexEntry, IndexOptions};
use std::fs;

#[test]
#[ignore]
fn dump_golden_to_file() {
    let entries = vec![
        IndexEntry {
            tag: "python".into(),
            content: "Always use pnpm install --frozen-lockfile in CI".into(),
            recall_count: 18,
            decay_weight: 0.94,
            created_at: "2026-01-10T00:00:00Z".into(),
            sources_count: Some(5),
        },
        IndexEntry {
            tag: "python".into(),
            content: "Prefer pathlib.Path over os.path".into(),
            recall_count: 12,
            decay_weight: 0.88,
            created_at: "2026-02-01T00:00:00Z".into(),
            sources_count: Some(3),
        },
        IndexEntry {
            tag: "rust".into(),
            content: "Use #[non_exhaustive] on public enums reserved for growth".into(),
            recall_count: 22,
            decay_weight: 0.91,
            created_at: "2026-01-20T00:00:00Z".into(),
            sources_count: Some(4),
        },
    ];
    let options = IndexOptions {
        scope: "team:backend",
        generator: "memorus 0.0.0-test",
        embedding_model: "all-MiniLM-L6-v2",
        embedding_dim: 384,
        now: Some(Utc.with_ymd_and_hms(2026, 4, 23, 10, 15, 0).unwrap()),
    };
    let out = generate_index_md(&entries, &options);
    let path = std::env::var("R093_DUMP_PATH").unwrap_or_else(|_| "E:/tmp/r093_rs_index.md".to_string());
    fs::write(&path, out.as_bytes()).expect("write dump");
    eprintln!("Wrote {path}");
}
