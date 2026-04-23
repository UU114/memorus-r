//! Cross-language smoke test: Rust and Python must produce identical
//! `PoolPurpose` data and identical `apply_purpose` scores from the same
//! `.ace/purpose.md` file.
//!
//! The Python counterpart lives at `tests/unit/test_purpose.py`; the
//! values asserted here mirror the Python expectations byte-for-byte.

use std::fs;

use memorus_core::purpose::{apply_purpose, load_pool_purpose};

const FIXTURE: &str = "---\n\
scope: team:backend\n\
keywords: [rust, async, database]\n\
excluded_topics: [frontend, ui-design]\n\
nominate_threshold: 0.7\n\
---\n\
\n\
# Purpose\n\
Backend best practices for Rust services.\n";

#[test]
fn cross_language_purpose_values() {
    let tmp = tempfile::tempdir().unwrap();
    let proj = tmp.path().join("proj");
    let home = tmp.path().join("home");
    fs::create_dir_all(proj.join(".ace")).unwrap();
    fs::create_dir_all(&home).unwrap();
    fs::write(proj.join(".ace").join("purpose.md"), FIXTURE).unwrap();

    let p = load_pool_purpose(Some(&proj), Some(&home));

    // These must match the Python-side expected values (same constants).
    assert_eq!(p.scope, "team:backend");
    assert_eq!(p.keywords, vec!["rust", "async", "database"]);
    assert_eq!(p.excluded_topics, vec!["frontend", "ui-design"]);
    assert!(p.intent_body.contains("Backend best practices"));
    assert!((p.nominate_threshold - 0.7).abs() < 1e-9);

    // Scoring rules: keyword boost, exclusion penalty, no-match unchanged.
    assert!((apply_purpose(50.0, "Async Rust tips", Some(&p)) - 60.0).abs() < 1e-9);
    assert!(
        (apply_purpose(80.0, "Frontend UI tweaks", Some(&p)) - 80.0 * 0.3).abs() < 1e-9
    );
    assert!((apply_purpose(42.0, "Writing documentation", Some(&p)) - 42.0).abs() < 1e-9);
    // Unicode path: "后端" keyword is NOT declared in fixture → unchanged.
    assert!((apply_purpose(50.0, "后端 服务", Some(&p)) - 50.0).abs() < 1e-9);
}
