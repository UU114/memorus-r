//! Anchor extraction for STORY-R100.
//!
//! Mirrors `memorus.core.engines.reflector.distiller._extract_anchors` on
//! the Python side. Both implementations must agree on the produced
//! `file_path` set for the same input — this is the cross-language AC.
//!
//! Extraction is **best-effort**: any I/O / regex / encoding failure is
//! swallowed and falls back to an empty list so a broken source tree
//! never blocks bullet ingest.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use regex::Regex;

use memorus_core::models::Anchor;

// Source-file extensions that participate in anchor extraction. Non-source
// files (`.log`, `.tmp`, binaries) are excluded to avoid noise.
const ANCHOR_SOURCE_EXTS: &[&str] = &[
    "rs", "py", "js", "ts", "tsx", "jsx", "go", "java", "rb",
    "md", "yaml", "yml", "toml", "json",
];

/// Cap on `anchor_text` characters. Mirrors the Python
/// `Anchor.anchor_text` `max_length=200` constraint.
const ANCHOR_TEXT_MAX: usize = 200;

/// Read at most 1 MB from an anchor-target file; skip files larger than
/// 5 MB entirely. Mirrors the Python constants.
const ANCHOR_READ_BYTES: usize = 1024 * 1024;
const ANCHOR_FILE_MAX_BYTES: u64 = 5 * 1024 * 1024;

/// Minimum meaningful `anchor_text` length. Below this the window is too
/// easy to collide on, so we skip the anchor rather than store a brittle
/// match.
const ANCHOR_MIN_CHARS: usize = 20;

/// Extract region anchors from `content` relative to `project_root`.
///
/// Returns an empty `Vec` when no anchors can be produced. Never panics
/// and never propagates errors — best-effort by contract.
pub fn extract_anchors(
    content: &str,
    project_root: &Path,
    now: DateTime<Utc>,
) -> Vec<Anchor> {
    if content.is_empty() {
        return Vec::new();
    }

    // Resolve the canonical project root once; if that fails (e.g. the path
    // does not exist) we cannot make any anchor decisions, so bail out.
    let canonical_root = match project_root.canonicalize() {
        Ok(p) => p,
        Err(_) => return Vec::new(),
    };

    let path_re = match build_path_regex() {
        Some(re) => re,
        None => return Vec::new(),
    };
    let code_block_re = match Regex::new(r"(?s)```[^\n]*\n(.*?)```") {
        Ok(re) => re,
        Err(_) => return Vec::new(),
    };

    let mut anchors: Vec<Anchor> = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();

    let code_blocks: Vec<&str> = code_block_re
        .captures_iter(content)
        .filter_map(|c| c.get(1).map(|m| m.as_str()))
        .collect();
    let symbol_seeds = candidate_symbols(content);

    for cap in path_re.captures_iter(content) {
        let raw_path = match cap.name("path") {
            Some(m) => m.as_str(),
            None => continue,
        };
        let rel_path = match normalize_anchor_path(raw_path, &canonical_root) {
            Some(p) => p,
            None => continue,
        };

        let abs_path = canonical_root.join(&rel_path);
        let file_text = match safe_read_file(&abs_path) {
            Some(t) => t,
            None => continue,
        };

        // Pass 1a: code-block anchors — first usable code block per file.
        for block in &code_blocks {
            let window = code_block_window(block);
            if !window.is_empty() && file_text.contains(&window) {
                try_add_anchor(&rel_path, &window, now, &mut anchors, &mut seen);
                break;
            }
        }

        // Pass 1b: symbol anchors — search the file for each symbol seed and
        // capture a ±N-line context window.
        for symbol in &symbol_seeds {
            if let Some(window) = symbol_window(&file_text, symbol) {
                try_add_anchor(&rel_path, &window, now, &mut anchors, &mut seen);
            }
        }
    }

    anchors
}

/// Build the run-time regex matching paths whose extension is in
/// `ANCHOR_SOURCE_EXTS`. Returns `None` if regex compilation fails.
fn build_path_regex() -> Option<Regex> {
    let mut sorted: Vec<&str> = ANCHOR_SOURCE_EXTS.to_vec();
    sorted.sort_unstable();
    let alternation = sorted.join("|");
    let pattern = format!(
        r"(?P<path>(?:[A-Za-z]:[\\/])?(?:[\w.\-]+[\\/])+[\w.\-]+\.(?:{alternation}))"
    );
    Regex::new(&pattern).ok()
}

/// Normalize *raw_path* to a forward-slash path relative to `project_root`.
///
/// Returns `None` when the path refers to a file outside `project_root`,
/// when the file does not exist, or when the file is oversized.
fn normalize_anchor_path(raw_path: &str, project_root: &Path) -> Option<String> {
    // Convert backslashes to forward slashes and lower-case any drive letter.
    let mut cleaned: String = raw_path.replace('\\', "/");
    let bytes = cleaned.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        // Lowercase the drive letter; preserve the rest of the case.
        let mut chars: Vec<char> = cleaned.chars().collect();
        chars[0] = chars[0].to_ascii_lowercase();
        cleaned = chars.into_iter().collect();
    }

    let candidate_path = PathBuf::from(&cleaned);
    let candidate_abs = if candidate_path.is_absolute() {
        candidate_path
    } else {
        project_root.join(&candidate_path)
    };

    let canonical = candidate_abs.canonicalize().ok()?;
    if !canonical.is_file() {
        return None;
    }

    let metadata = canonical.metadata().ok()?;
    if metadata.len() > ANCHOR_FILE_MAX_BYTES {
        return None;
    }

    // Must be inside the project root.
    let relative = canonical.strip_prefix(project_root).ok()?;
    let mut as_string = String::new();
    for (idx, component) in relative.iter().enumerate() {
        if idx > 0 {
            as_string.push('/');
        }
        as_string.push_str(&component.to_string_lossy());
    }
    Some(as_string)
}

/// Read at most `ANCHOR_READ_BYTES` from *abs_path* as UTF-8 text.
///
/// Returns `None` for binary files, oversized files, or read errors.
fn safe_read_file(abs_path: &Path) -> Option<String> {
    let metadata = fs::metadata(abs_path).ok()?;
    if metadata.len() > ANCHOR_FILE_MAX_BYTES {
        return None;
    }

    // Read up to ANCHOR_READ_BYTES bytes. Smaller files are read in full.
    let to_read = std::cmp::min(metadata.len() as usize, ANCHOR_READ_BYTES);
    let bytes = fs::read(abs_path).ok()?;
    let slice = if bytes.len() > to_read {
        &bytes[..to_read]
    } else {
        &bytes[..]
    };

    // Cheap binary heuristic: presence of NUL byte
    if slice.contains(&0u8) {
        return None;
    }
    std::str::from_utf8(slice).ok().map(|s| s.to_string())
}

/// Return the first `≤ ANCHOR_TEXT_MAX` chars of *block*, cut at a line
/// boundary when possible.
fn code_block_window(block: &str) -> String {
    let trimmed = block.trim();
    if trimmed.len() <= ANCHOR_TEXT_MAX {
        return trimmed.to_string();
    }
    let head = floor_to_char_boundary(trimmed, ANCHOR_TEXT_MAX);
    let head_str = &trimmed[..head];
    if let Some(nl) = head_str.rfind('\n') {
        if nl > ANCHOR_MIN_CHARS {
            return head_str[..nl].to_string();
        }
    }
    head_str.to_string()
}

/// Locate `symbol` in `file_text` and return the ±N-line context window:
/// 1 line before, the hit line itself, and 4 lines after.
fn symbol_window(file_text: &str, symbol: &str) -> Option<String> {
    if symbol.is_empty() || !file_text.contains(symbol) {
        return None;
    }
    let lines: Vec<&str> = file_text.lines().collect();
    let hit_idx = lines.iter().position(|l| l.contains(symbol))?;
    let start = hit_idx.saturating_sub(1);
    let end = std::cmp::min(hit_idx + 5, lines.len()); // +4 after, exclusive
    let window = lines[start..end].join("\n");
    if window.len() <= ANCHOR_TEXT_MAX {
        return Some(window);
    }
    let head = floor_to_char_boundary(&window, ANCHOR_TEXT_MAX);
    let head_str = &window[..head];
    if let Some(nl) = head_str.rfind('\n') {
        if nl > ANCHOR_MIN_CHARS {
            return Some(head_str[..nl].to_string());
        }
    }
    Some(head_str.to_string())
}

/// Find the largest byte index `<= pos` that is a valid char boundary.
fn floor_to_char_boundary(s: &str, pos: usize) -> usize {
    if pos >= s.len() {
        return s.len();
    }
    let mut i = pos;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Pick out short symbol-ish tokens that make good anchor seeds.
fn candidate_symbols(content: &str) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::new();

    let push = |sym: String, out: &mut Vec<String>, seen: &mut HashSet<String>| {
        if !sym.is_empty() && seen.insert(sym.clone()) {
            out.push(sym);
        }
    };

    let signature_patterns: &[(&str, &str)] = &[
        ("fn", r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)"),
        ("def", r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)"),
        ("function", r"\bfunction\s+([A-Za-z_][A-Za-z0-9_]*)"),
        ("class", r"\bclass\s+([A-Za-z_][A-Za-z0-9_]*)"),
    ];
    for (prefix, pat) in signature_patterns {
        if let Ok(re) = Regex::new(pat) {
            for cap in re.captures_iter(content) {
                if let Some(m) = cap.get(1) {
                    push(format!("{prefix} {}", m.as_str()), &mut out, &mut seen);
                }
            }
        }
    }

    if let Ok(re) = Regex::new(r"`([A-Za-z_][A-Za-z0-9_]{2,})`") {
        for cap in re.captures_iter(content) {
            if let Some(m) = cap.get(1) {
                push(m.as_str().to_string(), &mut out, &mut seen);
            }
        }
    }
    out
}

/// Build, dedupe, and append an Anchor if the window is usable.
fn try_add_anchor(
    file_path: &str,
    anchor_text: &str,
    created_at: DateTime<Utc>,
    anchors: &mut Vec<Anchor>,
    seen: &mut HashSet<(String, String)>,
) {
    let truncated_end = floor_to_char_boundary(anchor_text, ANCHOR_TEXT_MAX);
    let text = &anchor_text[..truncated_end];
    if text.len() < ANCHOR_MIN_CHARS {
        return;
    }
    let anchor_hash = Anchor::compute_hash(text);
    let key = (file_path.to_string(), anchor_hash.clone());
    if !seen.insert(key) {
        return;
    }
    anchors.push(Anchor::new(file_path, text.to_string(), anchor_hash, created_at));
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;
    use tempfile::TempDir;

    /// Build a fresh project root with a `.git` sentinel and return the dir.
    fn make_project_root() -> TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        fs::create_dir(dir.path().join(".git")).expect("git sentinel");
        dir
    }

    /// Write *content* into `root/rel_path`, creating parent dirs.
    fn write(root: &Path, rel_path: &str, content: &str) {
        let target = root.join(rel_path);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).expect("parent dirs");
        }
        let mut f = fs::File::create(&target).expect("create");
        f.write_all(content.as_bytes()).expect("write");
    }

    // -- Acceptance Criteria -------------------------------------------------

    #[test]
    fn ac_code_block_with_path_produces_anchor() {
        let dir = make_project_root();
        let file_text = "use std::net::TcpStream;\n\n\
                         fn connect(addr: &str) -> std::io::Result<TcpStream> {\n\
                             \x20\x20\x20\x20TcpStream::connect(addr)\n\
                         }\n";
        write(dir.path(), "src/foo.rs", file_text);

        let content = "Look at src/foo.rs:\n\
                       ```rust\n\
                       fn connect(addr: &str) -> std::io::Result<TcpStream> {\n\
                       \x20\x20\x20\x20TcpStream::connect(addr)\n\
                       }\n\
                       ```\n\
                       connect() in src/foo.rs uses TcpStream";
        let anchors = extract_anchors(content, dir.path(), Utc::now());
        assert!(!anchors.is_empty(), "expected at least one anchor");
        let paths: HashSet<&str> = anchors.iter().map(|a| a.file_path.as_str()).collect();
        assert_eq!(paths, {
            let mut s = HashSet::new();
            s.insert("src/foo.rs");
            s
        });
        for a in &anchors {
            assert!(file_text.contains(&a.anchor_text), "anchor_text must be a real slice");
            assert_eq!(a.anchor_hash, Anchor::compute_hash(&a.anchor_text));
            assert!(a.anchor_text.len() <= ANCHOR_TEXT_MAX);
        }
    }

    #[test]
    fn ac_path_to_nonexistent_file_skips_anchor() {
        let dir = make_project_root();
        let content = "ghost/missing.rs has the answer\n```rust\nfn ghost() {}\n```";
        let anchors = extract_anchors(content, dir.path(), Utc::now());
        assert!(anchors.is_empty());
    }

    #[test]
    fn ac_path_outside_project_root_skips_anchor() {
        let outside = tempfile::tempdir().unwrap();
        write(outside.path(), "leak.py", "def leak(): pass\n");
        let inside = make_project_root();

        let leak = outside.path().join("leak.py").to_string_lossy().replace('\\', "/");
        let content = format!(
            "see {leak}\n```python\ndef leak(): pass\n```",
            leak = leak,
        );
        let anchors = extract_anchors(&content, inside.path(), Utc::now());
        assert!(anchors.is_empty(), "outside-project anchors must be dropped");
    }

    #[test]
    fn ac_multi_anchor_per_bullet() {
        let dir = make_project_root();
        write(dir.path(), "src/alpha.py", "def alpha(x):\n    return x + 1\n");
        write(dir.path(), "src/beta.py", "def beta(y):\n    return y * 2\n");

        let content = "alpha() in src/alpha.py and beta() in src/beta.py form pipeline\n\
                       ```python\ndef alpha(x):\n    return x + 1\n```\n\
                       ```python\ndef beta(y):\n    return y * 2\n```";
        let anchors = extract_anchors(content, dir.path(), Utc::now());
        let paths: HashSet<&str> = anchors.iter().map(|a| a.file_path.as_str()).collect();
        assert!(paths.contains("src/alpha.py"));
        assert!(paths.contains("src/beta.py"));
    }

    #[test]
    fn ac_empty_input_returns_empty_vec() {
        let dir = make_project_root();
        assert!(extract_anchors("", dir.path(), Utc::now()).is_empty());
        let anchors = extract_anchors("hello world, no code", dir.path(), Utc::now());
        assert!(anchors.is_empty());
    }

    #[test]
    fn ac_dedupe_per_bullet() {
        let dir = make_project_root();
        write(dir.path(), "src/dup.py", "def shared():\n    return 'hi'\n");
        let content = "src/dup.py shows:\n\
                       ```python\ndef shared():\n    return 'hi'\n```\n\
                       again src/dup.py:\n\
                       ```python\ndef shared():\n    return 'hi'\n```";
        let anchors = extract_anchors(content, dir.path(), Utc::now());
        let unique: HashSet<(String, String)> = anchors
            .iter()
            .map(|a| (a.file_path.clone(), a.anchor_hash.clone()))
            .collect();
        assert_eq!(unique.len(), anchors.len(), "dedupe must hold");
    }

    // -- Edge cases ---------------------------------------------------------

    #[test]
    fn edge_oversized_file_skipped() {
        let dir = make_project_root();
        write(dir.path(), "src/big.rs", "fn b() {}\n");
        // Inflate the file beyond the 5 MB cap (sparse-ish). For test speed
        // we only need a single byte just past the cap.
        let target = dir.path().join("src/big.rs");
        let f = fs::OpenOptions::new().write(true).open(&target).unwrap();
        f.set_len(ANCHOR_FILE_MAX_BYTES + 1).unwrap();

        let content = "fn b in src/big.rs\n```rust\nfn b() {}\n```";
        let anchors = extract_anchors(content, dir.path(), Utc::now());
        assert!(anchors.is_empty(), "oversized file must be skipped");
    }

    #[test]
    fn edge_binary_file_skipped() {
        let dir = make_project_root();
        let target = dir.path().join("src/blob.json");
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        fs::write(&target, b"prefix\x00suffix").unwrap();
        let anchors = extract_anchors(
            "blob in src/blob.json\n```\nbinary stuff\n```",
            dir.path(),
            Utc::now(),
        );
        assert!(anchors.is_empty(), "binary file must be skipped");
    }

    #[test]
    fn edge_anchor_text_capped_at_200() {
        let dir = make_project_root();
        let body = format!("// tail\n{}\n", "x".repeat(600));
        write(dir.path(), "src/long.rs", &format!("fn long() {{\n{body}}}\n"));

        let content = format!(
            "fn long in src/long.rs\n```rust\nfn long() {{\n{body}}}\n```"
        );
        let anchors = extract_anchors(&content, dir.path(), Utc::now());
        for a in &anchors {
            assert!(a.anchor_text.len() <= ANCHOR_TEXT_MAX);
        }
    }

    #[test]
    fn edge_path_normalized_forward_slash() {
        let dir = make_project_root();
        write(dir.path(), "src/nested/path.py", "def nested():\n    return 1\n");
        // Backslash-style reference (Windows authoring)
        let content = "check src\\nested\\path.py for nested()\n\
                       ```python\ndef nested():\n    return 1\n```";
        let anchors = extract_anchors(content, dir.path(), Utc::now());
        for a in &anchors {
            assert!(a.file_path.contains('/'));
            assert!(!a.file_path.contains('\\'), "backslashes must be normalized");
        }
    }

    // -- Cross-language fixture parity --------------------------------------

    #[test]
    fn cross_language_fixture_parity() {
        // The fixture lives with the Python tests at `<repo>/tests/fixtures/`.
        // The ace crate sits at `<repo>/memorus-r/memorus-ace`, so walk up
        // two levels then into `tests/fixtures/` — same pattern used by
        // `memorus-core::models::bullet::test_anchor_loads_committed_cross_language_fixture`.
        let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/anchor_extract_fixture.json");
        let raw = fs::read_to_string(&fixture_path).unwrap_or_else(|e| {
            panic!("missing cross-language fixture {}: {e}", fixture_path.display())
        });
        let data: serde_json::Value = serde_json::from_str(&raw).expect("parse fixture");

        let dir = make_project_root();
        let files = data["files"].as_object().expect("files object");
        for (rel, body) in files {
            write(dir.path(), rel, body.as_str().expect("file body"));
        }

        let bullet_content = data["input"]["bullet_content"]
            .as_str()
            .expect("bullet_content");
        let assistant_message = data["input"]["assistant_message"]
            .as_str()
            .expect("assistant_message");
        let combined = format!("{assistant_message}\n{bullet_content}");

        let anchors = extract_anchors(&combined, dir.path(), Utc::now());
        let produced: HashSet<&str> = anchors.iter().map(|a| a.file_path.as_str()).collect();

        let expected: HashSet<String> = data["expected_file_paths"]
            .as_array()
            .expect("expected_file_paths")
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let expected_refs: HashSet<&str> = expected.iter().map(|s| s.as_str()).collect();
        assert_eq!(produced, expected_refs);
    }
}
