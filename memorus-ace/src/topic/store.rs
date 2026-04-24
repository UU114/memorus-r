//! TopicPage persistence — SQLite table + Obsidian-compatible MD files.
//!
//! Mirrors `memorus/core/engines/topic/store.py`. The schema is
//! identical so Python and Rust can share the same SQLite file.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use chrono::{DateTime, Utc};
use regex::Regex;
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

use anyhow::{Context, Result};

pub const CREATE_TABLE_SQL: &str = "
CREATE TABLE IF NOT EXISTS topic_pages (
    id TEXT PRIMARY KEY,
    slug TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    bullet_ids TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    model_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_topic_pages_source_hash
    ON topic_pages(source_hash);
";

// ---------------------------------------------------------------------------
// Data model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct TopicPage {
    pub id: String,
    pub slug: String,
    pub title: String,
    pub summary: String,
    pub bullet_ids: Vec<String>,
    pub source_hash: String,
    pub model_hash: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl TopicPage {
    pub fn new(
        id: impl Into<String>,
        slug: impl Into<String>,
        title: impl Into<String>,
        summary: impl Into<String>,
        bullet_ids: Vec<String>,
        source_hash: impl Into<String>,
        model_hash: impl Into<String>,
    ) -> Self {
        let now = Utc::now();
        Self {
            id: id.into(),
            slug: slug.into(),
            title: title.into(),
            summary: summary.into(),
            bullet_ids,
            source_hash: source_hash.into(),
            model_hash: model_hash.into(),
            created_at: now,
            updated_at: now,
        }
    }

    fn bullet_ids_json(&self) -> String {
        serde_json::to_string(&self.bullet_ids).unwrap_or_else(|_| "[]".into())
    }
}

// ---------------------------------------------------------------------------
// Pure helpers (identical output to the Python side)
// ---------------------------------------------------------------------------

/// SHA256 over sorted(unique(bullet_ids)); first 16 hex chars.
pub fn compute_source_hash<I, S>(ids: I) -> String
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut unique: Vec<String> = ids
        .into_iter()
        .map(|s| s.as_ref().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    unique.sort();
    unique.dedup();
    let payload: Value = Value::Array(unique.into_iter().map(Value::String).collect());
    // Match Python's `json.dumps(ensure_ascii=False, separators=(',', ':'))`.
    let canonical = serde_json::to_string(&payload).unwrap_or_else(|_| "[]".into());
    let mut hasher = Sha256::new();
    hasher.update(canonical.as_bytes());
    let digest = hasher.finalize();
    hex::encode_short(&digest)[..16].to_string()
}

/// Produce `topic_<8-char hex>` from *source_hash*.
pub fn generate_topic_id(source_hash: &str) -> String {
    let short = if source_hash.len() >= 8 {
        &source_hash[..8]
    } else {
        "00000000"
    };
    format!("topic_{short}")
}

/// Kebab-case slug derived from *title*.
pub fn slugify(title: &str) -> String {
    slugify_with_max(title, 60)
}

pub fn slugify_with_max(title: &str, max_len: usize) -> String {
    let mut base = title.trim().to_lowercase();
    base = base.replace('_', "-");
    if base.is_empty() {
        return "untitled".into();
    }
    let re = slug_regex();
    let cleaned = re.replace_all(&base, "-");
    let dedash = dedash_regex().replace_all(&cleaned, "-");
    let stripped = dedash.trim_matches('-');
    if stripped.is_empty() {
        return "untitled".into();
    }
    let truncated: String = stripped.chars().take(max_len).collect();
    let final_ = truncated.trim_matches('-').to_string();
    if final_.is_empty() {
        "untitled".into()
    } else {
        final_
    }
}

fn slug_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[^\w一-鿿]+").expect("valid regex"))
}

fn dedash_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"-{2,}").expect("valid regex"))
}

/// Jaccard distance: `1 - |A∩B| / |A∪B|`. Identical sets → 0.0, disjoint → 1.0.
pub fn compute_drift_fraction<I, J, S, T>(old_ids: I, new_ids: J) -> f64
where
    I: IntoIterator<Item = S>,
    J: IntoIterator<Item = T>,
    S: AsRef<str>,
    T: AsRef<str>,
{
    let a: std::collections::HashSet<String> = old_ids
        .into_iter()
        .map(|x| x.as_ref().to_string())
        .collect();
    let b: std::collections::HashSet<String> = new_ids
        .into_iter()
        .map(|x| x.as_ref().to_string())
        .collect();
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let union: std::collections::HashSet<String> = a.union(&b).cloned().collect();
    if union.is_empty() {
        return 0.0;
    }
    let inter_count = a.intersection(&b).count();
    1.0 - (inter_count as f64) / (union.len() as f64)
}

// Ad-hoc hex encoder — avoid pulling a new crate. 16 hex chars is all we need.
mod hex {
    pub fn encode_short(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            out.push(char::from_digit(((*b >> 4) & 0xf) as u32, 16).unwrap_or('0'));
            out.push(char::from_digit((*b & 0xf) as u32, 16).unwrap_or('0'));
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Markdown renderer
// ---------------------------------------------------------------------------

pub fn render_markdown(
    page: &TopicPage,
    bullet_lookup: &HashMap<String, String>,
    related_titles: &[String],
) -> String {
    let mut out = String::new();
    out.push_str("---\n");
    out.push_str(&format!("id: {}\n", page.id));
    out.push_str(&format!("slug: {}\n", page.slug));
    out.push_str(&format!("title: {}\n", yaml_escape(&page.title)));
    out.push_str("bullet_ids:\n");
    for bid in &page.bullet_ids {
        out.push_str(&format!("  - {bid}\n"));
    }
    out.push_str(&format!("source_hash: {}\n", page.source_hash));
    out.push_str(&format!("model_hash: {}\n", page.model_hash));
    out.push_str(&format!("updated_at: {}\n", page.updated_at.to_rfc3339()));
    out.push_str("---\n\n");

    out.push_str(&format!("# {}\n\n", page.title));
    out.push_str(page.summary.trim());
    out.push_str("\n\n## Backing Bullets\n");
    for bid in &page.bullet_ids {
        let snippet_owned = bullet_lookup
            .get(bid)
            .map(|s| s.trim().replace('\n', " "))
            .unwrap_or_default();
        let snippet = if snippet_owned.chars().count() > 120 {
            let mut t: String = snippet_owned.chars().take(117).collect();
            t.push_str("...");
            t
        } else {
            snippet_owned
        };
        if snippet.is_empty() {
            out.push_str(&format!("- {bid}\n"));
        } else {
            out.push_str(&format!("- {bid}: {snippet}\n"));
        }
    }

    if !related_titles.is_empty() {
        out.push_str("\n## Related Topics\n");
        for t in related_titles {
            out.push_str(&format!("- [[{t}]]\n"));
        }
    }
    out
}

fn yaml_escape(value: &str) -> String {
    if value.is_empty() {
        return "\"\"".into();
    }
    let needs_quote = value.chars().any(|c| {
        matches!(
            c,
            ':' | '#' | '\n' | '"' | '\'' | '[' | ']' | '{' | '}' | ','
        )
    });
    if needs_quote {
        let escaped = value.replace('\\', "\\\\").replace('"', "\\\"");
        format!("\"{escaped}\"")
    } else {
        value.to_string()
    }
}

// ---------------------------------------------------------------------------
// SQLite store
// ---------------------------------------------------------------------------

pub struct SqliteTopicStore {
    conn: Mutex<Connection>,
    pages_dir: PathBuf,
}

impl SqliteTopicStore {
    pub fn new(sqlite_path: &str, pages_dir: &str) -> Result<Self> {
        let conn = if sqlite_path.is_empty() || sqlite_path == ":memory:" {
            Connection::open_in_memory().context("open in-memory topic db")?
        } else {
            if let Some(parent) = Path::new(sqlite_path).parent() {
                if !parent.as_os_str().is_empty() && !parent.exists() {
                    fs::create_dir_all(parent).ok();
                }
            }
            Connection::open(sqlite_path).context("open topic sqlite")?
        };
        conn.execute_batch(CREATE_TABLE_SQL)
            .context("apply topic_pages schema")?;
        Ok(Self {
            conn: Mutex::new(conn),
            pages_dir: PathBuf::from(pages_dir),
        })
    }

    pub fn upsert(&self, mut page: TopicPage) -> Result<TopicPage> {
        let now = Utc::now();
        page.updated_at = now;
        let conn = self.conn.lock().expect("topic store mutex poisoned");
        // Disambiguate slug on collision against another id.
        let existing_id: Option<String> = conn
            .query_row(
                "SELECT id FROM topic_pages WHERE slug = ?1",
                params![page.slug],
                |r| r.get(0),
            )
            .optional()
            .unwrap_or(None);
        if let Some(other_id) = existing_id {
            if other_id != page.id {
                let suffix = page.id.replace("topic_", "");
                let short: String = suffix.chars().take(8).collect();
                let disambiguated = format!(
                    "{}-{}",
                    page.slug,
                    if short.is_empty() { "x".into() } else { short }
                );
                page.slug = disambiguated.chars().take(80).collect();
            }
        }
        conn.execute(
            "INSERT OR REPLACE INTO topic_pages
             (id, slug, title, summary, bullet_ids, source_hash,
              model_hash, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                page.id,
                page.slug,
                page.title,
                page.summary,
                page.bullet_ids_json(),
                page.source_hash,
                page.model_hash,
                page.created_at.to_rfc3339(),
                page.updated_at.to_rfc3339(),
            ],
        )
        .context("insert topic page")?;
        Ok(page)
    }

    pub fn delete(&self, page_id: &str) -> Result<bool> {
        let existing = self.get_by_id(page_id)?;
        let Some(page) = existing else {
            return Ok(false);
        };
        {
            let conn = self.conn.lock().expect("topic store mutex poisoned");
            conn.execute("DELETE FROM topic_pages WHERE id = ?1", params![page_id])
                .context("delete topic page")?;
        }
        let md = self.pages_dir.join(format!("{}.md", page.slug));
        if md.exists() {
            let _ = fs::remove_file(md);
        }
        Ok(true)
    }

    pub fn get_by_id(&self, id: &str) -> Result<Option<TopicPage>> {
        let conn = self.conn.lock().expect("topic store mutex poisoned");
        Self::query_single(
            &conn,
            "SELECT id, slug, title, summary, bullet_ids, source_hash, \
             model_hash, created_at, updated_at \
             FROM topic_pages WHERE id = ?1",
            params![id],
        )
    }

    pub fn get_by_slug(&self, slug: &str) -> Result<Option<TopicPage>> {
        let conn = self.conn.lock().expect("topic store mutex poisoned");
        Self::query_single(
            &conn,
            "SELECT id, slug, title, summary, bullet_ids, source_hash, \
             model_hash, created_at, updated_at \
             FROM topic_pages WHERE slug = ?1",
            params![slug],
        )
    }

    pub fn get_by_source_hash(&self, source_hash: &str) -> Result<Option<TopicPage>> {
        if source_hash.is_empty() {
            return Ok(None);
        }
        let conn = self.conn.lock().expect("topic store mutex poisoned");
        Self::query_single(
            &conn,
            "SELECT id, slug, title, summary, bullet_ids, source_hash, \
             model_hash, created_at, updated_at \
             FROM topic_pages WHERE source_hash = ?1 LIMIT 1",
            params![source_hash],
        )
    }

    pub fn list_all(&self) -> Result<Vec<TopicPage>> {
        let conn = self.conn.lock().expect("topic store mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, slug, title, summary, bullet_ids, source_hash, \
             model_hash, created_at, updated_at \
             FROM topic_pages ORDER BY updated_at DESC",
        )?;
        let rows = stmt.query_map([], Self::row_to_page)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn md_path(&self, slug: &str) -> PathBuf {
        self.pages_dir.join(format!("{slug}.md"))
    }

    pub fn write_md(
        &self,
        page: &TopicPage,
        bullet_lookup: &HashMap<String, String>,
        related_titles: &[String],
    ) -> Result<PathBuf> {
        fs::create_dir_all(&self.pages_dir).context("create pages dir")?;
        let body = render_markdown(page, bullet_lookup, related_titles);
        let target = self.md_path(&page.slug);
        fs::write(&target, body).with_context(|| {
            format!("write topic page MD at {}", target.display())
        })?;
        Ok(target)
    }

    // ---- internals ----

    fn query_single(
        conn: &Connection,
        sql: &str,
        params: impl rusqlite::Params,
    ) -> Result<Option<TopicPage>> {
        let row = conn
            .query_row(sql, params, Self::row_to_page)
            .optional()
            .context("query topic page")?;
        Ok(row)
    }

    fn row_to_page(row: &rusqlite::Row) -> rusqlite::Result<TopicPage> {
        let id: String = row.get(0)?;
        let slug: String = row.get(1)?;
        let title: String = row.get(2)?;
        let summary: String = row.get(3)?;
        let bullet_ids_json: String = row.get(4)?;
        let source_hash: String = row.get(5)?;
        let model_hash: String = row.get(6)?;
        let created_at: String = row.get(7)?;
        let updated_at: String = row.get(8)?;

        let bullet_ids: Vec<String> =
            serde_json::from_str(&bullet_ids_json).unwrap_or_default();
        let created = parse_ts(&created_at);
        let updated = parse_ts(&updated_at);
        Ok(TopicPage {
            id,
            slug,
            title,
            summary,
            bullet_ids,
            source_hash,
            model_hash,
            created_at: created,
            updated_at: updated,
        })
    }
}

fn parse_ts(value: &str) -> DateTime<Utc> {
    DateTime::parse_from_rfc3339(value)
        .map(|dt| dt.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now())
}

/// Convenience helper: write *page* markdown beneath *pages_dir*.
pub fn write_page_file(
    page: &TopicPage,
    pages_dir: &Path,
    bullet_lookup: &HashMap<String, String>,
    related_titles: &[String],
) -> Result<PathBuf> {
    fs::create_dir_all(pages_dir).context("create pages dir")?;
    let body = render_markdown(page, bullet_lookup, related_titles);
    let target = pages_dir.join(format!("{}.md", page.slug));
    fs::write(&target, body).with_context(|| {
        format!("write topic page MD at {}", target.display())
    })?;
    Ok(target)
}

// Also export a dependency-free result alias so callers can use it.
pub use anyhow::Error as TopicStoreError;

/// Build a `TopicPage` in one shot without constructing it manually.
pub fn build_topic_page(
    title: impl Into<String>,
    summary: impl Into<String>,
    bullet_ids: Vec<String>,
    model_hash: impl Into<String>,
) -> TopicPage {
    let ids = bullet_ids.clone();
    let source_hash = compute_source_hash(&ids);
    let id = generate_topic_id(&source_hash);
    let title_s = title.into();
    let slug = slugify(&title_s);
    TopicPage::new(
        id,
        slug,
        title_s,
        summary,
        ids,
        source_hash,
        model_hash,
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh_store() -> (SqliteTopicStore, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let store = SqliteTopicStore::new(
            dir.path().join("topics.db").to_str().unwrap(),
            dir.path().join("pages").to_str().unwrap(),
        )
        .unwrap();
        (store, dir)
    }

    #[test]
    fn source_hash_order_independent_and_dedup() {
        let h1 = compute_source_hash(["b", "a", "c"]);
        let h2 = compute_source_hash(["c", "a", "b", "b"]);
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 16);
    }

    #[test]
    fn source_hash_matches_python_for_known_input() {
        // sha256('["a","b"]') → 2e1...
        let h = compute_source_hash(["a", "b"]);
        // Calculate the expected prefix inline (first 16 hex chars).
        let mut hasher = Sha256::new();
        hasher.update("[\"a\",\"b\"]".as_bytes());
        let digest = hasher.finalize();
        let expected: String = digest.iter().take(8).map(|b| format!("{b:02x}")).collect();
        assert_eq!(h, expected);
    }

    #[test]
    fn drift_fraction_bounds() {
        assert_eq!(compute_drift_fraction(Vec::<&str>::new(), Vec::<&str>::new()), 0.0);
        assert!((compute_drift_fraction(["a"], ["a"])).abs() < 1e-9);
        assert!((compute_drift_fraction(["a"], ["b"]) - 1.0).abs() < 1e-9);
        // {a,b} vs {a,c} → 1 - 1/3
        let df = compute_drift_fraction(["a", "b"], ["a", "c"]);
        assert!((df - (1.0 - 1.0 / 3.0)).abs() < 1e-9);
    }

    #[test]
    fn slugify_basic() {
        assert_eq!(slugify("Package Manager Selection"), "package-manager-selection");
        assert_eq!(slugify("   multiple   spaces  "), "multiple-spaces");
        assert_eq!(slugify(""), "untitled");
        assert!(!slugify("包管理器 选型").is_empty());
    }

    #[test]
    fn generate_topic_id_format() {
        let h = compute_source_hash(["a", "b"]);
        let tid = generate_topic_id(&h);
        assert!(tid.starts_with("topic_"));
        assert_eq!(tid.len(), "topic_".len() + 8);
    }

    #[test]
    fn store_upsert_and_get() {
        let (store, _dir) = fresh_store();
        let page = build_topic_page(
            "First topic",
            "A summary.",
            vec!["b1".into(), "b2".into(), "b3".into()],
            "fallback:noun-phrase",
        );
        let saved = store.upsert(page.clone()).unwrap();
        let fetched = store.get_by_id(&saved.id).unwrap().unwrap();
        assert_eq!(fetched.title, "First topic");
        assert_eq!(fetched.bullet_ids.len(), 3);
    }

    #[test]
    fn store_source_hash_lookup() {
        let (store, _dir) = fresh_store();
        let page = build_topic_page(
            "T",
            "S",
            vec!["b1".into(), "b2".into()],
            "m",
        );
        let sh = page.source_hash.clone();
        store.upsert(page).unwrap();
        assert!(store.get_by_source_hash(&sh).unwrap().is_some());
        assert!(store.get_by_source_hash("missing").unwrap().is_none());
    }

    #[test]
    fn store_slug_disambiguation() {
        let (store, _dir) = fresh_store();
        let p1 = TopicPage::new(
            "topic_deadbeef",
            "shared",
            "A",
            "x",
            vec!["x".into()],
            "h1",
            "m",
        );
        let p2 = TopicPage::new(
            "topic_feedf00d",
            "shared",
            "B",
            "y",
            vec!["y".into()],
            "h2",
            "m",
        );
        store.upsert(p1).unwrap();
        store.upsert(p2).unwrap();
        let all = store.list_all().unwrap();
        assert_eq!(all.len(), 2);
        let slugs: std::collections::HashSet<String> =
            all.iter().map(|p| p.slug.clone()).collect();
        assert_eq!(slugs.len(), 2);
    }

    #[test]
    fn store_delete_removes_md() {
        let (store, dir) = fresh_store();
        let page = build_topic_page(
            "Zip",
            "s",
            vec!["a".into(), "b".into()],
            "m",
        );
        let saved = store.upsert(page).unwrap();
        let mut lookup: HashMap<String, String> = HashMap::new();
        lookup.insert("a".into(), "Content A".into());
        store.write_md(&saved, &lookup, &[]).unwrap();
        let md = dir.path().join("pages").join(format!("{}.md", saved.slug));
        assert!(md.exists());
        assert!(store.delete(&saved.id).unwrap());
        assert!(!md.exists());
    }

    #[test]
    fn render_markdown_is_obsidian_compatible() {
        let page = TopicPage::new(
            "topic_12345678",
            "sample",
            "Sample",
            "This is a summary.",
            vec!["b1".into(), "b2".into()],
            "aaaaaaaaaaaaaaaa",
            "gpt-4o-mini",
        );
        let mut lookup = HashMap::new();
        lookup.insert("b1".into(), "First backing bullet".into());
        let md = render_markdown(
            &page,
            &lookup,
            &["Related One".into(), "Related Two".into()],
        );
        assert!(md.starts_with("---\n"));
        assert!(md.contains("id: topic_12345678"));
        assert!(md.contains("bullet_ids:"));
        assert!(md.contains("  - b1"));
        assert!(md.contains("# Sample"));
        assert!(md.contains("## Backing Bullets"));
        assert!(md.contains("- b1: First backing bullet"));
        assert!(md.contains("[[Related One]]"));
    }
}
