//! Import/export module for knowledge data in JSON, JSONL, and Markdown formats.
//!
//! Provides streaming export via `export_to_writer` and streaming import via
//! `import_from_reader`. The `JsonlRecord` serves as an interchange format
//! compatible with `.ace/playbook.jsonl`.

use std::collections::HashMap;
use std::io::{BufRead, Write};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{MemoryError, Result};
use crate::models::{BulletMetadata, Section};

// ---------------------------------------------------------------------------
// Enums and option structs
// ---------------------------------------------------------------------------

/// Supported export formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    /// Pretty-printed JSON array.
    Json,
    /// One JSON object per line (newline-delimited).
    Jsonl,
    /// Human-readable Markdown grouped by section.
    Markdown,
}

/// Optional filters applied during export.
#[derive(Debug, Clone, Default)]
pub struct ExportFilter {
    /// Only export bullets whose tags intersect with this set.
    pub tags: Option<Vec<String>>,
    /// Only export bullets belonging to this section.
    pub section: Option<Section>,
}

/// Options controlling import behaviour.
#[derive(Debug, Clone, Default)]
pub struct ImportOptions {
    /// When true, skip deduplication and import all records.
    pub force: bool,
}

/// Summary returned after an import operation.
#[derive(Debug, Clone, Default)]
pub struct ImportResult {
    /// Number of records successfully imported.
    pub imported: usize,
    /// Number of records skipped (e.g. duplicates).
    pub skipped: usize,
    /// Per-line error descriptions for records that failed to parse.
    pub errors: Vec<String>,
}

// ---------------------------------------------------------------------------
// JsonlRecord — interchange format
// ---------------------------------------------------------------------------

/// A flat record compatible with `.ace/playbook.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonlRecord {
    pub id: Uuid,
    pub content: String,
    pub hash: String,
    pub section: Section,
    pub tags: Vec<String>,
    pub created_at: DateTime<Utc>,
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
}

impl From<&BulletMetadata> for JsonlRecord {
    fn from(b: &BulletMetadata) -> Self {
        Self {
            id: b.id,
            content: b.content.clone(),
            hash: b.hash.clone(),
            section: b.section.clone(),
            tags: b.tags.clone(),
            created_at: b.created_at,
            metadata: b.metadata.clone(),
        }
    }
}

impl From<JsonlRecord> for BulletMetadata {
    fn from(r: JsonlRecord) -> Self {
        BulletMetadata {
            id: r.id,
            content: r.content,
            hash: r.hash,
            section: r.section,
            tags: r.tags,
            created_at: r.created_at,
            updated_at: r.created_at,
            metadata: r.metadata,
            ..Default::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

/// Stream bullets to `writer` in the specified format, applying optional filters.
pub fn export_to_writer<W: Write>(
    bullets: &[BulletMetadata],
    format: ExportFormat,
    writer: &mut W,
    filter: &ExportFilter,
) -> Result<usize> {
    let filtered: Vec<&BulletMetadata> = bullets
        .iter()
        .filter(|b| matches_filter(b, filter))
        .collect();

    match format {
        ExportFormat::Json => export_json(&filtered, writer),
        ExportFormat::Jsonl => export_jsonl(&filtered, writer),
        ExportFormat::Markdown => export_markdown(&filtered, writer),
    }
}

/// Return true if bullet passes the filter criteria.
fn matches_filter(bullet: &BulletMetadata, filter: &ExportFilter) -> bool {
    if let Some(ref required_tags) = filter.tags {
        if !required_tags.is_empty()
            && !required_tags.iter().any(|t| bullet.tags.contains(t))
        {
            return false;
        }
    }
    if let Some(ref section) = filter.section {
        if bullet.section != *section {
            return false;
        }
    }
    true
}

fn export_json<W: Write>(bullets: &[&BulletMetadata], writer: &mut W) -> Result<usize> {
    let records: Vec<JsonlRecord> = bullets.iter().map(|b| JsonlRecord::from(*b)).collect();
    let json = serde_json::to_string_pretty(&records)?;
    writer.write_all(json.as_bytes()).map_err(|e| MemoryError::IoError { source: e })?;
    writer.write_all(b"\n").map_err(|e| MemoryError::IoError { source: e })?;
    Ok(records.len())
}

fn export_jsonl<W: Write>(bullets: &[&BulletMetadata], writer: &mut W) -> Result<usize> {
    let mut count = 0;
    for b in bullets {
        let record = JsonlRecord::from(*b);
        let line = serde_json::to_string(&record)?;
        writer.write_all(line.as_bytes()).map_err(|e| MemoryError::IoError { source: e })?;
        writer.write_all(b"\n").map_err(|e| MemoryError::IoError { source: e })?;
        count += 1;
    }
    Ok(count)
}

fn export_markdown<W: Write>(bullets: &[&BulletMetadata], writer: &mut W) -> Result<usize> {
    // Group by section
    let mut grouped: HashMap<String, Vec<&BulletMetadata>> = HashMap::new();
    for b in bullets {
        let section_name = serde_json::to_value(&b.section)
            .ok()
            .and_then(|v| v.as_str().map(String::from))
            .unwrap_or_else(|| "general".to_string());
        grouped.entry(section_name).or_default().push(b);
    }

    // Sort section names for deterministic output
    let mut sections: Vec<String> = grouped.keys().cloned().collect();
    sections.sort();

    write!(writer, "# Memorus Knowledge Export\n\n")
        .map_err(|e| MemoryError::IoError { source: e })?;

    let mut count = 0;
    for section in &sections {
        let items = &grouped[section];
        write!(writer, "## {}\n\n", capitalize(section))
            .map_err(|e| MemoryError::IoError { source: e })?;

        for b in items {
            write!(writer, "- {}", b.content)
                .map_err(|e| MemoryError::IoError { source: e })?;
            if !b.tags.is_empty() {
                let tag_str: Vec<String> = b.tags.iter().map(|t| format!("`{t}`")).collect();
                write!(writer, "  [{}]", tag_str.join(", "))
                    .map_err(|e| MemoryError::IoError { source: e })?;
            }
            writeln!(writer).map_err(|e| MemoryError::IoError { source: e })?;
            count += 1;
        }
        writeln!(writer).map_err(|e| MemoryError::IoError { source: e })?;
    }

    Ok(count)
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        None => String::new(),
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
    }
}

// ---------------------------------------------------------------------------
// Import
// ---------------------------------------------------------------------------

/// Supported import formats (Markdown import is not supported).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportFormat {
    Json,
    Jsonl,
}

/// Read records from `reader` in the specified format, returning parsed bullets.
pub fn import_from_reader<R: BufRead>(
    reader: R,
    format: ImportFormat,
    options: &ImportOptions,
) -> Result<(Vec<BulletMetadata>, ImportResult)> {
    match format {
        ImportFormat::Json => import_json(reader, options),
        ImportFormat::Jsonl => import_jsonl(reader, options),
    }
}

fn import_json<R: BufRead>(
    mut reader: R,
    options: &ImportOptions,
) -> Result<(Vec<BulletMetadata>, ImportResult)> {
    let mut buf = String::new();
    reader.read_to_string(&mut buf).map_err(|e| MemoryError::IoError { source: e })?;

    let records: Vec<JsonlRecord> = serde_json::from_str(&buf)?;
    let mut result = ImportResult::default();
    let mut seen_hashes = std::collections::HashSet::new();
    let mut bullets = Vec::new();

    for record in records {
        if !options.force && seen_hashes.contains(&record.hash) {
            result.skipped += 1;
            continue;
        }
        seen_hashes.insert(record.hash.clone());
        bullets.push(BulletMetadata::from(record));
        result.imported += 1;
    }

    Ok((bullets, result))
}

fn import_jsonl<R: BufRead>(
    reader: R,
    options: &ImportOptions,
) -> Result<(Vec<BulletMetadata>, ImportResult)> {
    let mut result = ImportResult::default();
    let mut seen_hashes = std::collections::HashSet::new();
    let mut bullets = Vec::new();

    for (idx, line) in reader.lines().enumerate() {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                result
                    .errors
                    .push(format!("line {}: read error: {e}", idx + 1));
                continue;
            }
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        match serde_json::from_str::<JsonlRecord>(trimmed) {
            Ok(record) => {
                if !options.force && seen_hashes.contains(&record.hash) {
                    result.skipped += 1;
                    continue;
                }
                seen_hashes.insert(record.hash.clone());
                bullets.push(BulletMetadata::from(record));
                result.imported += 1;
            }
            Err(e) => {
                result
                    .errors
                    .push(format!("line {}: parse error: {e}", idx + 1));
            }
        }
    }

    Ok((bullets, result))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Helper: create a test bullet with given content and tags.
    fn make_bullet(content: &str, tags: &[&str], section: Section) -> BulletMetadata {
        let mut b = BulletMetadata::new(content.to_string());
        b.tags = tags.iter().map(|t| (*t).to_string()).collect();
        b.section = section;
        b
    }

    // -- JSON roundtrip --

    #[test]
    fn test_json_roundtrip() {
        let bullets = vec![
            make_bullet("Use cargo test", &["cargo", "testing"], Section::Commands),
            make_bullet("Ownership rules", &["rust"], Section::Architecture),
        ];

        let mut buf = Vec::new();
        let count = export_to_writer(
            &bullets,
            ExportFormat::Json,
            &mut buf,
            &ExportFilter::default(),
        )
        .unwrap();
        assert_eq!(count, 2);

        let reader = Cursor::new(buf);
        let (imported, result) =
            import_from_reader(reader, ImportFormat::Json, &ImportOptions::default()).unwrap();
        assert_eq!(result.imported, 2);
        assert_eq!(result.skipped, 0);
        assert!(result.errors.is_empty());
        assert_eq!(imported.len(), 2);
        assert_eq!(imported[0].content, "Use cargo test");
        assert_eq!(imported[1].content, "Ownership rules");
    }

    // -- JSONL roundtrip --

    #[test]
    fn test_jsonl_roundtrip() {
        let bullets = vec![
            make_bullet("Tip A", &["a"], Section::General),
            make_bullet("Tip B", &["b"], Section::Debugging),
        ];

        let mut buf = Vec::new();
        let count = export_to_writer(
            &bullets,
            ExportFormat::Jsonl,
            &mut buf,
            &ExportFilter::default(),
        )
        .unwrap();
        assert_eq!(count, 2);

        let reader = Cursor::new(buf);
        let (imported, result) =
            import_from_reader(reader, ImportFormat::Jsonl, &ImportOptions::default()).unwrap();
        assert_eq!(result.imported, 2);
        assert_eq!(imported[0].content, "Tip A");
        assert_eq!(imported[1].content, "Tip B");
    }

    // -- Markdown export format --

    #[test]
    fn test_markdown_export_format() {
        let bullets = vec![
            make_bullet("Run clippy", &["cargo", "lint"], Section::Commands),
            make_bullet("Check lifetimes", &[], Section::Debugging),
        ];

        let mut buf = Vec::new();
        let count = export_to_writer(
            &bullets,
            ExportFormat::Markdown,
            &mut buf,
            &ExportFilter::default(),
        )
        .unwrap();
        assert_eq!(count, 2);

        let output = String::from_utf8(buf).unwrap();
        assert!(output.contains("# Memorus Knowledge Export"));
        assert!(output.contains("## Commands"));
        assert!(output.contains("## Debugging"));
        assert!(output.contains("- Run clippy"));
        assert!(output.contains("`cargo`"));
        assert!(output.contains("- Check lifetimes"));
    }

    // -- Empty list export --

    #[test]
    fn test_empty_export_json() {
        let mut buf = Vec::new();
        let count = export_to_writer(
            &[],
            ExportFormat::Json,
            &mut buf,
            &ExportFilter::default(),
        )
        .unwrap();
        assert_eq!(count, 0);
        let output = String::from_utf8(buf).unwrap();
        assert!(output.contains("[]"));
    }

    #[test]
    fn test_empty_export_jsonl() {
        let mut buf = Vec::new();
        let count = export_to_writer(
            &[],
            ExportFormat::Jsonl,
            &mut buf,
            &ExportFilter::default(),
        )
        .unwrap();
        assert_eq!(count, 0);
        assert!(buf.is_empty());
    }

    #[test]
    fn test_empty_export_markdown() {
        let mut buf = Vec::new();
        let count = export_to_writer(
            &[],
            ExportFormat::Markdown,
            &mut buf,
            &ExportFilter::default(),
        )
        .unwrap();
        assert_eq!(count, 0);
        let output = String::from_utf8(buf).unwrap();
        assert!(output.contains("# Memorus Knowledge Export"));
    }

    // -- Error line skipping in JSONL --

    #[test]
    fn test_jsonl_error_line_skipping() {
        let bullet = make_bullet("Valid entry", &["tag"], Section::General);
        let record = JsonlRecord::from(&bullet);
        let valid_line = serde_json::to_string(&record).unwrap();

        let input = format!("{valid_line}\n{{invalid json}}\n{valid_line}\n");
        let reader = Cursor::new(input.as_bytes());
        let (imported, result) =
            import_from_reader(reader, ImportFormat::Jsonl, &ImportOptions::default()).unwrap();

        // First valid + second valid (same hash) => 1 imported, 1 skipped, 1 error
        assert_eq!(result.imported, 1);
        assert_eq!(result.skipped, 1);
        assert_eq!(result.errors.len(), 1);
        assert!(result.errors[0].contains("line 2"));
        assert_eq!(imported.len(), 1);
    }

    // -- Tag filtering --

    #[test]
    fn test_tag_filter() {
        let bullets = vec![
            make_bullet("Tip with rust", &["rust"], Section::General),
            make_bullet("Tip with python", &["python"], Section::General),
            make_bullet("Tip with both", &["rust", "python"], Section::General),
        ];

        let filter = ExportFilter {
            tags: Some(vec!["rust".to_string()]),
            section: None,
        };
        let mut buf = Vec::new();
        let count =
            export_to_writer(&bullets, ExportFormat::Json, &mut buf, &filter).unwrap();
        assert_eq!(count, 2); // "rust" and "both"

        let reader = Cursor::new(buf);
        let (imported, _) =
            import_from_reader(reader, ImportFormat::Json, &ImportOptions::default()).unwrap();
        assert_eq!(imported.len(), 2);
        assert!(imported.iter().all(|b| b.tags.contains(&"rust".to_string())));
    }

    // -- Section filtering --

    #[test]
    fn test_section_filter() {
        let bullets = vec![
            make_bullet("Cmd tip", &[], Section::Commands),
            make_bullet("Debug tip", &[], Section::Debugging),
        ];

        let filter = ExportFilter {
            tags: None,
            section: Some(Section::Commands),
        };
        let mut buf = Vec::new();
        let count =
            export_to_writer(&bullets, ExportFormat::Jsonl, &mut buf, &filter).unwrap();
        assert_eq!(count, 1);
    }

    // -- Duplicate detection --

    #[test]
    fn test_duplicate_detection() {
        let bullet = make_bullet("Same content", &[], Section::General);
        let record = JsonlRecord::from(&bullet);
        let line = serde_json::to_string(&record).unwrap();

        let input = format!("{line}\n{line}\n{line}\n");
        let reader = Cursor::new(input.as_bytes());
        let (imported, result) =
            import_from_reader(reader, ImportFormat::Jsonl, &ImportOptions::default()).unwrap();

        assert_eq!(result.imported, 1);
        assert_eq!(result.skipped, 2);
        assert_eq!(imported.len(), 1);
    }

    // -- Force import (skip dedup) --

    #[test]
    fn test_force_import() {
        let bullet = make_bullet("Same content", &[], Section::General);
        let record = JsonlRecord::from(&bullet);
        let line = serde_json::to_string(&record).unwrap();

        let input = format!("{line}\n{line}\n");
        let reader = Cursor::new(input.as_bytes());
        let (imported, result) =
            import_from_reader(reader, ImportFormat::Jsonl, &ImportOptions { force: true })
                .unwrap();

        assert_eq!(result.imported, 2);
        assert_eq!(result.skipped, 0);
        assert_eq!(imported.len(), 2);
    }

    // -- JsonlRecord From<&BulletMetadata> --

    #[test]
    fn test_jsonl_record_from_bullet() {
        let bullet = make_bullet("Test content", &["a", "b"], Section::Architecture);
        let record = JsonlRecord::from(&bullet);
        assert_eq!(record.id, bullet.id);
        assert_eq!(record.content, "Test content");
        assert_eq!(record.hash, bullet.hash);
        assert_eq!(record.section, Section::Architecture);
        assert_eq!(record.tags, vec!["a", "b"]);
        assert_eq!(record.created_at, bullet.created_at);
    }

    // -- BulletMetadata From<JsonlRecord> --

    #[test]
    fn test_bullet_from_jsonl_record() {
        let record = JsonlRecord {
            id: Uuid::new_v4(),
            content: "Imported content".to_string(),
            hash: "abc123".to_string(),
            section: Section::Tools,
            tags: vec!["x".to_string()],
            created_at: Utc::now(),
            metadata: HashMap::new(),
        };
        let bullet = BulletMetadata::from(record.clone());
        assert_eq!(bullet.id, record.id);
        assert_eq!(bullet.content, "Imported content");
        assert_eq!(bullet.hash, "abc123");
        assert_eq!(bullet.section, Section::Tools);
        assert_eq!(bullet.tags, vec!["x"]);
    }

    // -- Empty lines in JSONL are ignored --

    #[test]
    fn test_jsonl_empty_lines_ignored() {
        let bullet = make_bullet("Entry", &[], Section::General);
        let record = JsonlRecord::from(&bullet);
        let line = serde_json::to_string(&record).unwrap();

        let input = format!("\n{line}\n\n\n{line}\n\n");
        let reader = Cursor::new(input.as_bytes());
        let (_, result) =
            import_from_reader(reader, ImportFormat::Jsonl, &ImportOptions::default()).unwrap();
        // Two identical records, first imported, second skipped as duplicate
        assert_eq!(result.imported, 1);
        assert_eq!(result.skipped, 1);
        assert!(result.errors.is_empty());
    }
}
