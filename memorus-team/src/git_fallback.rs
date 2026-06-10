//! GitFallbackStorage: read-only storage backend for team knowledge.
//!
//! Loads bullets from `.ace/playbook.jsonl` (a JSONL file with an optional header line),
//! provides keyword-based search, and supports content-hash deduplication.

use std::collections::HashSet;
use std::io::BufRead;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tracing::warn;

use memorus_core::error::MemoryError;
use memorus_core::models::bullet::BulletMetadata;

use crate::storage_backend::{MandatorySource, StorageBackend, TeamSearchResult};
use crate::types::Enforcement;

/// JSONL header metadata describing the playbook format and embedding config.
#[derive(Debug, Serialize, Deserialize)]
struct PlaybookHeader {
    #[serde(rename = "_header")]
    is_header: bool,
    embedding_model: String,
    embedding_dim: usize,
    version: u32,
}

/// Read-only storage backend that loads team knowledge from a `.ace/playbook.jsonl` file.
///
/// Provides keyword-based search over pre-exported bullets. Vector search falls back
/// to keyword search since an embedder is not available in this context.
#[allow(dead_code)]
pub struct GitFallbackStorage {
    /// Loaded bullets from JSONL.
    bullets: Vec<BulletMetadata>,
    /// Pre-computed embeddings (None = keyword-only mode).
    /// TODO: Load from `.ace/playbook.vec` via mmap when memmap2 is available.
    vectors: Option<Vec<Vec<f32>>>,
    /// Model fingerprint from header.
    model_fingerprint: Option<String>,
    /// Path to JSONL file.
    jsonl_path: PathBuf,
    /// Path to vector cache file.
    vec_cache_path: PathBuf,
    /// Content hashes for dedup.
    content_hashes: HashSet<String>,
}

impl GitFallbackStorage {
    /// Create a new GitFallbackStorage from a JSONL path.
    ///
    /// Detects `.ace/playbook.jsonl` existence, parses content.
    /// On success, attempts to load or build vector cache from `.ace/playbook.vec`.
    pub fn new(jsonl_path: impl Into<PathBuf>) -> Result<Self, MemoryError> {
        let jsonl_path = jsonl_path.into();
        let vec_cache_path = jsonl_path.with_extension("vec");

        if !jsonl_path.exists() {
            return Ok(Self {
                bullets: Vec::new(),
                vectors: None,
                model_fingerprint: None,
                jsonl_path,
                vec_cache_path,
                content_hashes: HashSet::new(),
            });
        }

        let (header, bullets) = Self::parse_jsonl(&jsonl_path)?;
        let model_fingerprint = header.map(|h| h.embedding_model);
        let content_hashes: HashSet<String> =
            bullets.iter().map(|b| b.hash.clone()).collect();

        // TODO: Load vector cache from vec_cache_path via mmap when memmap2 is available.

        Ok(Self {
            bullets,
            vectors: None,
            model_fingerprint,
            jsonl_path,
            vec_cache_path,
            content_hashes,
        })
    }

    /// Parse JSONL file, extracting an optional header and bullet entries.
    ///
    /// The first line may be a header (detected by the `_header` field).
    /// Subsequent lines are `BulletMetadata` JSON objects.
    /// Malformed lines are skipped with a warning log.
    fn parse_jsonl(
        path: &Path,
    ) -> Result<(Option<PlaybookHeader>, Vec<BulletMetadata>), MemoryError> {
        let file = std::fs::File::open(path)?;
        let reader = std::io::BufReader::new(file);

        let mut header: Option<PlaybookHeader> = None;
        let mut bullets: Vec<BulletMetadata> = Vec::new();
        let mut is_first_line = true;

        for (line_num, line_result) in reader.lines().enumerate() {
            let line = match line_result {
                Ok(l) => l,
                Err(e) => {
                    warn!(line = line_num + 1, error = %e, "failed to read line, skipping");
                    continue;
                }
            };

            let trimmed = line.trim();
            if trimmed.is_empty() {
                is_first_line = false;
                continue;
            }

            if is_first_line {
                is_first_line = false;
                // Try parsing as header first.
                if let Ok(h) = serde_json::from_str::<PlaybookHeader>(trimmed) {
                    if h.is_header {
                        header = Some(h);
                        continue;
                    }
                }
                // Not a header; try parsing as a bullet.
                match serde_json::from_str::<BulletMetadata>(trimmed) {
                    Ok(bullet) => bullets.push(bullet),
                    Err(e) => {
                        warn!(line = line_num + 1, error = %e, "malformed JSONL line, skipping");
                    }
                }
                continue;
            }

            // Parse subsequent lines as BulletMetadata.
            match serde_json::from_str::<BulletMetadata>(trimmed) {
                Ok(bullet) => bullets.push(bullet),
                Err(e) => {
                    warn!(line = line_num + 1, error = %e, "malformed JSONL line, skipping");
                }
            }
        }

        Ok((header, bullets))
    }

    /// Keyword-only search (fallback when vectors are unavailable).
    ///
    /// Performs case-insensitive token matching against bullet content, tags,
    /// and key_entities. Scores are normalized by the number of query tokens.
    fn keyword_search(&self, query: &str, top_k: usize) -> Vec<TeamSearchResult> {
        let query_lower = query.to_lowercase();
        let query_tokens: Vec<&str> = query_lower.split_whitespace().collect();

        if query_tokens.is_empty() {
            return vec![];
        }

        let token_count = query_tokens.len() as f64;

        let mut results: Vec<TeamSearchResult> = self
            .bullets
            .iter()
            .filter_map(|bullet| {
                let content_lower = bullet.content.to_lowercase();
                let mut score = 0.0;

                for token in &query_tokens {
                    if content_lower.contains(token) {
                        score += 1.0;
                    }
                    // Boost from matching tags.
                    for tag in &bullet.tags {
                        if tag.to_lowercase().contains(token) {
                            score += 0.5;
                        }
                    }
                    // Boost from matching key entities.
                    for entity in &bullet.key_entities {
                        if entity.to_lowercase().contains(token) {
                            score += 0.3;
                        }
                    }
                }

                let normalized = score / token_count;
                if normalized > 0.0 {
                    // git-fallback is an attacker-writable file (.ace/playbook.jsonl):
                    // never read enforcement from its freeform metadata. Tag every
                    // bullet External (enforcement advisory) so a "Mandatory" line is
                    // demoted at the merge gate unless later HMAC-verified.
                    Some(TeamSearchResult::with_provenance(
                        bullet.clone(),
                        normalized,
                        Enforcement::Suggested,
                        MandatorySource::External,
                    ))
                } else {
                    None
                }
            })
            .collect();

        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results.truncate(top_k);
        results
    }

    /// Vector search using cosine similarity.
    ///
    /// Without an embedder for query encoding, this falls back to keyword search.
    #[allow(dead_code)]
    fn vector_search(&self, query: &str, top_k: usize) -> Vec<TeamSearchResult> {
        // Without query embedding capability, fall back to keyword search.
        // TODO: Integrate with embedder when available.
        self.keyword_search(query, top_k)
    }

    /// Check if a content hash already exists (for dedup with Local Pool).
    pub fn has_hash(&self, hash: &str) -> bool {
        self.content_hashes.contains(hash)
    }

    /// Number of loaded bullets.
    pub fn bullet_count(&self) -> usize {
        self.bullets.len()
    }

    /// Read-only access to loaded bullets (used by export/index generation).
    pub fn bullets(&self) -> &[BulletMetadata] {
        &self.bullets
    }

    /// Embedding model fingerprint from the playbook header, if any.
    pub fn model_fingerprint(&self) -> Option<&str> {
        self.model_fingerprint.as_deref()
    }
}

#[async_trait]
impl StorageBackend for GitFallbackStorage {
    async fn search(
        &self,
        query: &str,
        top_k: usize,
    ) -> Result<Vec<TeamSearchResult>, MemoryError> {
        // Use keyword search (vector search requires an embedder not available here).
        Ok(self.keyword_search(query, top_k))
    }

    fn name(&self) -> &str {
        "git-fallback"
    }

    fn is_available(&self) -> bool {
        self.jsonl_path.exists() && !self.bullets.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RAII guard that deletes a temp file on drop.
    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new(name: &str, content: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "memorus_test_{}_{}.jsonl",
                name,
                uuid::Uuid::new_v4()
            ));
            std::fs::write(&path, content).expect("write temp file");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    /// Helper: create a valid BulletMetadata JSON string.
    fn bullet_json(content: &str, tags: &[&str], entities: &[&str]) -> String {
        let bullet = BulletMetadata::new(content.to_string());
        let mut val = serde_json::to_value(&bullet).unwrap();
        let obj = val.as_object_mut().unwrap();
        obj.insert(
            "tags".to_string(),
            serde_json::Value::Array(
                tags.iter()
                    .map(|t| serde_json::Value::String(t.to_string()))
                    .collect(),
            ),
        );
        obj.insert(
            "key_entities".to_string(),
            serde_json::Value::Array(
                entities
                    .iter()
                    .map(|e| serde_json::Value::String(e.to_string()))
                    .collect(),
            ),
        );
        serde_json::to_string(&val).unwrap()
    }

    /// Helper: create a header JSON string.
    fn header_json() -> String {
        serde_json::to_string(&PlaybookHeader {
            is_header: true,
            embedding_model: "test-model-v1".to_string(),
            embedding_dim: 384,
            version: 1,
        })
        .unwrap()
    }

    #[test]
    fn test_parse_jsonl_with_header() {
        let b1 = bullet_json("Use cargo test for testing", &["cargo"], &["rust"]);
        let b2 = bullet_json("Run clippy for linting", &["clippy"], &["rust"]);
        let content = format!("{}\n{}\n{}\n", header_json(), b1, b2);
        let f = TempFile::new("header", &content);

        let (header, bullets) = GitFallbackStorage::parse_jsonl(f.path()).unwrap();
        assert!(header.is_some());
        let h = header.unwrap();
        assert!(h.is_header);
        assert_eq!(h.embedding_model, "test-model-v1");
        assert_eq!(h.embedding_dim, 384);
        assert_eq!(h.version, 1);
        assert_eq!(bullets.len(), 2);
        assert_eq!(bullets[0].content, "Use cargo test for testing");
        assert_eq!(bullets[1].content, "Run clippy for linting");
    }

    #[test]
    fn test_parse_jsonl_without_header() {
        let b1 = bullet_json("First bullet", &[], &[]);
        let content = format!("{}\n", b1);
        let f = TempFile::new("no_header", &content);

        let (header, bullets) = GitFallbackStorage::parse_jsonl(f.path()).unwrap();
        assert!(header.is_none());
        assert_eq!(bullets.len(), 1);
        assert_eq!(bullets[0].content, "First bullet");
    }

    #[test]
    fn test_parse_jsonl_skips_malformed_lines() {
        let b1 = bullet_json("Good bullet", &[], &[]);
        let content = format!("{}\n{}\n{}\n", header_json(), b1, "not valid json!!!");
        let f = TempFile::new("malformed", &content);

        let (header, bullets) = GitFallbackStorage::parse_jsonl(f.path()).unwrap();
        assert!(header.is_some());
        assert_eq!(bullets.len(), 1);
        assert_eq!(bullets[0].content, "Good bullet");
    }

    #[test]
    fn test_parse_jsonl_skips_empty_lines() {
        let b1 = bullet_json("Bullet one", &[], &[]);
        let b2 = bullet_json("Bullet two", &[], &[]);
        let content = format!("{}\n\n{}\n\n{}\n", header_json(), b1, b2);
        let f = TempFile::new("empty_lines", &content);

        let (header, bullets) = GitFallbackStorage::parse_jsonl(f.path()).unwrap();
        assert!(header.is_some());
        assert_eq!(bullets.len(), 2);
    }

    #[test]
    fn test_keyword_search_basic_match() {
        let b1 = bullet_json("Use cargo test for testing", &["cargo"], &["rust"]);
        let b2 = bullet_json("Run clippy for linting", &["clippy"], &["rust"]);
        let content = format!("{}\n{}\n", b1, b2);
        let f = TempFile::new("kw_basic", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        let results = storage.keyword_search("cargo", 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].bullet.content, "Use cargo test for testing");
        assert!(results[0].score > 0.0);
    }

    #[test]
    fn test_keyword_search_multi_token() {
        let b1 = bullet_json("Use cargo test for testing", &["cargo"], &["rust"]);
        let b2 = bullet_json("Run clippy for linting", &["clippy"], &["rust"]);
        let content = format!("{}\n{}\n", b1, b2);
        let f = TempFile::new("kw_multi", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        // "cargo test" matches b1 on both tokens.
        let results = storage.keyword_search("cargo test", 10);
        assert!(!results.is_empty());
        assert_eq!(results[0].bullet.content, "Use cargo test for testing");
        // Both tokens matched in content (score per token = 1.0 + tag 0.5 for "cargo"),
        // so normalized score > 0.5.
        assert!(results[0].score > 0.5);
    }

    #[test]
    fn test_keyword_search_tag_boost() {
        let b1 = bullet_json("Some content about tools", &["rust", "cargo"], &[]);
        let content = format!("{}\n", b1);
        let f = TempFile::new("kw_tag", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        // "rust" is in tags but not content.
        let results = storage.keyword_search("rust", 10);
        assert_eq!(results.len(), 1);
        assert!(results[0].score > 0.0);
    }

    #[test]
    fn test_keyword_search_entity_boost() {
        let b1 = bullet_json("Some generic content", &[], &["python", "flask"]);
        let content = format!("{}\n", b1);
        let f = TempFile::new("kw_entity", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        let results = storage.keyword_search("python", 10);
        assert_eq!(results.len(), 1);
        assert!(results[0].score > 0.0);
    }

    #[test]
    fn test_keyword_search_empty_query() {
        let b1 = bullet_json("Some content", &[], &[]);
        let content = format!("{}\n", b1);
        let f = TempFile::new("kw_empty", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        let results = storage.keyword_search("", 10);
        assert!(results.is_empty());
    }

    #[test]
    fn test_keyword_search_whitespace_only_query() {
        let b1 = bullet_json("Some content", &[], &[]);
        let content = format!("{}\n", b1);
        let f = TempFile::new("kw_ws", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        let results = storage.keyword_search("   ", 10);
        assert!(results.is_empty());
    }

    #[test]
    fn test_keyword_search_no_match() {
        let b1 = bullet_json("Use cargo test for testing", &["cargo"], &["rust"]);
        let content = format!("{}\n", b1);
        let f = TempFile::new("kw_nomatch", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        let results = storage.keyword_search("zzzznonexistent", 10);
        assert!(results.is_empty());
    }

    #[test]
    fn test_keyword_search_top_k_limit() {
        let b1 = bullet_json("Alpha content rust", &[], &[]);
        let b2 = bullet_json("Beta content rust", &[], &[]);
        let b3 = bullet_json("Gamma content rust", &[], &[]);
        let content = format!("{}\n{}\n{}\n", b1, b2, b3);
        let f = TempFile::new("kw_topk", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        let results = storage.keyword_search("rust", 2);
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_keyword_search_case_insensitive() {
        let b1 = bullet_json("Use CARGO Test for Testing", &["Cargo"], &["Rust"]);
        let content = format!("{}\n", b1);
        let f = TempFile::new("kw_case", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        let results = storage.keyword_search("cargo test", 10);
        assert!(!results.is_empty());
        assert_eq!(results[0].bullet.content, "Use CARGO Test for Testing");
    }

    #[test]
    fn test_is_available_with_data() {
        let b1 = bullet_json("Some bullet", &[], &[]);
        let content = format!("{}\n", b1);
        let f = TempFile::new("avail_data", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        assert!(storage.is_available());
    }

    #[test]
    fn test_is_available_no_file() {
        let storage =
            GitFallbackStorage::new("/nonexistent/path/playbook.jsonl").unwrap();
        assert!(!storage.is_available());
    }

    #[test]
    fn test_is_available_empty_file() {
        let f = TempFile::new("avail_empty", "");
        let storage = GitFallbackStorage::new(f.path()).unwrap();
        assert!(!storage.is_available());
    }

    #[test]
    fn test_has_hash_dedup() {
        let b1 = bullet_json("Some content for hashing", &[], &[]);
        let content = format!("{}\n", b1);
        let f = TempFile::new("hash_dedup", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        // The hash is computed by BulletMetadata::new.
        let known_hash = storage.bullets[0].hash.clone();
        assert!(storage.has_hash(&known_hash));
        assert!(!storage.has_hash("nonexistent_hash"));
    }

    #[test]
    fn test_bullet_count() {
        let b1 = bullet_json("First", &[], &[]);
        let b2 = bullet_json("Second", &[], &[]);
        let content = format!("{}\n{}\n", b1, b2);
        let f = TempFile::new("count", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        assert_eq!(storage.bullet_count(), 2);
    }

    #[test]
    fn test_bullet_count_empty() {
        let storage =
            GitFallbackStorage::new("/nonexistent/path/playbook.jsonl").unwrap();
        assert_eq!(storage.bullet_count(), 0);
    }

    #[test]
    fn test_name() {
        let storage =
            GitFallbackStorage::new("/nonexistent/path/playbook.jsonl").unwrap();
        assert_eq!(storage.name(), "git-fallback");
    }

    #[tokio::test]
    async fn test_storage_backend_search() {
        let b1 = bullet_json("Use cargo test for testing", &["cargo"], &["rust"]);
        let b2 = bullet_json("Run clippy for linting", &["clippy"], &["rust"]);
        let content = format!("{}\n{}\n", b1, b2);
        let f = TempFile::new("backend_search", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        let results = storage.search("cargo", 10).await.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].bullet.content, "Use cargo test for testing");
    }

    #[tokio::test]
    async fn test_storage_backend_empty_search() {
        let b1 = bullet_json("Some content", &[], &[]);
        let content = format!("{}\n", b1);
        let f = TempFile::new("backend_empty", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        let results = storage.search("", 10).await.unwrap();
        assert!(results.is_empty());
    }

    #[test]
    fn test_vector_search_falls_back_to_keyword() {
        let b1 = bullet_json("Use cargo test for testing", &["cargo"], &["rust"]);
        let content = format!("{}\n", b1);
        let f = TempFile::new("vec_fallback", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        let results = storage.vector_search("cargo", 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].bullet.content, "Use cargo test for testing");
    }

    #[test]
    fn test_new_with_header_extracts_model_fingerprint() {
        let b1 = bullet_json("Some content", &[], &[]);
        let content = format!("{}\n{}\n", header_json(), b1);
        let f = TempFile::new("model_fp", &content);

        let storage = GitFallbackStorage::new(f.path()).unwrap();
        assert_eq!(
            storage.model_fingerprint.as_deref(),
            Some("test-model-v1")
        );
    }

    #[test]
    fn test_vec_cache_path_derived() {
        let storage = GitFallbackStorage::new("/some/path/playbook.jsonl").unwrap();
        assert_eq!(
            storage.vec_cache_path,
            PathBuf::from("/some/path/playbook.vec")
        );
    }
}
