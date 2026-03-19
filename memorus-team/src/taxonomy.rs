//! Tag Taxonomy: normalization, alias resolution, and category management.
//!
//! Provides preset language/framework/domain/practice categories with alias
//! mappings, case-insensitive lookup, and optional vector-based fuzzy matching
//! via an Embedder trait object.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, RwLock};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};

use memorus_core::error::MemoryError;
use memorus_core::traits::Embedder;

// ---------------------------------------------------------------------------
// Preset constants
// ---------------------------------------------------------------------------

/// Preset tag categories with canonical tag names.
pub static PRESET_CATEGORIES: LazyLock<HashMap<&'static str, Vec<&'static str>>> =
    LazyLock::new(|| {
        let mut m = HashMap::new();
        m.insert(
            "languages",
            vec![
                "python",
                "rust",
                "typescript",
                "javascript",
                "go",
                "java",
                "c",
                "cpp",
                "csharp",
                "ruby",
                "swift",
                "kotlin",
                "php",
                "scala",
                "haskell",
                "elixir",
                "dart",
                "lua",
                "r",
                "sql",
            ],
        );
        m.insert(
            "frameworks",
            vec![
                "react",
                "vue",
                "angular",
                "django",
                "fastapi",
                "flask",
                "express",
                "nextjs",
                "nuxt",
                "svelte",
                "actix",
                "axum",
                "spring",
                "rails",
                "laravel",
                "gin",
                "echo",
            ],
        );
        m.insert(
            "domains",
            vec![
                "security",
                "architecture",
                "testing",
                "devops",
                "database",
                "networking",
                "concurrency",
                "api-design",
                "ci-cd",
                "monitoring",
                "observability",
                "cloud",
                "containerization",
                "microservices",
            ],
        );
        m.insert(
            "practices",
            vec![
                "error-handling",
                "performance",
                "debugging",
                "logging",
                "code-review",
                "refactoring",
                "documentation",
                "dependency-management",
                "version-control",
                "configuration",
                "deployment",
            ],
        );
        m
    });

/// Preset alias mappings: variant -> canonical name.
pub static PRESET_ALIASES: LazyLock<HashMap<&'static str, &'static str>> = LazyLock::new(|| {
    let mut m = HashMap::new();
    // Python aliases
    m.insert("py", "python");
    m.insert("Python3", "python");
    m.insert("python3", "python");
    // Rust
    m.insert("rs", "rust");
    // TypeScript
    m.insert("ts", "typescript");
    m.insert("TS", "typescript");
    // JavaScript
    m.insert("js", "javascript");
    m.insert("JS", "javascript");
    // Go
    m.insert("golang", "go");
    // C++
    m.insert("c++", "cpp");
    m.insert("C++", "cpp");
    // C#
    m.insert("c#", "csharp");
    m.insert("C#", "csharp");
    // React
    m.insert("reactjs", "react");
    m.insert("React.js", "react");
    m.insert("react.js", "react");
    // Vue
    m.insert("vuejs", "vue");
    m.insert("Vue.js", "vue");
    m.insert("vue.js", "vue");
    // Angular
    m.insert("angularjs", "angular");
    // Next.js
    m.insert("next.js", "nextjs");
    m.insert("Next.js", "nextjs");
    // Nuxt.js
    m.insert("nuxt.js", "nuxt");
    m.insert("Nuxt.js", "nuxt");
    // Kubernetes
    m.insert("k8s", "kubernetes");
    m.insert("K8S", "kubernetes");
    // Database
    m.insert("db", "database");
    m.insert("DB", "database");
    // CI/CD
    m.insert("ci/cd", "ci-cd");
    m.insert("CI/CD", "ci-cd");
    // Performance
    m.insert("perf", "performance");
    // Documentation
    m.insert("docs", "documentation");
    m.insert("doc", "documentation");
    m
});

// ---------------------------------------------------------------------------
// TagTaxonomy
// ---------------------------------------------------------------------------

/// Complete tag taxonomy with categories, aliases, and normalization caches.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TagTaxonomy {
    /// Schema version for forward compatibility.
    pub version: u32,
    /// Timestamp of the last taxonomy update.
    pub updated_at: DateTime<Utc>,
    /// Category name -> list of canonical tags.
    pub categories: HashMap<String, Vec<String>>,
    /// Alias -> canonical tag.
    pub aliases: HashMap<String, String>,

    /// Flattened set of all canonical tags (built on demand).
    #[serde(skip)]
    all_tags_cache: Option<HashSet<String>>,
    /// Lowercase string -> canonical tag mapping (built on demand).
    #[serde(skip)]
    lower_map_cache: Option<HashMap<String, String>>,
}

impl TagTaxonomy {
    /// Create a new empty taxonomy.
    pub fn new(
        version: u32,
        updated_at: DateTime<Utc>,
        categories: HashMap<String, Vec<String>>,
        aliases: HashMap<String, String>,
    ) -> Self {
        Self {
            version,
            updated_at,
            categories,
            aliases,
            all_tags_cache: None,
            lower_map_cache: None,
        }
    }

    /// Build a `TagTaxonomy` from the built-in preset constants.
    pub fn from_presets() -> Self {
        let categories: HashMap<String, Vec<String>> = PRESET_CATEGORIES
            .iter()
            .map(|(k, v)| (k.to_string(), v.iter().map(|s| s.to_string()).collect()))
            .collect();
        let aliases: HashMap<String, String> = PRESET_ALIASES
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();

        Self {
            version: 1,
            updated_at: Utc::now(),
            categories,
            aliases,
            all_tags_cache: None,
            lower_map_cache: None,
        }
    }

    /// Return the set of all canonical tags across every category.
    /// Builds and caches the result on first call.
    pub fn all_tags(&mut self) -> &HashSet<String> {
        if self.all_tags_cache.is_none() {
            let mut set = HashSet::new();
            for tags in self.categories.values() {
                for tag in tags {
                    set.insert(tag.clone());
                }
            }
            self.all_tags_cache = Some(set);
        }
        self.all_tags_cache.as_ref().unwrap()
    }

    /// Return a lowercase -> canonical tag mapping.
    /// Builds and caches the result on first call.
    pub fn lower_map(&mut self) -> &HashMap<String, String> {
        if self.lower_map_cache.is_none() {
            // Ensure all_tags cache is populated.
            if self.all_tags_cache.is_none() {
                let mut set = HashSet::new();
                for tags in self.categories.values() {
                    for tag in tags {
                        set.insert(tag.clone());
                    }
                }
                self.all_tags_cache = Some(set);
            }

            let mut map = HashMap::new();
            for tag in self.all_tags_cache.as_ref().unwrap() {
                map.insert(tag.to_lowercase(), tag.clone());
            }
            self.lower_map_cache = Some(map);
        }
        self.lower_map_cache.as_ref().unwrap()
    }

    /// Invalidate internal caches (call after mutating categories/aliases).
    pub fn invalidate_cache(&mut self) {
        self.all_tags_cache = None;
        self.lower_map_cache = None;
    }

    /// Normalize a single tag through the alias -> exact -> case-insensitive pipeline.
    ///
    /// Returns the canonical form if found, otherwise returns the input unchanged.
    pub fn normalize(&mut self, tag: &str) -> String {
        // 1. Exact alias match.
        if let Some(canonical) = self.aliases.get(tag) {
            return canonical.clone();
        }

        // 2. Exact match in known tags.
        let all = self.all_tags();
        if all.contains(tag) {
            return tag.to_string();
        }

        // 3. Case-insensitive match.
        let lower = tag.to_lowercase();
        let lmap = self.lower_map();
        if let Some(canonical) = lmap.get(&lower) {
            return canonical.clone();
        }

        // 4. No match: return input unchanged.
        tag.to_string()
    }

    /// Normalize a slice of tags, returning deduplicated canonical forms.
    pub fn normalize_tags(&mut self, tags: &[String]) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut result = Vec::with_capacity(tags.len());
        for tag in tags {
            let normalized = self.normalize(tag);
            if seen.insert(normalized.clone()) {
                result.push(normalized);
            }
        }
        result
    }

    /// Merge another taxonomy into this one, adding new categories/tags/aliases.
    ///
    /// Does not remove existing entries. Conflicting aliases are overwritten
    /// by the `other` taxonomy (server wins).
    pub fn merge(&mut self, other: &TagTaxonomy) {
        for (category, tags) in &other.categories {
            let entry = self
                .categories
                .entry(category.clone())
                .or_default();
            let existing: HashSet<String> = entry.iter().cloned().collect();
            for tag in tags {
                if !existing.contains(tag) {
                    entry.push(tag.clone());
                }
            }
        }

        for (alias, canonical) in &other.aliases {
            self.aliases.insert(alias.clone(), canonical.clone());
        }

        if other.updated_at > self.updated_at {
            self.updated_at = other.updated_at;
            self.version = other.version;
        }

        self.invalidate_cache();
    }
}

// ---------------------------------------------------------------------------
// TaxonomyResolver
// ---------------------------------------------------------------------------

/// Thread-safe resolver that lazy-loads and caches the tag taxonomy.
///
/// Loading priority chain:
/// 1. Server taxonomy (via `AceSyncClient::pull_taxonomy`)
/// 2. Local cache file (`~/.memorus/taxonomy-{team_id}.json`)
/// 3. Git fallback (`.ace/taxonomy.json` in project root)
/// 4. Built-in presets
pub struct TaxonomyResolver {
    inner: RwLock<Option<TagTaxonomy>>,
}

impl TaxonomyResolver {
    /// Create a new resolver (taxonomy is loaded lazily on first access).
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(None),
        }
    }

    /// Get a clone of the current taxonomy, loading from presets if needed.
    pub fn taxonomy(&self) -> TagTaxonomy {
        {
            let guard = self.inner.read().unwrap();
            if let Some(ref t) = *guard {
                return t.clone();
            }
        }
        // Lazy init with presets.
        let mut guard = self.inner.write().unwrap();
        if guard.is_none() {
            *guard = Some(TagTaxonomy::from_presets());
        }
        guard.as_ref().unwrap().clone()
    }

    /// Replace the internal taxonomy (e.g., after server sync).
    pub fn reload(&self, taxonomy: TagTaxonomy) {
        let mut guard = self.inner.write().unwrap();
        *guard = Some(taxonomy);
    }

    /// Normalize a single tag. If `embedder` is provided and the tag is unknown,
    /// attempts vector-based fuzzy matching against known tags.
    pub async fn normalize(
        &self,
        tag: &str,
        embedder: Option<&dyn Embedder>,
    ) -> String {
        let mut taxonomy = self.taxonomy();

        // Try standard normalization first.
        let result = taxonomy.normalize(tag);

        // If unchanged and we have an embedder, try vector similarity.
        if result == tag {
            if let Some(emb) = embedder {
                if let Some(matched) = self.vector_fallback(tag, &mut taxonomy, emb).await {
                    return matched;
                }
            }
        }

        result
    }

    /// Normalize a slice of tags with optional embedding fallback.
    pub async fn normalize_tags(
        &self,
        tags: &[String],
        embedder: Option<&dyn Embedder>,
    ) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut result = Vec::with_capacity(tags.len());
        for tag in tags {
            let normalized = self.normalize(tag, embedder).await;
            if seen.insert(normalized.clone()) {
                result.push(normalized);
            }
        }
        result
    }

    /// Attempt to pull taxonomy from the server and merge.
    ///
    /// Stub: in the current implementation this is a no-op because
    /// `AceSyncClient::pull_taxonomy` returns an empty taxonomy.
    pub async fn update_from_server(
        &self,
        client: &crate::sync_client::AceSyncClient,
        team_id: &str,
    ) -> Result<(), MemoryError> {
        let server_taxonomy = client.pull_taxonomy(team_id).await?;
        let mut current = self.taxonomy();
        current.merge(&server_taxonomy);
        self.reload(current);
        debug!(team_id = team_id, "taxonomy updated from server");
        Ok(())
    }

    /// Load taxonomy using the priority chain:
    /// 1. Local cache file
    /// 2. Git fallback
    /// 3. Built-in presets
    pub fn load(&self, team_id: &str, project_root: Option<&Path>) {
        // Try local cache.
        if let Some(cached) = load_taxonomy_from_cache(team_id) {
            debug!(team_id = team_id, "loaded taxonomy from cache");
            self.reload(cached);
            return;
        }

        // Try git fallback.
        if let Some(root) = project_root {
            if let Some(git_tax) = load_taxonomy_from_git_fallback(root) {
                debug!("loaded taxonomy from git fallback");
                self.reload(git_tax);
                return;
            }
        }

        // Fall back to presets (lazy init will handle this).
        debug!("using preset taxonomy");
    }

    /// Vector-based fuzzy matching against known tags.
    async fn vector_fallback(
        &self,
        tag: &str,
        taxonomy: &mut TagTaxonomy,
        embedder: &dyn Embedder,
    ) -> Option<String> {
        const SIMILARITY_THRESHOLD: f64 = 0.85;

        let tag_vec = match embedder.embed(tag, None).await {
            Ok(v) => v,
            Err(e) => {
                warn!(error = %e, tag = tag, "failed to embed tag for fuzzy matching");
                return None;
            }
        };

        let all_tags: Vec<String> = taxonomy.all_tags().iter().cloned().collect();
        let mut best_score: f64 = 0.0;
        let mut best_tag: Option<String> = None;

        for known_tag in &all_tags {
            let known_vec = match embedder.embed(known_tag, None).await {
                Ok(v) => v,
                Err(_) => continue,
            };
            let sim = cosine_similarity(&tag_vec, &known_vec);
            if sim > best_score {
                best_score = sim;
                best_tag = Some(known_tag.clone());
            }
        }

        if best_score >= SIMILARITY_THRESHOLD {
            best_tag
        } else {
            None
        }
    }
}

impl Default for TaxonomyResolver {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Cosine similarity
// ---------------------------------------------------------------------------

/// Compute cosine similarity between two f32 vectors.
///
/// Returns 0.0 if either vector has zero magnitude or if lengths differ.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let mut dot: f64 = 0.0;
    let mut mag_a: f64 = 0.0;
    let mut mag_b: f64 = 0.0;

    for (x, y) in a.iter().zip(b.iter()) {
        let xf = *x as f64;
        let yf = *y as f64;
        dot += xf * yf;
        mag_a += xf * xf;
        mag_b += yf * yf;
    }

    let denom = mag_a.sqrt() * mag_b.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

// ---------------------------------------------------------------------------
// Cache persistence helpers
// ---------------------------------------------------------------------------

/// Return the file path for a team's taxonomy cache.
///
/// Location: `~/.memorus/taxonomy-{team_id}.json`
pub fn cache_path(team_id: &str) -> Option<PathBuf> {
    dirs::home_dir().map(|home| {
        home.join(".memorus")
            .join(format!("taxonomy-{team_id}.json"))
    })
}

/// Load taxonomy from the local cache file.
pub fn load_taxonomy_from_cache(team_id: &str) -> Option<TagTaxonomy> {
    let path = cache_path(team_id)?;
    if !path.exists() {
        return None;
    }

    match std::fs::read_to_string(&path) {
        Ok(data) => match serde_json::from_str::<TagTaxonomy>(&data) {
            Ok(t) => {
                debug!(?path, "loaded taxonomy from cache");
                Some(t)
            }
            Err(e) => {
                warn!(?path, error = %e, "failed to parse taxonomy cache");
                None
            }
        },
        Err(e) => {
            warn!(?path, error = %e, "failed to read taxonomy cache");
            None
        }
    }
}

/// Save taxonomy to the local cache file.
pub fn save_taxonomy_to_cache(
    taxonomy: &TagTaxonomy,
    team_id: &str,
) -> Result<(), MemoryError> {
    let path = cache_path(team_id).ok_or_else(|| MemoryError::TeamError {
        message: "cannot determine home directory for taxonomy cache".to_string(),
    })?;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let json = serde_json::to_string_pretty(taxonomy)?;
    std::fs::write(&path, json)?;
    debug!(?path, "saved taxonomy to cache");
    Ok(())
}

/// Load taxonomy from `.ace/taxonomy.json` in the given project root.
pub fn load_taxonomy_from_git_fallback(project_root: &Path) -> Option<TagTaxonomy> {
    let path = project_root.join(".ace").join("taxonomy.json");
    if !path.exists() {
        return None;
    }

    match std::fs::read_to_string(&path) {
        Ok(data) => match serde_json::from_str::<TagTaxonomy>(&data) {
            Ok(t) => {
                debug!(?path, "loaded taxonomy from git fallback");
                Some(t)
            }
            Err(e) => {
                warn!(?path, error = %e, "failed to parse git fallback taxonomy");
                None
            }
        },
        Err(e) => {
            warn!(?path, error = %e, "failed to read git fallback taxonomy");
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- Preset constant tests --

    #[test]
    fn test_preset_categories_language_count() {
        let langs = PRESET_CATEGORIES.get("languages").expect("languages category");
        assert_eq!(langs.len(), 20);
    }

    #[test]
    fn test_preset_categories_framework_count() {
        let fws = PRESET_CATEGORIES.get("frameworks").expect("frameworks category");
        assert_eq!(fws.len(), 17);
    }

    #[test]
    fn test_preset_categories_domain_count() {
        let doms = PRESET_CATEGORIES.get("domains").expect("domains category");
        assert_eq!(doms.len(), 14);
    }

    #[test]
    fn test_preset_categories_practice_count() {
        let prs = PRESET_CATEGORIES.get("practices").expect("practices category");
        assert_eq!(prs.len(), 11);
    }

    #[test]
    fn test_preset_aliases_count() {
        // 33 aliases as specified.
        assert_eq!(PRESET_ALIASES.len(), 33);
    }

    // -- TagTaxonomy tests --

    #[test]
    fn test_from_presets_populates_categories_and_aliases() {
        let t = TagTaxonomy::from_presets();
        assert_eq!(t.categories.len(), 4);
        assert!(!t.aliases.is_empty());
        assert_eq!(t.version, 1);
    }

    #[test]
    fn test_all_tags_returns_flattened_set() {
        let mut t = TagTaxonomy::from_presets();
        let all = t.all_tags();
        // 20 + 17 + 14 + 11 = 62
        assert_eq!(all.len(), 62);
        assert!(all.contains("python"));
        assert!(all.contains("react"));
        assert!(all.contains("security"));
        assert!(all.contains("debugging"));
    }

    #[test]
    fn test_normalize_alias_exact() {
        let mut t = TagTaxonomy::from_presets();
        assert_eq!(t.normalize("py"), "python");
        assert_eq!(t.normalize("rs"), "rust");
        assert_eq!(t.normalize("ts"), "typescript");
        assert_eq!(t.normalize("js"), "javascript");
        assert_eq!(t.normalize("golang"), "go");
        assert_eq!(t.normalize("c++"), "cpp");
        assert_eq!(t.normalize("C#"), "csharp");
        assert_eq!(t.normalize("reactjs"), "react");
        assert_eq!(t.normalize("React.js"), "react");
        assert_eq!(t.normalize("k8s"), "kubernetes");
        assert_eq!(t.normalize("CI/CD"), "ci-cd");
        assert_eq!(t.normalize("perf"), "performance");
        assert_eq!(t.normalize("docs"), "documentation");
    }

    #[test]
    fn test_normalize_exact_canonical() {
        let mut t = TagTaxonomy::from_presets();
        assert_eq!(t.normalize("python"), "python");
        assert_eq!(t.normalize("rust"), "rust");
        assert_eq!(t.normalize("react"), "react");
    }

    #[test]
    fn test_normalize_case_insensitive() {
        let mut t = TagTaxonomy::from_presets();
        assert_eq!(t.normalize("Python"), "python");
        assert_eq!(t.normalize("RUST"), "rust");
        assert_eq!(t.normalize("TypeScript"), "typescript");
        assert_eq!(t.normalize("REACT"), "react");
    }

    #[test]
    fn test_normalize_unknown_tag_passthrough() {
        let mut t = TagTaxonomy::from_presets();
        assert_eq!(t.normalize("unknown-tag"), "unknown-tag");
        assert_eq!(t.normalize("my-custom-tag"), "my-custom-tag");
    }

    #[test]
    fn test_normalize_tags_dedup() {
        let mut t = TagTaxonomy::from_presets();
        let tags = vec![
            "py".to_string(),
            "python".to_string(),
            "Python".to_string(),
            "rs".to_string(),
        ];
        let result = t.normalize_tags(&tags);
        // py, python, Python all resolve to "python" -> deduped to one.
        assert_eq!(result.len(), 2);
        assert_eq!(result[0], "python");
        assert_eq!(result[1], "rust");
    }

    #[test]
    fn test_merge_adds_new_category() {
        let mut base = TagTaxonomy::from_presets();
        let mut other = TagTaxonomy::from_presets();
        other.categories.insert(
            "custom".to_string(),
            vec!["tag-a".to_string(), "tag-b".to_string()],
        );
        other.updated_at = Utc::now();
        other.version = 2;

        base.merge(&other);
        assert!(base.categories.contains_key("custom"));
        assert_eq!(base.categories["custom"].len(), 2);
        assert_eq!(base.version, 2);
    }

    #[test]
    fn test_merge_adds_new_tags_to_existing_category() {
        let mut base = TagTaxonomy::from_presets();
        let mut categories = HashMap::new();
        categories.insert(
            "languages".to_string(),
            vec!["python".to_string(), "zig".to_string()],
        );
        let other = TagTaxonomy::new(1, Utc::now(), categories, HashMap::new());

        let base_lang_count = base.categories["languages"].len();
        base.merge(&other);
        // "python" already exists, "zig" is new.
        assert_eq!(base.categories["languages"].len(), base_lang_count + 1);
        assert!(base.categories["languages"].contains(&"zig".to_string()));
    }

    #[test]
    fn test_merge_overwrites_alias() {
        let mut base = TagTaxonomy::from_presets();
        let mut other = TagTaxonomy::new(1, Utc::now(), HashMap::new(), HashMap::new());
        other
            .aliases
            .insert("py".to_string(), "python3-custom".to_string());

        base.merge(&other);
        assert_eq!(base.aliases["py"], "python3-custom");
    }

    #[test]
    fn test_invalidate_cache_clears_caches() {
        let mut t = TagTaxonomy::from_presets();
        // Populate caches.
        let _ = t.all_tags();
        let _ = t.lower_map();
        assert!(t.all_tags_cache.is_some());
        assert!(t.lower_map_cache.is_some());

        t.invalidate_cache();
        assert!(t.all_tags_cache.is_none());
        assert!(t.lower_map_cache.is_none());
    }

    #[test]
    fn test_cosine_similarity_identical() {
        let a = vec![1.0_f32, 0.0, 0.0];
        let b = vec![1.0_f32, 0.0, 0.0];
        let sim = cosine_similarity(&a, &b);
        assert!((sim - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = vec![1.0_f32, 0.0, 0.0];
        let b = vec![0.0_f32, 1.0, 0.0];
        let sim = cosine_similarity(&a, &b);
        assert!(sim.abs() < 1e-9);
    }

    #[test]
    fn test_cosine_similarity_mismatched_len() {
        let a = vec![1.0_f32, 0.0];
        let b = vec![1.0_f32, 0.0, 0.0];
        assert_eq!(cosine_similarity(&a, &b), 0.0);
    }

    #[test]
    fn test_cosine_similarity_zero_vector() {
        let a = vec![0.0_f32, 0.0, 0.0];
        let b = vec![1.0_f32, 0.0, 0.0];
        assert_eq!(cosine_similarity(&a, &b), 0.0);
    }

    #[test]
    fn test_taxonomy_serde_roundtrip() {
        let t = TagTaxonomy::from_presets();
        let json = serde_json::to_string(&t).expect("serialize");
        let deserialized: TagTaxonomy = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(deserialized.version, t.version);
        assert_eq!(deserialized.categories.len(), t.categories.len());
        assert_eq!(deserialized.aliases.len(), t.aliases.len());
        // Caches should be None after deserialization (skipped).
        assert!(deserialized.all_tags_cache.is_none());
        assert!(deserialized.lower_map_cache.is_none());
    }

    #[test]
    fn test_taxonomy_resolver_lazy_load() {
        let resolver = TaxonomyResolver::new();
        let t = resolver.taxonomy();
        // Should load presets by default.
        assert_eq!(t.categories.len(), 4);
    }

    #[test]
    fn test_taxonomy_resolver_reload() {
        let resolver = TaxonomyResolver::new();
        let mut custom = TagTaxonomy::from_presets();
        custom.version = 99;
        resolver.reload(custom);

        let t = resolver.taxonomy();
        assert_eq!(t.version, 99);
    }

    // -- Additional coverage tests --

    #[test]
    fn test_cache_path_returns_some() {
        let p = cache_path("team1");
        assert!(p.is_some());
        let path_str = p.unwrap().to_string_lossy().to_string();
        assert!(path_str.contains("team1"));
    }

    #[test]
    fn test_load_taxonomy_from_cache_missing() {
        // A team that certainly has no cache file.
        let result = load_taxonomy_from_cache("nonexistent_team_xyz_99999");
        assert!(result.is_none());
    }

    #[test]
    fn test_save_and_load_taxonomy_cache() {
        let team_id = "test_save_load_cache_tmp";
        let taxonomy = TagTaxonomy::from_presets();
        save_taxonomy_to_cache(&taxonomy, team_id).expect("save should succeed");

        let loaded = load_taxonomy_from_cache(team_id);
        assert!(loaded.is_some());
        let loaded = loaded.unwrap();
        assert_eq!(loaded.categories.len(), taxonomy.categories.len());
        assert_eq!(loaded.version, taxonomy.version);

        // Cleanup
        if let Some(p) = cache_path(team_id) {
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn test_load_taxonomy_from_git_fallback_missing() {
        let tmp = tempfile::tempdir().expect("create tmpdir");
        let result = load_taxonomy_from_git_fallback(tmp.path());
        assert!(result.is_none());
    }

    #[test]
    fn test_load_taxonomy_from_git_fallback_valid() {
        let tmp = tempfile::tempdir().expect("create tmpdir");
        let ace_dir = tmp.path().join(".ace");
        std::fs::create_dir_all(&ace_dir).expect("create .ace dir");

        let taxonomy = TagTaxonomy::from_presets();
        let json = serde_json::to_string_pretty(&taxonomy).expect("serialize");
        std::fs::write(ace_dir.join("taxonomy.json"), json).expect("write file");

        let loaded = load_taxonomy_from_git_fallback(tmp.path());
        assert!(loaded.is_some());
        let loaded = loaded.unwrap();
        assert_eq!(loaded.categories.len(), 4);
    }

    #[test]
    fn test_resolver_load_falls_back_to_presets() {
        let resolver = TaxonomyResolver::new();
        resolver.load("nonexistent_team_xyz_99999", None);
        let t = resolver.taxonomy();
        // Should fall back to presets.
        assert_eq!(t.categories.len(), 4);
    }

    #[test]
    fn test_resolver_load_from_git_fallback() {
        let tmp = tempfile::tempdir().expect("create tmpdir");
        let ace_dir = tmp.path().join(".ace");
        std::fs::create_dir_all(&ace_dir).expect("create .ace dir");

        let mut taxonomy = TagTaxonomy::from_presets();
        taxonomy.version = 42;
        let json = serde_json::to_string_pretty(&taxonomy).expect("serialize");
        std::fs::write(ace_dir.join("taxonomy.json"), json).expect("write file");

        let resolver = TaxonomyResolver::new();
        resolver.load("nonexistent_team_xyz_99999", Some(tmp.path()));
        let t = resolver.taxonomy();
        assert_eq!(t.version, 42);
    }

    #[test]
    fn test_normalize_tags_empty() {
        let mut t = TagTaxonomy::from_presets();
        let result = t.normalize_tags(&[]);
        assert!(result.is_empty());
    }

    #[tokio::test]
    async fn test_resolver_normalize_without_embedder() {
        let resolver = TaxonomyResolver::new();
        let result = resolver.normalize("some-unknown-tag-xyz", None).await;
        assert_eq!(result, "some-unknown-tag-xyz");
    }

    #[tokio::test]
    async fn test_resolver_normalize_tags_without_embedder() {
        let resolver = TaxonomyResolver::new();
        let tags = vec![
            "py".to_string(),
            "some-unknown".to_string(),
            "rs".to_string(),
        ];
        let result = resolver.normalize_tags(&tags, None).await;
        assert_eq!(result.len(), 3);
        assert_eq!(result[0], "python");
        assert_eq!(result[1], "some-unknown");
        assert_eq!(result[2], "rust");
    }
}
