//! Synchronous Memory wrapper: bridges Rust async API to Python via block_on.

use std::io::Cursor;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use std::sync::Arc;

use memorus_core::config::MemorusConfig;
use memorus_core::engine::AddOptions;
use memorus_core::import_export::{
    export_to_writer, import_from_reader, ExportFilter, ExportFormat, ImportFormat, ImportOptions,
};
use memorus_core::memory::Memory as RustMemory;
use memorus_core::traits::pipeline::{IngestPipeline, SearchPipeline};

use memorus_ace::pipeline::{AceIngestPipeline, AceSearchPipeline};

use memorus_ace::curator::conflict::detect_bullet_conflicts;
use memorus_ace::curator::Curator;
use memorus_ace::decay::DecayEngine;
use memorus_ace::reflector::anchor::extract_anchors;
use memorus_ace::reflector::inbox::Inbox;
use memorus_ace::topic::cluster::{NoEdges, TopicClusterer};
use memorus_ace::topic::engine::TopicEngine;
use memorus_ace::topic::store::{render_markdown, SqliteTopicStore};
use memorus_ace::topic::summarize::FallbackSummarizer;

use memorus_core::models::{Anchor, BulletMetadata, VerifiedStatus};
use memorus_core::purpose::{
    apply_purpose, load_pool_purpose, load_purpose_file, purpose_template, resolve_purpose_paths,
    tokenize, tokens_contain,
};
use memorus_core::traits::verifier::{VerificationOutcome, Verifier};

use memorus_providers::verifier::FileSystemVerifier;

use chrono::Utc;
use std::path::PathBuf;
use std::time::Instant;

use crate::conversions;
use crate::team;

/// Synchronous Python wrapper around the Rust Memory engine.
///
/// Internally holds a `memorus_core::memory::Memory`.
/// All async operations are bridged via an internal tokio runtime.
#[pyclass]
pub struct Memory {
    inner: RustMemory,
}

#[pymethods]
impl Memory {
    /// Create a new Memory instance.
    ///
    /// Args:
    ///     config: Optional dict of configuration, or a path string to a TOML/YAML file.
    ///             If None, uses default in-memory configuration.
    #[new]
    #[pyo3(signature = (config=None))]
    fn new(config: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let memorus_config = match config {
            Some(obj) => {
                if let Ok(path) = obj.extract::<String>() {
                    // String path to config file
                    MemorusConfig::from_file(&path).map_err(|e| {
                        PyRuntimeError::new_err(format!("Failed to load config: {e}"))
                    })?
                } else if let Ok(dict) = obj.downcast::<PyDict>() {
                    // Python dict config
                    conversions::pydict_to_config(dict)?
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "config must be a file path string or a dict",
                    ));
                }
            }
            None => MemorusConfig::default(),
        };
        let verifier = build_default_verifier(&memorus_config);
        let mut inner = RustMemory::new_with_verifier(memorus_config.clone(), verifier)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to create Memory: {e}")))?;
        // When ACE is enabled, wire the ingest + search pipelines so add()
        // distills/sanitizes and search() ranks/reinforces. When disabled,
        // attach nothing (direct add/search preserved, byte-identical).
        attach_ace_pipelines(&mut inner, &memorus_config)?;
        Ok(Self { inner })
    }

    /// Add content to the memory store.
    ///
    /// Args:
    ///     content: The text content to store.
    ///     metadata: Optional dict of metadata key-value pairs.
    ///     user_id / agent_id / run_id: Optional scoping identifiers.
    ///     infer: Whether to run the ACE distillation pipeline (default False).
    ///     scope: Optional scope ("global" | "project:NAME" | "team:NAME");
    ///         injected into metadata so export/status/search agree on it.
    ///
    /// Returns:
    ///     A dict with 'results' list containing added memory items.
    // Arg count mirrors the Python public API surface; the FFI boundary makes
    // a params struct more awkward than the explicit kwargs PyO3 generates.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (content, metadata=None, user_id=None, agent_id=None, run_id=None, infer=false, scope=None))]
    fn add<'py>(
        &self,
        py: Python<'py>,
        content: &str,
        metadata: Option<&Bound<'py, PyDict>>,
        user_id: Option<&str>,
        agent_id: Option<&str>,
        run_id: Option<&str>,
        infer: bool,
        scope: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut meta = conversions::pydict_to_metadata(metadata)?;
        // Parse the requested scope (default Global) into the typed enum AND
        // keep injecting the legacy `memorus_scope` metadata tag so existing
        // export/status/team read-paths that key off metadata stay correct.
        let parsed_scope = match scope {
            Some(scope) => {
                let map = meta.get_or_insert_with(std::collections::HashMap::new);
                conversions::inject_scope_metadata(map, scope)?;
                conversions::parse_scope_string(scope)?
            }
            None => memorus_core::models::Scope::Global,
        };
        // P0-1 write-half fix: route through add_with_options so the typed
        // `bullet.scope` field is stamped from the request, not just metadata.
        let result = self
            .inner
            .add_with_options(
                content,
                AddOptions {
                    user_id: user_id.map(String::from),
                    agent_id: agent_id.map(String::from),
                    run_id: run_id.map(String::from),
                    metadata: meta,
                    infer,
                    anchors: Vec::new(),
                    scope: parsed_scope,
                },
            )
            .map_err(|e| PyRuntimeError::new_err(format!("add failed: {e}")))?;
        conversions::add_result_to_pydict(py, &result)
    }

    /// Semantic search across stored memories.
    ///
    /// Args:
    ///     query: The search query string.
    ///     config: Optional dict with search params (top_k, min_score, filter, etc.).
    ///     rerank: Optional override to enable/disable reranking.
    ///     scope: Optional scope ("global" | "project:NAME" | "team:NAME");
    ///         AND-combined into the search filter.
    ///
    /// Returns:
    ///     A list of dicts, each containing 'id', 'memory', 'score', 'metadata'.
    #[pyo3(signature = (query, config=None, rerank=None, scope=None))]
    fn search<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        config: Option<&Bound<'py, PyDict>>,
        rerank: Option<bool>,
        scope: Option<&str>,
    ) -> PyResult<PyObject> {
        let (limit, filter, threshold, team_pool_path) = match config {
            Some(dict) => {
                let params = conversions::pydict_to_search_params(dict)?;
                (params.limit, params.filter, params.threshold, params.team_pool_path)
            }
            None => (None, None, None, None),
        };
        // A `team:NAME` scope triggers the read-only shadow-merge path: the
        // local store is searched normally (NO scope filter — team merge spans
        // local + team pools), then team-pool knowledge is merged in. Every
        // other scope keeps the pre-existing filter behavior byte-identical.
        if is_team_scope(scope) {
            // Parse the requested team scope so the merge can re-apply the
            // (team ∪ global) boundary over the local arm. The local search
            // itself runs unfiltered (the merge spans local + team pools); scope
            // filtering happens inside the merge over the reconstructed bullets.
            let team_scope_parsed =
                conversions::parse_scope_string(scope.unwrap_or("global"))?;
            let local = self
                .inner
                .search(query, limit, filter, threshold, rerank)
                .map_err(|e| PyRuntimeError::new_err(format!("search failed: {e}")))?;
            let top_k = limit.unwrap_or(local.len().max(1));
            let merged = team::team_shadow_merge_blocking(
                &team_search_runtime()?,
                &local,
                query,
                top_k,
                team_pool_path,
                Some(team_scope_parsed),
            )?;
            return Ok(team::merged_results_to_pylist(py, &merged)?.into_any().unbind());
        }
        let filter = apply_scope_filter(filter, scope)?;
        let results = self
            .inner
            .search(query, limit, filter, threshold, rerank)
            .map_err(|e| PyRuntimeError::new_err(format!("search failed: {e}")))?;
        Ok(conversions::search_results_to_pylist(py, &results)?.into_any().unbind())
    }

    /// Retrieve all memories.
    ///
    /// Args:
    ///     user_id / agent_id / run_id: Optional scoping identifiers.
    ///     limit: Optional maximum number of records to return.
    ///
    /// Returns:
    ///     A list of dicts, each representing a BulletMetadata.
    #[pyo3(signature = (user_id=None, agent_id=None, run_id=None, limit=None))]
    fn get_all<'py>(
        &self,
        py: Python<'py>,
        user_id: Option<&str>,
        agent_id: Option<&str>,
        run_id: Option<&str>,
        limit: Option<usize>,
    ) -> PyResult<PyObject> {
        let results = self
            .inner
            .get_all(user_id, agent_id, run_id, limit)
            .map_err(|e| PyRuntimeError::new_err(format!("get_all failed: {e}")))?;
        Ok(conversions::bullets_to_pylist(py, &results)?.into_any().unbind())
    }

    /// Retrieve a single memory by ID.
    ///
    /// Args:
    ///     id: The memory record ID.
    ///
    /// Returns:
    ///     A dict representing the BulletMetadata.
    fn get<'py>(&self, py: Python<'py>, id: &str) -> PyResult<PyObject> {
        let result = self
            .inner
            .get(id)
            .map_err(|e| PyRuntimeError::new_err(format!("get failed: {e}")))?;
        Ok(conversions::bullet_to_pydict(py, &result)?.into_any().unbind())
    }

    /// Update the content of an existing memory.
    ///
    /// Args:
    ///     id: The memory record ID.
    ///     content: The new text content.
    fn update(&self, id: &str, content: &str) -> PyResult<()> {
        self.inner
            .update(id, content)
            .map_err(|e| PyRuntimeError::new_err(format!("update failed: {e}")))?;
        Ok(())
    }

    /// Delete a single memory by ID.
    ///
    /// Args:
    ///     id: The memory record ID.
    fn delete(&self, id: &str) -> PyResult<()> {
        self.inner
            .delete(id)
            .map_err(|e| PyRuntimeError::new_err(format!("delete failed: {e}")))
    }

    /// Delete all memories in the store.
    ///
    /// Args:
    ///     user_id / agent_id / run_id: Optional scoping identifiers; when all
    ///         are None every record is removed.
    #[pyo3(signature = (user_id=None, agent_id=None, run_id=None))]
    fn delete_all(
        &self,
        user_id: Option<&str>,
        agent_id: Option<&str>,
        run_id: Option<&str>,
    ) -> PyResult<()> {
        self.inner
            .delete_all(user_id, agent_id, run_id)
            .map_err(|e| PyRuntimeError::new_err(format!("delete_all failed: {e}")))
    }

    /// Retrieve the change history for a memory.
    ///
    /// Args:
    ///     id: The memory record ID.
    ///
    /// Returns:
    ///     A list of dicts, each representing a HistoryEntry.
    fn history<'py>(&self, py: Python<'py>, id: &str) -> PyResult<PyObject> {
        let results = self
            .inner
            .history(id)
            .map_err(|e| PyRuntimeError::new_err(format!("history failed: {e}")))?;
        Ok(conversions::history_entries_to_pylist(py, &results)?.into_any().unbind())
    }

    /// Reset the entire memory store, removing all records.
    #[pyo3(signature = ())]
    fn reset(&self) -> PyResult<()> {
        self.inner
            .reset()
            .map_err(|e| PyRuntimeError::new_err(format!("reset failed: {e}")))
    }

    /// Drain and await any in-flight recall reinforcement write-backs.
    ///
    /// ACE search spawns recall-count/decay-weight updates off the request
    /// path for latency; this blocks until they have all persisted. Call it
    /// before reading back recall stats or at shutdown. A no-op when ACE search
    /// is disabled (no tasks are ever spawned).
    #[pyo3(signature = ())]
    fn flush_recall_writebacks(&self) {
        self.inner.flush_recall_writebacks();
    }

    // -----------------------------------------------------------------------
    // High-level operations (mirror memorus.core.memory.Memory)
    // -----------------------------------------------------------------------

    /// Compute store-wide statistics over the bullet corpus.
    ///
    /// Returns:
    ///     A dict {total, ace_enabled, sections, knowledge_types,
    ///     avg_decay_weight}.
    #[pyo3(signature = (user_id=None))]
    fn status<'py>(&self, py: Python<'py>, user_id: Option<&str>) -> PyResult<Bound<'py, PyDict>> {
        let bullets = self
            .inner
            .get_all(user_id, None, None, None)
            .map_err(|e| PyRuntimeError::new_err(format!("status failed: {e}")))?;
        conversions::status_to_pydict(py, &bullets, self.inner.config().ace.enabled)
    }

    /// Return the engine's resolved configuration as a JSON string.
    ///
    /// Serializes the canonical nested `MemorusConfig` the engine actually
    /// runs on, so callers (and round-trip tests) can observe how a supplied
    /// dict/file was translated without poking engine internals.
    fn config_json(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.config())
            .map_err(|e| PyRuntimeError::new_err(format!("config_json failed: {e}")))
    }

    /// Detect pairwise conflicts across the stored corpus.
    ///
    /// Mirrors the CLI `conflicts` command: an O(n^2) pairwise scan using the
    /// pure `detect_bullet_conflicts` function with a placeholder similarity.
    ///
    /// Returns:
    ///     A list of conflict dicts.
    #[pyo3(signature = (user_id=None))]
    fn detect_conflicts(&self, py: Python<'_>, user_id: Option<&str>) -> PyResult<PyObject> {
        let bullets = self
            .inner
            .get_all(user_id, None, None, None)
            .map_err(|e| PyRuntimeError::new_err(format!("detect_conflicts failed: {e}")))?;
        let conflicts = collect_pairwise_conflicts(&bullets);
        Ok(conversions::conflicts_to_pylist(py, &conflicts)?
            .into_any()
            .unbind())
    }

    /// Run a corpus-wide consolidation scan (dedup + conflict detection).
    ///
    /// Returns:
    ///     A dict {merge_groups, redundant, conflicts, pairs_compared} where
    ///     `conflicts` is the same list shape produced by `detect_conflicts`.
    #[pyo3(signature = (max_per_pass=5000, user_id=None))]
    fn consolidate_scan<'py>(
        &self,
        py: Python<'py>,
        max_per_pass: usize,
        user_id: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let bullets = self
            .inner
            .get_all(user_id, None, None, None)
            .map_err(|e| PyRuntimeError::new_err(format!("consolidate_scan failed: {e}")))?;
        // Construct the curator from the loaded config so the configured
        // `[ace.curator]` dedup/conflict thresholds reach the consolidation
        // scan (bridged via memorus_ace::config_bridge), instead of always
        // using the ace default.
        let curator = Curator::new((&self.inner.config().ace.curator).into());
        let result = curator.consolidate_corpus(&bullets, max_per_pass);
        consolidate_result_to_pydict(py, &result)
    }

    /// Export the corpus in the requested format.
    ///
    /// Args:
    ///     format: "json" (returns a dict envelope) or "markdown"/"jsonl"
    ///         (returns a string).
    ///     scope: Optional scope filter ("global" | "project:NAME" |
    ///         "team:NAME").
    ///
    /// Returns:
    ///     A dict (JSON) or a str (Markdown/JSONL).
    #[pyo3(signature = (format="json", scope=None))]
    fn export(&self, py: Python<'_>, format: &str, scope: Option<&str>) -> PyResult<PyObject> {
        let mut bullets = self
            .inner
            .get_all(None, None, None, None)
            .map_err(|e| PyRuntimeError::new_err(format!("export failed: {e}")))?;
        if let Some(scope) = scope {
            bullets = conversions::filter_bullets_by_scope(bullets, scope)?;
        }
        export_bullets(py, &bullets, format)
    }

    /// Import memories from a serialized string.
    ///
    /// Args:
    ///     data: The serialized payload.
    ///     format: "json" or "jsonl" ("markdown" import is not supported).
    ///
    /// Returns:
    ///     A dict {imported, skipped, merged}.
    #[pyo3(signature = (data, format="json"))]
    fn import_data<'py>(
        &self,
        py: Python<'py>,
        data: &str,
        format: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let import_format = parse_import_format(format)?;
        // JSON import is envelope-aware: unwrap the export() envelope's
        // `memories` array into the bare array core's importer expects. JSONL
        // is line-oriented and passes through untouched.
        let payload = match import_format {
            ImportFormat::Json => normalize_json_import_payload(data)?,
            ImportFormat::Jsonl => data.to_string(),
        };
        let (bullets, result) =
            import_from_reader(Cursor::new(payload), import_format, &ImportOptions::default())
                .map_err(|e| PyRuntimeError::new_err(format!("import_data failed: {e}")))?;
        // No bulk-insert of full BulletMetadata exists in the core public API;
        // persist each imported bullet's content through the standard add path.
        for bullet in &bullets {
            self.inner
                .add(&bullet.content, None, None, None, Some(bullet.metadata.clone()), false)
                .map_err(|e| PyRuntimeError::new_err(format!("import_data persist failed: {e}")))?;
        }
        conversions::import_result_to_pydict(py, &result)
    }

    /// Run a decay sweep, recomputing weights and (optionally) archiving
    /// bullets that fall below the archive threshold.
    ///
    /// Args:
    ///     user_id / agent_id: Optional scoping identifiers.
    ///     archive: When True, archived bullets are deleted from the store.
    ///
    /// Returns:
    ///     A dict {updated, archived, permanent, unchanged, errors}.
    #[pyo3(signature = (user_id=None, agent_id=None, archive=true))]
    fn run_decay_sweep<'py>(
        &self,
        py: Python<'py>,
        user_id: Option<&str>,
        agent_id: Option<&str>,
        archive: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let bullets = self
            .inner
            .get_all(user_id, agent_id, None, None)
            .map_err(|e| PyRuntimeError::new_err(format!("run_decay_sweep failed: {e}")))?;
        let engine = DecayEngine::new(conversions::core_decay_to_ace(
            &self.inner.config().ace.decay,
        ));
        let result = engine
            .sweep(&bullets)
            .map_err(|e| PyRuntimeError::new_err(format!("decay sweep failed: {e}")))?;
        if archive {
            for archived in &result.archived {
                self.inner.delete(&archived.id.to_string()).map_err(|e| {
                    PyRuntimeError::new_err(format!("archive delete failed: {e}"))
                })?;
            }
        }
        conversions::decay_sweep_to_pydict(py, &result)
    }

    // -----------------------------------------------------------------------
    // Deep-ACE commands (mirror the memorus-r CLI; reuse ace/core orchestration)
    // -----------------------------------------------------------------------

    /// Refresh `verified_status` across the store (mirrors the CLI `verify`).
    ///
    /// Loads every bullet, optionally rehydrates anchors on anchor-less bullets,
    /// runs the [`FileSystemVerifier`] over the (filtered) set, and returns a
    /// summary dict: counts by status, total anchors added, elapsed_ms, a
    /// `per_bullet` list, and a `persisted` flag.
    ///
    /// NOTE: the synchronous core `Memory` does not expose
    /// `apply_verification_patch` (only the async engine does), so this method
    /// computes and returns outcomes but cannot write them back: `persisted` is
    /// always `false` with a `persist_note`. Use `AsyncMemory.verify(...)` for
    /// durable write-back. `dry_run` is accepted for API parity and forces the
    /// same read-only behavior.
    // Arg count mirrors the CLI verify flags surface.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (rehydrate_anchors=false, stale_only=false, scope=None, dry_run=false, user_id=None))]
    fn verify<'py>(
        &self,
        py: Python<'py>,
        rehydrate_anchors: bool,
        stale_only: bool,
        scope: Option<&str>,
        dry_run: bool,
        user_id: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let started = Instant::now();
        let cfg = self.inner.config().clone();
        let verifier = FileSystemVerifier::new(cfg.ace.verification.clone());
        let project_root = verifier
            .resolve_project_root()
            .unwrap_or_else(|_| std::env::current_dir().unwrap_or_default());

        let bullets = self
            .inner
            .get_all(user_id, None, None, None)
            .map_err(|e| PyRuntimeError::new_err(format!("verify get_all failed: {e}")))?;

        let prep =
            prepare_verify_bullets(bullets, rehydrate_anchors, stale_only, scope, &project_root);

        // Select the stale-only subset to verify, keeping ids + anchor counts.
        let (to_verify, verified_ids, verified_added) = mask_verify_subset(&prep);

        // FileSystemVerifier::verify_many is async (pure FS I/O); drive it on a
        // short-lived runtime since the sync core Memory's runtime is private.
        let rt = team_search_runtime()?;
        let outcomes = rt
            .block_on(verifier.verify_many(&to_verify))
            .map_err(|e| PyRuntimeError::new_err(format!("verify_many failed: {e}")))?;

        let paired = pair_verify_outcomes(&verified_ids, &verified_added, &outcomes);
        let anchors_total = prep.anchors_total;
        let elapsed_ms = started.elapsed().as_millis() as u64;
        let note = if dry_run {
            "dry_run requested; no write-back attempted"
        } else {
            "synchronous Memory cannot persist verification outcomes; use AsyncMemory.verify for write-back"
        };
        conversions::verify_summary_to_pydict(
            py,
            &paired,
            anchors_total,
            elapsed_ms,
            false,
            Some(note),
        )
    }

    /// Inbox status counts (mirrors the CLI `inbox status`). Offline; file-read.
    #[pyo3(signature = ())]
    fn inbox_status<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (inbox, path) = open_inbox(self.inner.config())?;
        let counts = inbox
            .counts()
            .map_err(|e| PyRuntimeError::new_err(format!("inbox counts failed: {e}")))?;
        conversions::inbox_counts_to_pydict(py, &path, &counts)
    }

    /// Inbox flush (mirrors the CLI `inbox flush`).
    ///
    /// Performs the offline-safe recovery step (resets crashed `in_progress`
    /// entries back to `pending`). The real BatchAnalyzer distillation requires
    /// an LLM + storage emit callback wired by the daemon; this method does NOT
    /// fake that pass — it returns `distilled: false` with a clear `message`.
    #[pyo3(signature = ())]
    fn inbox_flush<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (inbox, path) = open_inbox(self.inner.config())?;
        let recovered = inbox
            .recover_crashed()
            .map_err(|e| PyRuntimeError::new_err(format!("inbox recover failed: {e}")))?;
        inbox_flush_to_pydict(py, &path, recovered)
    }

    /// List persisted TopicPages (mirrors the CLI `topics list`). Offline read.
    #[pyo3(signature = ())]
    fn topics_list(&self, py: Python<'_>) -> PyResult<PyObject> {
        let (store, _cfg) = open_topic_store(self.inner.config())?;
        let pages = store
            .list_all()
            .map_err(|e| PyRuntimeError::new_err(format!("topics list failed: {e}")))?;
        Ok(conversions::topic_pages_to_pylist(py, &pages)?
            .into_any()
            .unbind())
    }

    /// Show one TopicPage's rendered markdown + metadata (CLI `topics show`).
    ///
    /// Returns `{slug, markdown, ...page fields}`. Errors if the slug is unknown.
    fn topics_show<'py>(&self, py: Python<'py>, slug: &str) -> PyResult<Bound<'py, PyDict>> {
        let (store, _cfg) = open_topic_store(self.inner.config())?;
        let page = store
            .get_by_slug(slug)
            .map_err(|e| PyRuntimeError::new_err(format!("topics show query failed: {e}")))?
            .ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(format!("No topic page for slug '{slug}'"))
            })?;
        let md_path = store.md_path(&page.slug);
        let markdown = if md_path.exists() {
            std::fs::read_to_string(&md_path)
                .map_err(|e| PyRuntimeError::new_err(format!("read MD failed: {e}")))?
        } else {
            render_markdown(&page, &std::collections::HashMap::new(), &[])
        };
        let dict = conversions::topic_page_to_pydict(py, &page)?;
        dict.set_item("markdown", markdown)?;
        Ok(dict)
    }

    /// Regenerate TopicPages (mirrors the CLI `topics regen`).
    ///
    /// The CLI/binding path runs against an empty bullet list because no LLM
    /// summarizer is wired here; with `FallbackSummarizer` (deterministic) the
    /// engine returns immediately on empty input. A real regen needs the daemon's
    /// `LlmSummarizer` + live corpus. This method runs the offline engine pass
    /// and returns its report with `llm_regen: false`.
    #[pyo3(signature = (force=false))]
    fn topics_regen<'py>(&self, py: Python<'py>, force: bool) -> PyResult<Bound<'py, PyDict>> {
        let (store, mut cfg) = open_topic_store(self.inner.config())?;
        if force {
            cfg.enabled = true;
        }
        let report = run_topic_regen(&store, &cfg, force)?;
        let dict = conversions::topic_run_report_to_pydict(py, &report)?;
        dict.set_item("llm_regen", false)?;
        Ok(dict)
    }

    /// Show the effective / project / global purpose (CLI `purpose show`).
    ///
    /// Returns a dict for a non-empty purpose, or `None` when no purpose is
    /// defined for the requested scope.
    #[pyo3(signature = (scope="effective"))]
    fn purpose_show(&self, py: Python<'_>, scope: &str) -> PyResult<PyObject> {
        let purpose = load_purpose_for_scope(scope)?;
        match purpose {
            Some(p) => Ok(conversions::purpose_to_pydict(py, &p)?.into_any().unbind()),
            None => Ok(py.None()),
        }
    }

    /// Write a template `.ace/purpose.md` (mirrors the CLI `purpose init`).
    ///
    /// Returns `{path, scope, written}`. Errors if the file exists and `force`
    /// is false.
    #[pyo3(signature = (scope, force=false, name=None))]
    fn purpose_init<'py>(
        &self,
        py: Python<'py>,
        scope: &str,
        force: bool,
        name: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        purpose_init_impl(py, scope, force, name)
    }

    /// Preview how the effective purpose scores a bullet (CLI `purpose check`).
    ///
    /// `content` defaults to empty when omitted; `base_score` defaults to 50.0.
    #[pyo3(signature = (bullet_id, content="", base_score=50.0))]
    fn purpose_check<'py>(
        &self,
        py: Python<'py>,
        bullet_id: &str,
        content: &str,
        base_score: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        purpose_check_impl(py, bullet_id, content, base_score)
    }

    /// List the consolidate review queue (mirrors the CLI `review list`).
    ///
    /// Reads `.ace/review_queue.jsonl` and returns each row as a dict. Missing
    /// file yields an empty list; malformed lines are skipped.
    #[pyo3(signature = ())]
    fn review_list(&self, py: Python<'_>) -> PyResult<PyObject> {
        let rows = read_review_queue(self.inner.config())?;
        review_rows_to_pylist(py, &rows)
    }

    /// Run a consolidation pass (mirrors the CLI `consolidate --now`).
    ///
    /// Runs the pure, offline curator scan (Jaccard/cosine dedup + conflict
    /// triage) over the loaded corpus and returns its counts. Durable
    /// application (supersede / soft-delete / review-queue) requires a
    /// `MemoryAdapter`-backed store wired by the daemon; this method does NOT
    /// mutate the store and reports `executed: false` with a `message`.
    #[pyo3(signature = (max_per_pass=5000, user_id=None))]
    fn consolidate_run<'py>(
        &self,
        py: Python<'py>,
        max_per_pass: usize,
        user_id: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let bullets = self
            .inner
            .get_all(user_id, None, None, None)
            .map_err(|e| PyRuntimeError::new_err(format!("consolidate_run get_all failed: {e}")))?;
        // Construct the curator from the loaded config so the configured
        // `[ace.curator]` dedup/conflict thresholds reach the consolidation
        // scan (bridged via memorus_ace::config_bridge), instead of always
        // using the ace default.
        let curator = Curator::new((&self.inner.config().ace.curator).into());
        let result = curator.consolidate_corpus(&bullets, max_per_pass);
        let dict = consolidate_result_to_pydict(py, &result)?;
        dict.set_item("executed", false)?;
        dict.set_item(
            "message",
            "consolidate scan only; durable apply requires the daemon's storage adapter",
        )?;
        Ok(dict)
    }
}

// ---------------------------------------------------------------------------
// Shared helpers (used by both the sync and async wrappers)
// ---------------------------------------------------------------------------

/// Build the default trust-layer verifier from config (STORY-R102/R103).
///
/// When `config.ace.verification.enabled` is `true` we wire the production
/// [`FileSystemVerifier`] so `search()` surfaces `verified_status` /
/// `trust_score` (and the active policy's `dropped_stale_count`). When the
/// master switch is `false` we return `None`, keeping the search path
/// byte-identical to the pre-R102 / verifier-off flow.
///
/// The verifier shares the same `VerificationConfig` the engine uses to gate /
/// score, so TTL, project_root, and per-status trust multipliers stay
/// consistent end-to-end.
pub(crate) fn build_default_verifier(
    config: &MemorusConfig,
) -> Option<std::sync::Arc<dyn memorus_core::traits::verifier::Verifier>> {
    if !config.ace.verification.enabled {
        return None;
    }
    Some(std::sync::Arc::new(FileSystemVerifier::new(
        config.ace.verification.clone(),
    )))
}

/// Build and attach the ACE ingest + search pipelines onto a sync [`RustMemory`]
/// when `config.ace.enabled`; attach nothing otherwise.
///
/// `AceIngestPipeline::try_from_config(.., None)` builds a no-LLM reflector
/// (rules / degraded-hybrid mode); `AceSearchPipeline::from_config` carries the
/// configured token budget + recall-boost gate. Both slots default to `None` so
/// the ace-disabled path is byte-identical to the pre-pipeline behavior. An
/// invalid `privacy.redaction_patterns` regex returns `PyValueError` (no panic).
pub(crate) fn attach_ace_pipelines(
    inner: &mut RustMemory,
    config: &MemorusConfig,
) -> PyResult<()> {
    if !config.ace.enabled {
        return Ok(());
    }
    // Fail-closed: an invalid `privacy.redaction_patterns` regex surfaces as a
    // clean `PyValueError` at the binding boundary instead of panicking. A
    // broken user pattern must never silently disable PII redaction nor crash
    // the interpreter.
    let ingest: Arc<dyn IngestPipeline> = Arc::new(
        AceIngestPipeline::try_from_config(config, None)
            .map_err(|e| PyValueError::new_err(format!("invalid ACE config: {e}")))?,
    );
    let search: Arc<dyn SearchPipeline> = Arc::new(AceSearchPipeline::from_config(config));
    inner.attach_pipelines(Some(ingest), Some(search));
    Ok(())
}

/// Async sibling of [`attach_ace_pipelines`]: wire the same ACE ingest + search
/// pipelines onto a [`memorus_core::memory::AsyncMemory`] when `ace.enabled`.
///
/// Both engine types expose an identical `attach_pipelines` surface; this keeps
/// the async binding's add/search behavior parity-equal to the sync `Memory`
/// (sanitize/distill/curate on add; hybrid-rank/reinforce on search). When ACE
/// is disabled, nothing is attached and the direct path stays byte-identical.
pub(crate) fn attach_ace_pipelines_async(
    inner: &mut memorus_core::memory::AsyncMemory,
    config: &MemorusConfig,
) -> PyResult<()> {
    if !config.ace.enabled {
        return Ok(());
    }
    // Fail-closed on invalid user config (see `attach_ace_pipelines`).
    let ingest: Arc<dyn IngestPipeline> = Arc::new(
        AceIngestPipeline::try_from_config(config, None)
            .map_err(|e| PyValueError::new_err(format!("invalid ACE config: {e}")))?,
    );
    let search: Arc<dyn SearchPipeline> = Arc::new(AceSearchPipeline::from_config(config));
    inner.attach_pipelines(Some(ingest), Some(search));
    Ok(())
}

/// Whether the requested scope selects a team pool (`"team:NAME"`).
///
/// Only the `team:` prefix routes through the shadow-merge read-path; `global`
/// and `project:NAME` keep the local filter behavior unchanged.
pub(crate) fn is_team_scope(scope: Option<&str>) -> bool {
    scope.is_some_and(|s| s.starts_with("team:"))
}

/// Build a short-lived single-threaded tokio runtime for the sync wrapper's
/// team `search_all` fan-out.
///
/// The core sync `Memory` owns a private runtime we cannot borrow, and the
/// team fan-out is a bounded (50 ms/backend) parallel read, so a fresh
/// current-thread runtime per team-scoped search is cheap and keeps the sync
/// surface free of a stored runtime. The async wrapper reuses its own runtime
/// instead of this helper.
pub(crate) fn team_search_runtime() -> PyResult<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| PyRuntimeError::new_err(format!("team runtime init failed: {e}")))
}

/// AND a scope filter (when present) into an optional existing filter.
pub(crate) fn apply_scope_filter(
    filter: Option<memorus_core::filter::FilterExpression>,
    scope: Option<&str>,
) -> PyResult<Option<memorus_core::filter::FilterExpression>> {
    let Some(scope) = scope else {
        return Ok(filter);
    };
    let scope_filter = conversions::scope_to_filter(scope)?;
    Ok(Some(match filter {
        Some(existing) => {
            memorus_core::filter::FilterExpression::And(vec![existing, scope_filter])
        }
        None => scope_filter,
    }))
}

/// Run the O(n^2) pairwise conflict scan over a loaded corpus.
///
/// Uses placeholder similarity 0.5, matching the CLI `conflicts` command —
/// real similarity ranking lives in the consolidate pipeline.
pub(crate) fn collect_pairwise_conflicts(
    bullets: &[memorus_core::models::BulletMetadata],
) -> Vec<memorus_ace::curator::conflict::ConflictInfo> {
    let mut conflicts = Vec::new();
    for i in 0..bullets.len() {
        for j in (i + 1)..bullets.len() {
            conflicts.extend(detect_bullet_conflicts(&bullets[i], &bullets[j], 0.5));
        }
    }
    conflicts
}

/// Build the `consolidate_scan()` result dict from a [`ConsolidateResult`].
pub(crate) fn consolidate_result_to_pydict<'py>(
    py: Python<'py>,
    result: &memorus_ace::curator::ConsolidateResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("merge_groups", result.merge_groups.len())?;
    dict.set_item("redundant", result.redundant_ids.len())?;
    dict.set_item("conflicts", conversions::conflicts_to_pylist(py, &result.conflicts)?)?;
    dict.set_item("pairs_compared", result.pairs_compared)?;
    Ok(dict)
}

/// Parse a Python export-format string into the core [`ExportFormat`].
pub(crate) fn parse_export_format(format: &str) -> PyResult<ExportFormat> {
    match format.to_ascii_lowercase().as_str() {
        "json" => Ok(ExportFormat::Json),
        "jsonl" => Ok(ExportFormat::Jsonl),
        "markdown" | "md" => Ok(ExportFormat::Markdown),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Unknown export format: '{other}'. Expected 'json', 'jsonl', or 'markdown'"
        ))),
    }
}

/// Normalize a JSON import payload so the binding can round-trip its own
/// `export(format="json")` output.
///
/// `export(json)` returns the Python-contract envelope
/// `{version, exported_at, total, memories: [...]}`, but core's JSON importer
/// expects a bare array of records. This helper unwraps the envelope: when the
/// payload parses as a JSON object containing a `memories` array, it re-emits
/// just that array. Core-native input (already a bare array) is passed through
/// untouched. Any other shape is left unchanged so the importer surfaces a real
/// parse error rather than this helper masking it.
///
/// The envelope's `memories` dicts (from `conversions::bullet_to_pydict`) carry
/// every `JsonlRecord` field (`id`, `content`, `hash`, `section`, `tags`,
/// `created_at`, `metadata`) plus extra keys; `JsonlRecord` does not deny
/// unknown fields, so the extracted array deserializes cleanly.
pub(crate) fn normalize_json_import_payload(data: &str) -> PyResult<String> {
    let value: serde_json::Value = match serde_json::from_str(data) {
        Ok(v) => v,
        // Not parseable as a single JSON value: hand the original string to the
        // importer so its own error path reports the failure.
        Err(_) => return Ok(data.to_string()),
    };

    if let serde_json::Value::Object(map) = &value {
        if let Some(memories @ serde_json::Value::Array(_)) = map.get("memories") {
            return serde_json::to_string(memories).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "failed to re-serialize envelope 'memories' array: {e}"
                ))
            });
        }
    }

    // Bare array (core-native) or any other shape: pass through unchanged.
    Ok(data.to_string())
}

/// Parse a Python import-format string into the core [`ImportFormat`].
pub(crate) fn parse_import_format(format: &str) -> PyResult<ImportFormat> {
    match format.to_ascii_lowercase().as_str() {
        "json" => Ok(ImportFormat::Json),
        "jsonl" => Ok(ImportFormat::Jsonl),
        "markdown" | "md" => Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "Markdown import is not supported (memorus_core::import_export has no Markdown reader)",
        )),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Unknown import format: '{other}'. Expected 'json' or 'jsonl'"
        ))),
    }
}

/// Export a bullet slice to a Python object: a dict envelope for JSON, a string
/// for Markdown/JSONL.
pub(crate) fn export_bullets(
    py: Python<'_>,
    bullets: &[memorus_core::models::BulletMetadata],
    format: &str,
) -> PyResult<PyObject> {
    let export_format = parse_export_format(format)?;
    if export_format == ExportFormat::Json {
        // The JSON path returns the structured {version, exported_at, total,
        // memories} envelope rather than a raw string.
        return Ok(conversions::export_json_to_pydict(py, bullets)?
            .into_any()
            .unbind());
    }
    let mut buf: Vec<u8> = Vec::new();
    export_to_writer(bullets, export_format, &mut buf, &ExportFilter::default())
        .map_err(|e| PyRuntimeError::new_err(format!("export failed: {e}")))?;
    let text = String::from_utf8(buf)
        .map_err(|e| PyRuntimeError::new_err(format!("export produced invalid UTF-8: {e}")))?;
    Ok(text.into_pyobject(py)?.into_any().unbind())
}

// ---------------------------------------------------------------------------
// Deep-ACE command helpers (shared by sync Memory + async AsyncMemory)
// ---------------------------------------------------------------------------

/// Outcome of the verify preparation phase: the scope-filtered corpus (with
/// anchors rehydrated in place), a parallel per-bullet anchors-added count, the
/// total anchors added, and a `verify_mask` selecting which bullets the
/// stale-only filter keeps for verification.
pub(crate) struct VerifyPrep {
    /// Scope-filtered bullets, with rehydrated anchors applied in place.
    pub bullets: Vec<BulletMetadata>,
    /// `1` for each bullet that gained anchors this run, else `0` (parallel to
    /// `bullets`). Matches the CLI's "anchors_added counts bullets" semantics.
    pub anchors_added: Vec<usize>,
    /// Total bullets rehydrated.
    pub anchors_total: u64,
    /// Per-bullet flag: `true` when this bullet should be verified under the
    /// active `stale_only` filter (always `true` when `stale_only` is off).
    pub verify_mask: Vec<bool>,
}

/// Apply the scope filter and (optionally) rehydrate anchors over a loaded
/// corpus, returning a [`VerifyPrep`].
///
/// The scope filter matches the CLI: a case-insensitive substring match against
/// the debug form of `bullet.scope`. Anchor rehydration only touches bullets
/// whose `anchors` list is empty and mutates the in-memory copy so the verifier
/// (and the caller's write-back) sees the freshly extracted anchors. The
/// stale-only filter is surfaced as `verify_mask` rather than physically
/// dropping bullets, so the caller can still write rehydrated anchors back for
/// every scope-filtered bullet (matching the CLI's two-phase ordering).
pub(crate) fn prepare_verify_bullets(
    bullets: Vec<BulletMetadata>,
    rehydrate_anchors: bool,
    stale_only: bool,
    scope: Option<&str>,
    project_root: &std::path::Path,
) -> VerifyPrep {
    let mut filtered: Vec<BulletMetadata> = bullets
        .into_iter()
        .filter(|b| match scope {
            Some(s) => format!("{:?}", b.scope)
                .to_ascii_lowercase()
                .contains(&s.to_ascii_lowercase()),
            None => true,
        })
        .collect();

    let mut anchors_total: u64 = 0;
    let mut anchors_added: Vec<usize> = Vec::with_capacity(filtered.len());
    let now = Utc::now();
    for bullet in filtered.iter_mut() {
        let mut added = 0usize;
        if rehydrate_anchors && bullet.anchors.is_empty() {
            let new_anchors = extract_anchors(&bullet.content, project_root, now);
            if !new_anchors.is_empty() {
                added = 1; // count of bullets rehydrated, matching the CLI counter
                anchors_total += 1;
                bullet.anchors = new_anchors;
            }
        }
        anchors_added.push(added);
    }

    let verify_mask: Vec<bool> = filtered
        .iter()
        .map(|b| {
            !stale_only || matches!(b.verified_status, None | Some(VerifiedStatus::Stale))
        })
        .collect();

    VerifyPrep {
        bullets: filtered,
        anchors_added,
        anchors_total,
        verify_mask,
    }
}

/// Pair each verified bullet's id with its outcome and per-bullet anchors-added
/// count, for the summary dict. `outcomes` is parallel to the masked-in subset
/// of `prep.bullets` (the slice actually handed to `verify_many`).
pub(crate) fn pair_verify_outcomes(
    verified_ids: &[String],
    verified_added: &[usize],
    outcomes: &[VerificationOutcome],
) -> Vec<(String, VerificationOutcome, usize)> {
    verified_ids
        .iter()
        .zip(outcomes.iter())
        .enumerate()
        .map(|(i, (id, o))| (id.clone(), o.clone(), verified_added.get(i).copied().unwrap_or(0)))
        .collect()
}

/// Select the `verify_mask`-included subset of a [`VerifyPrep`]: the bullets to
/// hand to `verify_many`, plus parallel id and anchors-added vectors used to
/// build the summary's `per_bullet` list.
pub(crate) fn mask_verify_subset(
    prep: &VerifyPrep,
) -> (Vec<BulletMetadata>, Vec<String>, Vec<usize>) {
    let mut to_verify = Vec::new();
    let mut ids = Vec::new();
    let mut added = Vec::new();
    for (i, bullet) in prep.bullets.iter().enumerate() {
        if prep.verify_mask.get(i).copied().unwrap_or(true) {
            to_verify.push(bullet.clone());
            ids.push(bullet.id.to_string());
            added.push(prep.anchors_added.get(i).copied().unwrap_or(0));
        }
    }
    (to_verify, ids, added)
}

/// Build the neutral (anchor-only) verification outcome used when writing
/// rehydrated anchors back without changing a bullet's status. Mirrors the CLI.
pub(crate) fn neutral_anchor_outcome() -> VerificationOutcome {
    VerificationOutcome {
        verified_status: VerifiedStatus::NotApplicable,
        trust_score: None,
        verified_at: Utc::now(),
    }
}

/// Open the inbox at the config-derived path (creating the file/dirs if absent).
/// Returns the [`Inbox`] plus its resolved path string for the report dict.
pub(crate) fn open_inbox(cfg: &MemorusConfig) -> PyResult<(Inbox, String)> {
    let path = cfg.ace.reflector.batch.inbox_path.clone();
    let retention = cfg.ace.reflector.batch.consumed_retention_seconds;
    let inbox = Inbox::new(path.clone(), retention)
        .map_err(|e| PyRuntimeError::new_err(format!("open inbox failed: {e}")))?;
    Ok((inbox, path))
}

/// Build the `inbox_flush()` result dict. `distilled` is always `false` because
/// the LLM-backed BatchAnalyzer pass is not run from the binding (no LLM/emit
/// callback wired) — only the offline crash-recovery step ran.
pub(crate) fn inbox_flush_to_pydict<'py>(
    py: Python<'py>,
    path: &str,
    recovered: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("path", path)?;
    dict.set_item("recovered_in_progress", recovered)?;
    dict.set_item("distilled", false)?;
    dict.set_item(
        "message",
        "Recovered crashed entries only. Full distillation needs an LLM + storage \
         emit callback (run the daemon's BatchAnalyzer pass).",
    )?;
    Ok(dict)
}

/// Open the SQLite TopicStore at the config-derived paths plus its config.
pub(crate) fn open_topic_store(
    cfg: &MemorusConfig,
) -> PyResult<(SqliteTopicStore, memorus_core::config::TopicsConfig)> {
    let topics = cfg.ace.topics.clone();
    let store = SqliteTopicStore::new(&topics.sqlite_path, &topics.pages_dir)
        .map_err(|e| PyRuntimeError::new_err(format!("open topic store failed: {e}")))?;
    Ok((store, topics))
}

/// Run the offline (FallbackSummarizer, empty-corpus) TopicEngine pass and
/// return its report. Mirrors the CLI `topics regen` wiring.
pub(crate) fn run_topic_regen(
    store: &SqliteTopicStore,
    cfg: &memorus_core::config::TopicsConfig,
    force: bool,
) -> PyResult<memorus_ace::topic::engine::TopicRunReport> {
    let clusterer = TopicClusterer::<NoEdges>::embedding_only(
        cfg.min_cluster_size,
        cfg.similarity_edge_threshold,
    );
    let engine = TopicEngine::new(cfg.clone(), clusterer, FallbackSummarizer, store);
    engine
        .run(&[], force)
        .map_err(|e| PyRuntimeError::new_err(format!("topic regen failed: {e}")))
}

/// Load a purpose for a Python scope string ("effective" | "project" | "global").
/// Returns `None` for an empty/undefined purpose.
pub(crate) fn load_purpose_for_scope(scope: &str) -> PyResult<Option<memorus_core::purpose::PoolPurpose>> {
    let (project_path, global_path) = resolve_purpose_paths(None, None);
    let purpose = match scope.to_ascii_lowercase().as_str() {
        "project" => load_purpose_file(&project_path),
        "global" => load_purpose_file(&global_path),
        "effective" => {
            let p = load_pool_purpose(None, None);
            if p.is_empty() {
                None
            } else {
                Some(p)
            }
        }
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown purpose scope: '{other}'. Expected 'effective', 'project', or 'global'"
            )))
        }
    };
    Ok(purpose)
}

/// Implement `purpose_init` (shared). Writes a template to the resolved path.
pub(crate) fn purpose_init_impl<'py>(
    py: Python<'py>,
    scope: &str,
    force: bool,
    name: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let (project_path, global_path) = resolve_purpose_paths(None, None);
    let lower = scope.to_ascii_lowercase();
    let target: PathBuf = match lower.as_str() {
        "project" | "effective" => project_path,
        "global" => global_path,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown purpose scope: '{other}'. Expected 'project', 'global', or 'effective'"
            )))
        }
    };
    if target.exists() && !force {
        return Err(pyo3::exceptions::PyFileExistsError::new_err(format!(
            "{} already exists. Pass force=True to overwrite.",
            target.display()
        )));
    }
    let scope_name = match name {
        Some(n) => n.to_string(),
        None => match lower.as_str() {
            "global" => "global".to_string(),
            _ => "project".to_string(),
        },
    };
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| PyRuntimeError::new_err(format!("create purpose dir failed: {e}")))?;
    }
    std::fs::write(&target, purpose_template(&scope_name))
        .map_err(|e| PyRuntimeError::new_err(format!("write purpose failed: {e}")))?;

    let dict = PyDict::new(py);
    dict.set_item("path", target.display().to_string())?;
    dict.set_item("scope", scope_name)?;
    dict.set_item("written", true)?;
    Ok(dict)
}

/// Implement `purpose_check` (shared). Pure token matching, no LLM.
pub(crate) fn purpose_check_impl<'py>(
    py: Python<'py>,
    bullet_id: &str,
    content: &str,
    base_score: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let purpose = load_pool_purpose(None, None);
    let adjusted = apply_purpose(base_score, content, Some(&purpose));
    let content_tokens = tokenize(content);
    let keyword_hits: Vec<String> = purpose
        .keywords
        .iter()
        .filter(|kw| tokens_contain(std::slice::from_ref(*kw), &content_tokens))
        .cloned()
        .collect();
    let exclusion_hits: Vec<String> = purpose
        .excluded_topics
        .iter()
        .filter(|ex| tokens_contain(std::slice::from_ref(*ex), &content_tokens))
        .cloned()
        .collect();
    conversions::purpose_check_to_pydict(
        py,
        bullet_id,
        base_score,
        adjusted,
        &keyword_hits,
        &exclusion_hits,
        purpose.is_empty(),
    )
}

/// Read + parse the consolidate review queue JSONL, returning raw row values.
/// Missing file -> empty vec; malformed lines are skipped (mirrors the CLI).
pub(crate) fn read_review_queue(cfg: &MemorusConfig) -> PyResult<Vec<serde_json::Value>> {
    let queue_path = PathBuf::from(cfg.ace.consolidate.review_queue_path.clone());
    if !queue_path.exists() {
        return Ok(Vec::new());
    }
    let content = std::fs::read_to_string(&queue_path)
        .map_err(|e| PyRuntimeError::new_err(format!("read review queue failed: {e}")))?;
    let mut rows = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
            rows.push(v);
        }
    }
    Ok(rows)
}

/// Convert review-queue rows to a Python list of dicts/values.
pub(crate) fn review_rows_to_pylist(
    py: Python<'_>,
    rows: &[serde_json::Value],
) -> PyResult<PyObject> {
    let items: Vec<PyObject> = rows
        .iter()
        .map(|v| conversions::json_value_to_py(py, v))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(pyo3::types::PyList::new(py, items)?.into_any().unbind())
}

// Compile-time witness that Anchor stays referenced from this module (the
// async wrapper passes `Some(&[Anchor])` to apply_verification_patch).
const _: fn() = || {
    let _: Anchor;
};

// ---------------------------------------------------------------------------
// Binding-level regression tests (P0-1 scope dual-track + flat-config accept)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::prepare_freethreaded_python;
    use pyo3::types::{PyList, PyString};

    /// Build a config dict that disables ACE so add() takes the direct path
    /// (which stamps the typed `bullet.scope` from the request — the P0-1
    /// write half) and search() uses the plain path with the union scope
    /// filter. This isolates the scope dual-track binding fix from reflector
    /// non-determinism.
    fn ace_disabled_config(py: Python<'_>) -> Bound<'_, PyDict> {
        let cfg = PyDict::new(py);
        cfg.set_item("ace_enabled", false).unwrap();
        cfg
    }

    fn search_ids(py: Python<'_>, results: &PyObject) -> Vec<String> {
        let list = results.bind(py).downcast::<PyList>().unwrap();
        let mut ids = Vec::new();
        for item in list.iter() {
            let dict = item.downcast::<PyDict>().unwrap();
            let memory: String = dict
                .get_item("memory")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            ids.push(memory);
        }
        ids
    }

    /// P0-1 regression: a project-scoped add via the binding is retrievable via
    /// a project-scoped search, AND a global bullet is also returned (union),
    /// while a different project's bullet is excluded.
    #[test]
    fn test_binding_project_scope_add_search_union() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            let mem = Memory::new(Some(ace_disabled_config(py).as_any())).unwrap();

            // Three adds: project:demo, global, project:other.
            mem.add(py, "demo project knowledge", None, None, None, None, false, Some("project:demo"))
                .unwrap();
            mem.add(py, "global knowledge", None, None, None, None, false, Some("global"))
                .unwrap();
            mem.add(py, "other project knowledge", None, None, None, None, false, Some("project:other"))
                .unwrap();

            // Search project:demo with a high top_k so threshold/ranking never
            // hides a scope-matching row; assert by scope membership, not order.
            let search_cfg = PyDict::new(py);
            search_cfg.set_item("top_k", 50).unwrap();

            let results = mem
                .search(py, "knowledge", Some(&search_cfg), None, Some("project:demo"))
                .unwrap();
            let memories = search_ids(py, &results);

            assert!(
                memories.iter().any(|m| m == "demo project knowledge"),
                "project:demo bullet must be returned (was: {memories:?})"
            );
            assert!(
                memories.iter().any(|m| m == "global knowledge"),
                "global bullet must be unioned in (was: {memories:?})"
            );
            assert!(
                !memories.iter().any(|m| m == "other project knowledge"),
                "project:other bullet must be excluded (was: {memories:?})"
            );
        });
    }

    /// The default scope (`global`) search must NOT see a project-scoped bullet,
    /// confirming the typed scope field is what gates retrieval.
    #[test]
    fn test_binding_global_scope_excludes_project() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            let mem = Memory::new(Some(ace_disabled_config(py).as_any())).unwrap();
            mem.add(py, "scoped only", None, None, None, None, false, Some("project:demo"))
                .unwrap();
            mem.add(py, "global only", None, None, None, None, false, Some("global"))
                .unwrap();

            let search_cfg = PyDict::new(py);
            search_cfg.set_item("top_k", 50).unwrap();
            let results = mem
                .search(py, "only", Some(&search_cfg), None, Some("global"))
                .unwrap();
            let memories = search_ids(py, &results);

            assert!(memories.iter().any(|m| m == "global only"));
            assert!(
                !memories.iter().any(|m| m == "scoped only"),
                "global search must not surface a project bullet (was: {memories:?})"
            );
        });
    }

    /// Fail-closed: an invalid `privacy.redaction_patterns` regex must surface
    /// as a clean `PyValueError` from the constructor (no panic) when ACE is
    /// enabled, since the ingest pipeline can no longer compile the sanitizer.
    #[test]
    fn test_binding_invalid_redaction_regex_is_clean_error() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            let cfg = PyDict::new(py);
            cfg.set_item("ace_enabled", true).unwrap();
            let privacy = PyDict::new(py);
            let patterns = PyList::new(py, ["(unclosed"]).unwrap();
            privacy.set_item("redaction_patterns", patterns).unwrap();
            cfg.set_item("privacy", privacy).unwrap();

            let result = Memory::new(Some(cfg.as_any()));
            assert!(
                result.is_err(),
                "invalid redaction regex must fail closed, not build a Memory"
            );
            let err = result.err().unwrap();
            assert!(
                err.is_instance_of::<PyValueError>(py),
                "expected PyValueError at the binding boundary, got: {err}"
            );
        });
    }

    /// Python-era flat config dict (`ace_enabled` convenience key) is accepted
    /// by the binding constructor and folded into the canonical nested schema.
    #[test]
    fn test_binding_flat_config_dict_accepted() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            // Enabled flat key -> ace.enabled true in the resolved config.
            let cfg_on = PyDict::new(py);
            cfg_on.set_item("ace_enabled", true).unwrap();
            let mem_on = Memory::new(Some(cfg_on.as_any())).unwrap();
            let json_on = mem_on.config_json().unwrap();
            let parsed_on: serde_json::Value = serde_json::from_str(&json_on).unwrap();
            assert_eq!(parsed_on["ace"]["enabled"], serde_json::Value::Bool(true));

            // Disabled flat key -> ace.enabled false; add still succeeds.
            let mem_off = Memory::new(Some(ace_disabled_config(py).as_any())).unwrap();
            let json_off = mem_off.config_json().unwrap();
            let parsed_off: serde_json::Value = serde_json::from_str(&json_off).unwrap();
            assert_eq!(parsed_off["ace"]["enabled"], serde_json::Value::Bool(false));

            // A string path is also accepted by the same constructor surface;
            // ensure the dict + None branches at least construct cleanly.
            let _ = PyString::new(py, "global"); // touch import to avoid unused warn
            let added = mem_off
                .add(py, "flat config add", None, None, None, None, false, None)
                .unwrap();
            assert!(added.get_item("results").unwrap().is_some());
        });
    }
}
