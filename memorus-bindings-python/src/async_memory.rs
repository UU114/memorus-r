//! AsyncMemory: async Python wrapper bridging tokio futures to Python asyncio.
//!
//! Uses `asyncio.Future` + `call_soon_threadsafe` to bridge tokio tasks
//! to Python's event loop without requiring external pyo3-async crates.

use std::io::Cursor;
use std::sync::Arc;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use tokio::runtime::Runtime;

use memorus_core::config::MemorusConfig;
use memorus_core::import_export::{import_from_reader, ImportFormat, ImportOptions};
use memorus_core::memory::AsyncMemory as RustAsyncMemory;

use memorus_ace::curator::Curator;
use memorus_ace::decay::DecayEngine;

use memorus_providers::verifier::FileSystemVerifier;
use memorus_core::traits::verifier::Verifier;

use crate::conversions;
use crate::memory::{
    apply_scope_filter, collect_pairwise_conflicts, consolidate_result_to_pydict, export_bullets,
    inbox_flush_to_pydict, is_team_scope, load_purpose_for_scope, mask_verify_subset,
    neutral_anchor_outcome, normalize_json_import_payload, open_inbox, open_topic_store,
    pair_verify_outcomes, parse_import_format, prepare_verify_bullets, purpose_check_impl,
    purpose_init_impl, read_review_queue, review_rows_to_pylist, run_topic_regen,
};
use crate::team;

/// Bridge a Send future (driven by a tokio runtime) into a Python-awaitable
/// `asyncio.Future`.
///
/// 1. Obtains the running Python event loop (`asyncio.get_running_loop()`).
/// 2. Creates an `asyncio.Future` on that loop.
/// 3. Spawns the Rust future on the provided tokio `Runtime`.
/// 4. On completion, uses `loop.call_soon_threadsafe(future.set_result, val)`
///    (or `set_exception`) to resolve the Python future from the tokio thread.
fn future_into_py<F>(py: Python<'_>, rt: &Arc<Runtime>, future: F) -> PyResult<PyObject>
where
    F: std::future::Future<Output = PyResult<PyObject>> + Send + 'static,
{
    let asyncio = py.import("asyncio")?;
    let event_loop = asyncio.call_method0("get_running_loop")?;
    let py_future = event_loop.call_method0("create_future")?;

    let future_ref: PyObject = py_future.clone().unbind();
    let loop_ref: PyObject = event_loop.clone().unbind();

    rt.spawn(async move {
        let result = future.await;
        Python::with_gil(|py| {
            let loop_obj = loop_ref.bind(py);
            let future_obj = future_ref.bind(py);
            match result {
                Ok(val) => {
                    let set_result = future_obj.getattr("set_result").unwrap();
                    loop_obj
                        .call_method1("call_soon_threadsafe", (set_result, val))
                        .ok();
                }
                Err(err) => {
                    let set_exc = future_obj.getattr("set_exception").unwrap();
                    let py_err = err.value(py);
                    loop_obj
                        .call_method1("call_soon_threadsafe", (set_exc, py_err))
                        .ok();
                }
            }
        });
    });

    Ok(py_future.unbind())
}

/// Async Python wrapper around the Rust AsyncMemory engine.
///
/// All methods return Python `asyncio.Future` objects that can be awaited.
///
/// Example:
///     import asyncio
///     from memorus_r import AsyncMemory
///
///     async def main():
///         m = AsyncMemory()
///         result = await m.add("some content")
///         results = await m.search("query")
///
///     asyncio.run(main())
#[pyclass]
pub struct AsyncMemory {
    inner: Arc<RustAsyncMemory>,
    rt: Arc<Runtime>,
}

#[pymethods]
impl AsyncMemory {
    /// Create a new AsyncMemory instance.
    ///
    /// Args:
    ///     config: Optional dict of configuration, or a path string to a
    ///             TOML/YAML file. If None, uses default in-memory config.
    ///             Mirrors the sync `Memory` constructor so dict-based tuning
    ///             is honored on the async path too.
    #[new]
    #[pyo3(signature = (config=None))]
    fn new(config: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let config = match config {
            Some(obj) => {
                if let Ok(path) = obj.extract::<String>() {
                    MemorusConfig::from_file(&path).map_err(|e| {
                        PyRuntimeError::new_err(format!("Failed to load config: {e}"))
                    })?
                } else if let Ok(dict) = obj.downcast::<PyDict>() {
                    conversions::pydict_to_config(dict)?
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "config must be a file path string or a dict",
                    ));
                }
            }
            None => MemorusConfig::default(),
        };
        let rt = Runtime::new()
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to create runtime: {e}")))?;
        // STORY-R102/R103 — wire the production FileSystemVerifier when
        // `verification.enabled` so async search() also emits trust fields.
        let verifier = crate::memory::build_default_verifier(&config);
        let mut inner = rt
            .block_on(RustAsyncMemory::new_with_verifier(config.clone(), verifier))
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to create AsyncMemory: {e}")))?;
        // Wire the ACE ingest + search pipelines on the async path too, so add()
        // sanitizes/distills/curates and search() hybrid-ranks/reinforces —
        // matching the sync `Memory`. Without this the async direct path
        // persisted RAW UNSANITIZED content and skipped every ACE engine even
        // though `ace.enabled` defaults to true.
        crate::memory::attach_ace_pipelines_async(&mut inner, &config)?;
        Ok(Self {
            inner: Arc::new(inner),
            rt: Arc::new(rt),
        })
    }

    /// Add content to the memory store (async).
    // Arg count mirrors the Python public API surface; see sync Memory::add.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (content, metadata=None, user_id=None, agent_id=None, run_id=None, infer=false, scope=None))]
    fn add(
        &self,
        py: Python<'_>,
        content: String,
        metadata: Option<&Bound<'_, PyDict>>,
        user_id: Option<String>,
        agent_id: Option<String>,
        run_id: Option<String>,
        infer: bool,
        scope: Option<&str>,
    ) -> PyResult<PyObject> {
        let mut meta = conversions::pydict_to_metadata(metadata)?;
        // Parse the requested scope (default Global) into the typed enum AND
        // keep injecting the legacy `memorus_scope` metadata tag so existing
        // export/status/team read-paths that key off metadata stay correct —
        // mirrors the sync `Memory::add` write-half fix. Without the typed
        // `bullet.scope`, the core scope_union_filter (which matches the typed
        // field only) would route every project bullet through the Global arm,
        // leaking across projects.
        let parsed_scope = match scope {
            Some(scope) => {
                let map = meta.get_or_insert_with(std::collections::HashMap::new);
                conversions::inject_scope_metadata(map, scope)?;
                conversions::parse_scope_string(scope)?
            }
            None => memorus_core::models::Scope::Global,
        };
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let result = inner
                .add_with_options(
                    &content,
                    memorus_core::engine::AddOptions {
                        user_id,
                        agent_id,
                        run_id,
                        metadata: meta,
                        infer,
                        anchors: Vec::new(),
                        scope: parsed_scope,
                    },
                )
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("add failed: {e}")))?;
            Python::with_gil(|py| {
                Ok(conversions::add_result_to_pydict(py, &result)?
                    .into_any()
                    .unbind())
            })
        })
    }

    /// Semantic search across stored memories (async).
    #[pyo3(signature = (query, config=None, rerank=None, scope=None))]
    fn search(
        &self,
        py: Python<'_>,
        query: String,
        config: Option<&Bound<'_, PyDict>>,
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
        // `team:NAME` scope -> read-only shadow merge (local + team pools);
        // see the sync `Memory::search` for the rationale. The async core is
        // awaited inside this wrapper's own runtime (the future already runs on
        // `self.rt`), so no separate runtime is needed here.
        let team_scope = is_team_scope(scope);
        // Parse the requested team scope up-front so the merge can re-apply the
        // (team ∪ global) scope boundary over the local arm. The broad
        // vector-store filter is intentionally NOT applied to the local search
        // (the merge spans both pools); scope filtering happens inside the merge.
        let team_scope_parsed = if team_scope {
            Some(conversions::parse_scope_string(scope.unwrap_or("global"))?)
        } else {
            None
        };
        let filter = if team_scope {
            // No scope filter on the local search: the merge spans both pools.
            filter
        } else {
            apply_scope_filter(filter, scope)?
        };
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let results = inner
                .search(&query, limit, filter, threshold, rerank)
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("search failed: {e}")))?;
            if team_scope {
                let top_k = limit.unwrap_or(results.len().max(1));
                let merged = team::team_shadow_merge_async(
                    &results,
                    &query,
                    top_k,
                    team_pool_path,
                    team_scope_parsed,
                )
                .await?;
                return Python::with_gil(|py| {
                    Ok(team::merged_results_to_pylist(py, &merged)?
                        .into_any()
                        .unbind())
                });
            }
            Python::with_gil(|py| {
                Ok(conversions::search_results_to_pylist(py, &results)?
                    .into_any()
                    .unbind())
            })
        })
    }

    /// Retrieve a single memory by ID (async).
    fn get(&self, py: Python<'_>, id: String) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let result = inner
                .get(&id)
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("get failed: {e}")))?;
            Python::with_gil(|py| {
                Ok(conversions::bullet_to_pydict(py, &result)?
                    .into_any()
                    .unbind())
            })
        })
    }

    /// Retrieve all memories (async).
    #[pyo3(signature = (user_id=None, agent_id=None, run_id=None, limit=None))]
    fn get_all(
        &self,
        py: Python<'_>,
        user_id: Option<String>,
        agent_id: Option<String>,
        run_id: Option<String>,
        limit: Option<usize>,
    ) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let results = inner
                .get_all(user_id.as_deref(), agent_id.as_deref(), run_id.as_deref(), limit)
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("get_all failed: {e}")))?;
            Python::with_gil(|py| {
                Ok(conversions::bullets_to_pylist(py, &results)?
                    .into_any()
                    .unbind())
            })
        })
    }

    /// Update the content of an existing memory (async).
    fn update(&self, py: Python<'_>, id: String, content: String) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            inner
                .update(&id, &content)
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("update failed: {e}")))?;
            Ok(Python::with_gil(|py| py.None()))
        })
    }

    /// Delete a single memory by ID (async).
    fn delete(&self, py: Python<'_>, id: String) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            inner
                .delete(&id)
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("delete failed: {e}")))?;
            Ok(Python::with_gil(|py| py.None()))
        })
    }

    /// Delete all memories in the store (async).
    #[pyo3(signature = (user_id=None, agent_id=None, run_id=None))]
    fn delete_all(
        &self,
        py: Python<'_>,
        user_id: Option<String>,
        agent_id: Option<String>,
        run_id: Option<String>,
    ) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            inner
                .delete_all(user_id.as_deref(), agent_id.as_deref(), run_id.as_deref())
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("delete_all failed: {e}")))?;
            Ok(Python::with_gil(|py| py.None()))
        })
    }

    /// Retrieve the change history for a memory (async).
    fn history(&self, py: Python<'_>, id: String) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let results = inner
                .history(&id)
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("history failed: {e}")))?;
            Python::with_gil(|py| {
                Ok(conversions::history_entries_to_pylist(py, &results)?
                    .into_any()
                    .unbind())
            })
        })
    }

    /// Reset the entire memory store (async).
    #[pyo3(signature = ())]
    fn reset(&self, py: Python<'_>) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            inner
                .reset()
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("reset failed: {e}")))?;
            Ok(Python::with_gil(|py| py.None()))
        })
    }

    // -----------------------------------------------------------------------
    // High-level operations (mirror the sync Memory wrapper)
    // -----------------------------------------------------------------------

    /// Return the engine's resolved configuration as a JSON string.
    ///
    /// Synchronous (reads the in-memory config); mirrors `Memory.config_json`.
    fn config_json(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.config())
            .map_err(|e| PyRuntimeError::new_err(format!("config_json failed: {e}")))
    }

    /// Compute store-wide statistics over the bullet corpus (async).
    #[pyo3(signature = (user_id=None))]
    fn status(&self, py: Python<'_>, user_id: Option<String>) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let bullets = inner
                .get_all(user_id.as_deref(), None, None, None)
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("status failed: {e}")))?;
            let ace_enabled = inner.config().ace.enabled;
            Python::with_gil(|py| {
                Ok(conversions::status_to_pydict(py, &bullets, ace_enabled)?
                    .into_any()
                    .unbind())
            })
        })
    }

    /// Detect pairwise conflicts across the stored corpus (async).
    #[pyo3(signature = (user_id=None))]
    fn detect_conflicts(&self, py: Python<'_>, user_id: Option<String>) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let bullets = inner
                .get_all(user_id.as_deref(), None, None, None)
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("detect_conflicts failed: {e}")))?;
            let conflicts = collect_pairwise_conflicts(&bullets);
            Python::with_gil(|py| {
                Ok(conversions::conflicts_to_pylist(py, &conflicts)?
                    .into_any()
                    .unbind())
            })
        })
    }

    /// Run a corpus-wide consolidation scan (async).
    #[pyo3(signature = (max_per_pass=5000, user_id=None))]
    fn consolidate_scan(
        &self,
        py: Python<'_>,
        max_per_pass: usize,
        user_id: Option<String>,
    ) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let bullets = inner
                .get_all(user_id.as_deref(), None, None, None)
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("consolidate_scan failed: {e}")))?;
            // Build the curator from the loaded config so the configured
            // `[ace.curator]` thresholds reach the scan (bridged via
            // memorus_ace::config_bridge), instead of the ace default.
            let curator = Curator::new((&inner.config().ace.curator).into());
            let result = curator.consolidate_corpus(&bullets, max_per_pass);
            Python::with_gil(|py| {
                Ok(consolidate_result_to_pydict(py, &result)?.into_any().unbind())
            })
        })
    }

    /// Export the corpus in the requested format (async).
    #[pyo3(signature = (format="json", scope=None))]
    fn export(
        &self,
        py: Python<'_>,
        format: &str,
        scope: Option<&str>,
    ) -> PyResult<PyObject> {
        let format = format.to_string();
        let scope = scope.map(str::to_string);
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let mut bullets = inner
                .get_all(None, None, None, None)
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("export failed: {e}")))?;
            if let Some(scope) = scope.as_deref() {
                bullets = conversions::filter_bullets_by_scope(bullets, scope)?;
            }
            Python::with_gil(|py| export_bullets(py, &bullets, &format))
        })
    }

    /// Import memories from a serialized string (async).
    #[pyo3(signature = (data, format="json"))]
    fn import_data(&self, py: Python<'_>, data: String, format: &str) -> PyResult<PyObject> {
        let format = format.to_string();
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let import_format = parse_import_format(&format)?;
            // JSON import is envelope-aware (see sync Memory::import_data):
            // unwrap the export() envelope's `memories` array; JSONL passes
            // through untouched.
            let payload = match import_format {
                ImportFormat::Json => normalize_json_import_payload(&data)?,
                ImportFormat::Jsonl => data,
            };
            let (bullets, result) =
                import_from_reader(Cursor::new(payload), import_format, &ImportOptions::default())
                    .map_err(|e| PyRuntimeError::new_err(format!("import_data failed: {e}")))?;
            // No bulk-insert of full BulletMetadata exists in the core public
            // API; persist each imported bullet's content through add().
            for bullet in &bullets {
                inner
                    .add(&bullet.content, None, None, None, Some(bullet.metadata.clone()), false)
                    .await
                    .map_err(|e| {
                        PyRuntimeError::new_err(format!("import_data persist failed: {e}"))
                    })?;
            }
            Python::with_gil(|py| {
                Ok(conversions::import_result_to_pydict(py, &result)?
                    .into_any()
                    .unbind())
            })
        })
    }

    /// Run a decay sweep, optionally archiving sub-threshold bullets (async).
    #[pyo3(signature = (user_id=None, agent_id=None, archive=true))]
    fn run_decay_sweep(
        &self,
        py: Python<'_>,
        user_id: Option<String>,
        agent_id: Option<String>,
        archive: bool,
    ) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let bullets = inner
                .get_all(user_id.as_deref(), agent_id.as_deref(), None, None)
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("run_decay_sweep failed: {e}")))?;
            let engine = DecayEngine::new(conversions::core_decay_to_ace(
                &inner.config().ace.decay,
            ));
            let result = engine
                .sweep(&bullets)
                .map_err(|e| PyRuntimeError::new_err(format!("decay sweep failed: {e}")))?;
            if archive {
                for archived in &result.archived {
                    inner.delete(&archived.id.to_string()).await.map_err(|e| {
                        PyRuntimeError::new_err(format!("archive delete failed: {e}"))
                    })?;
                }
            }
            Python::with_gil(|py| {
                Ok(conversions::decay_sweep_to_pydict(py, &result)?
                    .into_any()
                    .unbind())
            })
        })
    }

    // -----------------------------------------------------------------------
    // Deep-ACE commands (mirror the sync Memory wrapper + the memorus-r CLI)
    // -----------------------------------------------------------------------

    /// Refresh `verified_status` across the store (async; CLI `verify`).
    ///
    /// Unlike the sync wrapper, the async engine exposes
    /// `apply_verification_patch`, so this method PERSISTS rehydrated anchors
    /// and verification outcomes (unless `dry_run`). Returns the same summary
    /// dict shape with `persisted` reflecting whether write-back ran.
    // Arg count mirrors the CLI verify flags surface.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (rehydrate_anchors=false, stale_only=false, scope=None, dry_run=false, user_id=None))]
    fn verify(
        &self,
        py: Python<'_>,
        rehydrate_anchors: bool,
        stale_only: bool,
        scope: Option<String>,
        dry_run: bool,
        user_id: Option<String>,
    ) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        let cfg = inner.config().clone();
        future_into_py(py, &self.rt, async move {
            let started = std::time::Instant::now();
            let verifier = FileSystemVerifier::new(cfg.ace.verification.clone());
            let project_root = verifier
                .resolve_project_root()
                .unwrap_or_else(|_| std::env::current_dir().unwrap_or_default());

            let bullets = inner
                .get_all(user_id.as_deref(), None, None, None)
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("verify get_all failed: {e}")))?;

            let prep = prepare_verify_bullets(
                bullets,
                rehydrate_anchors,
                stale_only,
                scope.as_deref(),
                &project_root,
            );

            // Phase 1 write-back: persist rehydrated anchors (neutral outcome)
            // for EVERY scope-filtered bullet, before the stale-only filter —
            // mirrors the CLI's two-phase ordering.
            if rehydrate_anchors && !dry_run {
                for (bullet, added) in prep.bullets.iter().zip(prep.anchors_added.iter()) {
                    if *added == 0 || bullet.anchors.is_empty() {
                        continue;
                    }
                    let neutral = neutral_anchor_outcome();
                    if let Err(e) = inner
                        .apply_verification_patch(
                            &bullet.id.to_string(),
                            &neutral,
                            Some(&bullet.anchors),
                        )
                        .await
                    {
                        tracing::warn!("verify: anchor write-back failed for {}: {e:#}", bullet.id);
                    }
                }
            }

            // Phase 2: verify only the stale-only subset.
            let (to_verify, verified_ids, verified_added) = mask_verify_subset(&prep);
            let outcomes = verifier
                .verify_many(&to_verify)
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("verify_many failed: {e}")))?;

            // Phase 2 write-back: persist verification status per bullet.
            if !dry_run {
                for (bullet, outcome) in to_verify.iter().zip(outcomes.iter()) {
                    if let Err(e) = inner
                        .apply_verification_patch(&bullet.id.to_string(), outcome, None)
                        .await
                    {
                        tracing::warn!("verify: status write-back failed for {}: {e:#}", bullet.id);
                    }
                }
            }

            let paired = pair_verify_outcomes(&verified_ids, &verified_added, &outcomes);
            let anchors_total = prep.anchors_total;
            let elapsed_ms = started.elapsed().as_millis() as u64;
            let persisted = !dry_run;
            let note = if dry_run {
                Some("dry_run requested; no write-back attempted")
            } else {
                None
            };
            Python::with_gil(|py| {
                Ok(conversions::verify_summary_to_pydict(
                    py,
                    &paired,
                    anchors_total,
                    elapsed_ms,
                    persisted,
                    note,
                )?
                .into_any()
                .unbind())
            })
        })
    }

    /// Inbox status counts (async; CLI `inbox status`). Offline file-read.
    #[pyo3(signature = ())]
    fn inbox_status(&self, py: Python<'_>) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let (inbox, path) = open_inbox(inner.config())?;
            let counts = inbox
                .counts()
                .map_err(|e| PyRuntimeError::new_err(format!("inbox counts failed: {e}")))?;
            Python::with_gil(|py| {
                Ok(conversions::inbox_counts_to_pydict(py, &path, &counts)?
                    .into_any()
                    .unbind())
            })
        })
    }

    /// Inbox flush (async; CLI `inbox flush`). Offline recovery only; the LLM
    /// distillation pass is not run (returns `distilled: false`).
    #[pyo3(signature = ())]
    fn inbox_flush(&self, py: Python<'_>) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let (inbox, path) = open_inbox(inner.config())?;
            let recovered = inbox
                .recover_crashed()
                .map_err(|e| PyRuntimeError::new_err(format!("inbox recover failed: {e}")))?;
            Python::with_gil(|py| {
                Ok(inbox_flush_to_pydict(py, &path, recovered)?.into_any().unbind())
            })
        })
    }

    /// List persisted TopicPages (async; CLI `topics list`). Offline read.
    #[pyo3(signature = ())]
    fn topics_list(&self, py: Python<'_>) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let (store, _cfg) = open_topic_store(inner.config())?;
            let pages = store
                .list_all()
                .map_err(|e| PyRuntimeError::new_err(format!("topics list failed: {e}")))?;
            Python::with_gil(|py| {
                Ok(conversions::topic_pages_to_pylist(py, &pages)?
                    .into_any()
                    .unbind())
            })
        })
    }

    /// Show one TopicPage's rendered markdown + metadata (async; CLI `topics show`).
    fn topics_show(&self, py: Python<'_>, slug: String) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let (store, _cfg) = open_topic_store(inner.config())?;
            let page = store
                .get_by_slug(&slug)
                .map_err(|e| PyRuntimeError::new_err(format!("topics show query failed: {e}")))?
                .ok_or_else(|| {
                    pyo3::exceptions::PyKeyError::new_err(format!(
                        "No topic page for slug '{slug}'"
                    ))
                })?;
            let md_path = store.md_path(&page.slug);
            let markdown = if md_path.exists() {
                std::fs::read_to_string(&md_path)
                    .map_err(|e| PyRuntimeError::new_err(format!("read MD failed: {e}")))?
            } else {
                memorus_ace::topic::store::render_markdown(
                    &page,
                    &std::collections::HashMap::new(),
                    &[],
                )
            };
            Python::with_gil(|py| {
                let dict = conversions::topic_page_to_pydict(py, &page)?;
                dict.set_item("markdown", markdown)?;
                Ok(dict.into_any().unbind())
            })
        })
    }

    /// Regenerate TopicPages (async; CLI `topics regen`). Offline engine pass
    /// (FallbackSummarizer, empty corpus); real LLM regen needs the daemon.
    #[pyo3(signature = (force=false))]
    fn topics_regen(&self, py: Python<'_>, force: bool) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let (store, mut cfg) = open_topic_store(inner.config())?;
            if force {
                cfg.enabled = true;
            }
            let report = run_topic_regen(&store, &cfg, force)?;
            Python::with_gil(|py| {
                let dict = conversions::topic_run_report_to_pydict(py, &report)?;
                dict.set_item("llm_regen", false)?;
                Ok(dict.into_any().unbind())
            })
        })
    }

    /// Show the effective / project / global purpose (async; CLI `purpose show`).
    /// Returns a dict or `None` when no purpose is defined.
    #[pyo3(signature = (scope="effective".to_string()))]
    fn purpose_show(&self, py: Python<'_>, scope: String) -> PyResult<PyObject> {
        // Purpose resolves from disk paths (CWD/$HOME .ace/purpose.md), not the
        // store, so no engine handle is captured.
        future_into_py(py, &self.rt, async move {
            let purpose = load_purpose_for_scope(&scope)?;
            Python::with_gil(|py| match purpose {
                Some(p) => Ok(conversions::purpose_to_pydict(py, &p)?.into_any().unbind()),
                None => Ok(py.None()),
            })
        })
    }

    /// Write a template `.ace/purpose.md` (async; CLI `purpose init`).
    #[pyo3(signature = (scope, force=false, name=None))]
    fn purpose_init(
        &self,
        py: Python<'_>,
        scope: String,
        force: bool,
        name: Option<String>,
    ) -> PyResult<PyObject> {
        future_into_py(py, &self.rt, async move {
            Python::with_gil(|py| {
                Ok(purpose_init_impl(py, &scope, force, name.as_deref())?
                    .into_any()
                    .unbind())
            })
        })
    }

    /// Preview how the effective purpose scores a bullet (async; CLI `purpose check`).
    #[pyo3(signature = (bullet_id, content="".to_string(), base_score=50.0))]
    fn purpose_check(
        &self,
        py: Python<'_>,
        bullet_id: String,
        content: String,
        base_score: f64,
    ) -> PyResult<PyObject> {
        future_into_py(py, &self.rt, async move {
            Python::with_gil(|py| {
                Ok(purpose_check_impl(py, &bullet_id, &content, base_score)?
                    .into_any()
                    .unbind())
            })
        })
    }

    /// List the consolidate review queue (async; CLI `review list`).
    #[pyo3(signature = ())]
    fn review_list(&self, py: Python<'_>) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let rows = read_review_queue(inner.config())?;
            Python::with_gil(|py| review_rows_to_pylist(py, &rows))
        })
    }

    /// Run a consolidation pass (async; CLI `consolidate --now`). Pure scan
    /// only; durable apply requires the daemon's storage adapter
    /// (`executed: false`).
    #[pyo3(signature = (max_per_pass=5000, user_id=None))]
    fn consolidate_run(
        &self,
        py: Python<'_>,
        max_per_pass: usize,
        user_id: Option<String>,
    ) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let bullets = inner
                .get_all(user_id.as_deref(), None, None, None)
                .await
                .map_err(|e| {
                    PyRuntimeError::new_err(format!("consolidate_run get_all failed: {e}"))
                })?;
            // Build the curator from the loaded config so the configured
            // `[ace.curator]` thresholds reach the scan (bridged via
            // memorus_ace::config_bridge), instead of the ace default.
            let curator = Curator::new((&inner.config().ace.curator).into());
            let result = curator.consolidate_corpus(&bullets, max_per_pass);
            Python::with_gil(|py| {
                let dict = consolidate_result_to_pydict(py, &result)?;
                dict.set_item("executed", false)?;
                dict.set_item(
                    "message",
                    "consolidate scan only; durable apply requires the daemon's storage adapter",
                )?;
                Ok(dict.into_any().unbind())
            })
        })
    }
}
