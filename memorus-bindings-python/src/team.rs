//! Team shadow-merge READ-path for the Python binding.
//!
//! When a search is performed with `scope="team:NAME"`, this module merges
//! team-pool knowledge READ-ONLY into the local results. It reuses the exact
//! Rust orchestration the CLI/server team layer is built on:
//!
//!   1. Bridge the local `SearchResult`s back to `TeamSearchResult` (the input
//!      shadow_merge expects) by reconstructing each `BulletMetadata` from the
//!      vector-store payload via [`payload_to_bullet`]. This is lossless for the
//!      fields shadow_merge uses (`hash` for dedup, `decay_weight`/`score` for
//!      effective scoring, `tags`/`incompatible_tags` for conflicts).
//!   2. Build the offline team backend(s) — currently [`GitFallbackStorage`]
//!      over a `.ace/playbook.jsonl` file — and fan them out through
//!      [`MultiPoolRetriever::search_all`] (per-backend 50 ms timeout, failures
//!      degrade to empty, never error).
//!   3. Merge with [`shadow_merge`] (local_boost=1.5, team_boost=1.0; dedup by
//!      hash with local winning; incompatible_tags conflicts drop the team
//!      bullet; Mandatory-enforcement bullets float to the top).
//!
//! The team pool is strictly read-only: nothing here writes to the local store.
//! When no team source is available (no playbook file, or an empty one), the
//! backend reports `is_available() == false`, `search_all` returns no team
//! results, and `shadow_merge` degrades to exactly the local results — so a
//! `team:NAME` search with no team source behaves like a plain local search
//! rather than crashing.

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use tokio::runtime::Runtime;

use memorus_core::engine::crud::payload_to_bullet;
use memorus_core::filter::scope_union_filter;
use memorus_core::memory::SearchResult;
use memorus_core::models::Scope;

use memorus_team::git_fallback::GitFallbackStorage;
use memorus_team::multi_pool::MultiPoolRetriever;
use memorus_team::shadow_merge::{shadow_merge, MergedResult, ShadowMergeConfig};
use memorus_team::storage_backend::TeamSearchResult;

use crate::conversions;

/// Default offline team-pool path (relative to the process cwd), matching the
/// `GitFallbackStorage` convention used by the CLI team commands.
const DEFAULT_TEAM_POOL_PATH: &str = ".ace/playbook.jsonl";

/// Resolve the offline team-pool JSONL path from an optional caller override.
///
/// No `[team]` section exists in `MemorusConfig`, so the path is supplied per
/// search via the search-config dict key `team_pool_path` (parsed upstream into
/// `Option<String>`). When absent we fall back to the `.ace/playbook.jsonl`
/// convention relative to the current working directory.
pub(crate) fn resolve_team_pool_path(team_pool_path: Option<String>) -> PathBuf {
    team_pool_path
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_TEAM_POOL_PATH))
}

/// Bridge local engine `SearchResult`s into the `TeamSearchResult` shape that
/// `shadow_merge` consumes for the local layer.
///
/// Each `SearchResult.metadata` is the vector-store payload, which round-trips
/// to a full `BulletMetadata` via `payload_to_bullet` (no vector needed). The
/// bullet's `hash`/`decay_weight`/`tags` therefore survive intact so dedup,
/// scoring, and conflict resolution behave the same as the native Rust path.
///
/// When `scope` is `Some`, the reconstructed bullet is filtered through the
/// core [`scope_union_filter`] (requested project/team ∪ global) BEFORE it is
/// merged, so a `team:NAME` search does not pull in unrelated project-scoped
/// local rows. This mirrors the scope semantics core search applies to its own
/// vector-store filter — the team path previously searched the local store with
/// no scope filter, leaking out-of-scope local bullets into the merge.
fn local_results_to_team_results(
    local: &[SearchResult],
    scope: Option<&Scope>,
) -> Vec<TeamSearchResult> {
    let scope_filter = scope.map(scope_union_filter);
    local
        .iter()
        .filter_map(|r| {
            // `payload_to_bullet` only errors on an unrecoverable payload; skip
            // such a row rather than fail the whole merge (a malformed local hit
            // should not sink a team-scoped search).
            let bullet = payload_to_bullet(&r.metadata, &r.id, None).ok()?;
            // Apply the requested scope (team ∪ global) over the reconstructed
            // bullet's typed `scope` field so the local arm honors the same
            // scope boundary as the core vector-store filter.
            if let Some(f) = &scope_filter {
                if !f.evaluate(&bullet) {
                    return None;
                }
            }
            // Local layer → LocalAuthored provenance, advisory enforcement.
            Some(TeamSearchResult::new(bullet, r.score))
        })
        .collect()
}

/// Async core of the team shadow-merge for a `team:NAME` scoped search.
///
/// `local_results` are the hits the local engine already produced; `query` and
/// `top_k` drive the team-backend fan-out. The returned `MergedResult`s are
/// sorted (mandatory first, then by effective score desc) and tagged with their
/// source backend. This performs NO writes to the local store.
///
/// The async wrapper awaits this directly (it is already running on its tokio
/// runtime); the sync wrapper drives it via [`team_shadow_merge_blocking`].
pub(crate) async fn team_shadow_merge_async(
    local_results: &[SearchResult],
    query: &str,
    top_k: usize,
    team_pool_path: Option<String>,
    scope: Option<Scope>,
) -> PyResult<Vec<MergedResult>> {
    let pool_path = resolve_team_pool_path(team_pool_path);

    // GitFallbackStorage::new never errors on a missing file (it loads zero
    // bullets and reports is_available()==false); a real error here is an
    // unreadable/locked file, which we surface rather than mask.
    let git_storage = GitFallbackStorage::new(pool_path)
        .map_err(|e| PyRuntimeError::new_err(format!("team pool load failed: {e}")))?;

    let mut retriever = MultiPoolRetriever::new();
    retriever.add_backend(Arc::new(git_storage));

    // Fan out to the (available) team backends in parallel. Unavailable /
    // failed / timed-out backends degrade to empty — never an error.
    let team_backend_results = retriever.search_all(query, top_k).await;

    let local_team_results = local_results_to_team_results(local_results, scope.as_ref());

    Ok(shadow_merge(
        &local_team_results,
        &team_backend_results,
        &ShadowMergeConfig::default(),
    ))
}

/// Blocking driver for the sync `Memory::search` team path.
///
/// The core sync `Memory` owns a private runtime we cannot borrow, so the sync
/// wrapper hands in a fresh short-lived runtime (see
/// `memory::team_search_runtime`) to drive the bounded async fan-out.
pub(crate) fn team_shadow_merge_blocking(
    rt: &Runtime,
    local_results: &[SearchResult],
    query: &str,
    top_k: usize,
    team_pool_path: Option<String>,
    scope: Option<Scope>,
) -> PyResult<Vec<MergedResult>> {
    rt.block_on(team_shadow_merge_async(
        local_results,
        query,
        top_k,
        team_pool_path,
        scope,
    ))
}

/// Convert a `MergedResult` slice into the Python search-result list shape.
///
/// Each dict mirrors the plain search-result contract (`id`, `memory`, `score`,
/// `metadata`) so existing callers read merged results identically, and adds two
/// team-specific keys:
///   * `source`       — backend name ("local" / "git-fallback" / "team-cache").
///   * `is_mandatory` — whether the bullet was injected via Mandatory enforcement.
///
/// `score` carries the merge's `effective_score` (layer-boosted), which is the
/// value the merge sorted on. Mandatory bullets carry `f64::MAX`; that is left
/// as-is so the Python side can recognise the enforced-top ordering.
pub(crate) fn merged_results_to_pylist<'py>(
    py: Python<'py>,
    merged: &[MergedResult],
) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<Bound<'py, PyDict>> = merged
        .iter()
        .map(|m| merged_result_to_pydict(py, m))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

/// Convert a single `MergedResult` to the Python result dict (see list docs).
fn merged_result_to_pydict<'py>(
    py: Python<'py>,
    merged: &MergedResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("id", merged.bullet.id.to_string())?;
    dict.set_item("memory", &merged.bullet.content)?;
    dict.set_item("score", merged.effective_score)?;
    // Reuse the canonical bullet->dict conversion for the metadata blob so a
    // merged team hit carries the same field set as a local one.
    dict.set_item("metadata", conversions::bullet_to_pydict(py, &merged.bullet)?)?;
    dict.set_item("source", &merged.source)?;
    dict.set_item("is_mandatory", merged.is_mandatory)?;
    Ok(dict)
}

#[cfg(test)]
mod tests {
    use super::*;
    use memorus_core::memory::SearchResult;
    use serde_json::Value;
    use std::collections::HashMap;

    /// Build a minimal local `SearchResult` whose payload encodes the given
    /// serialized `scope` value (the form `payload_to_bullet` reads back).
    fn search_result(id: &str, scope: Value) -> SearchResult {
        let mut metadata = HashMap::new();
        metadata.insert("content".to_string(), Value::String(format!("c-{id}")));
        metadata.insert("scope".to_string(), scope);
        SearchResult {
            id: id.to_string(),
            memory: format!("c-{id}"),
            score: 1.0,
            metadata,
            verified_status: None,
            trust_score: None,
            dropped_stale_count: 0,
        }
    }

    #[test]
    fn local_arm_keeps_team_and_global_drops_other_scopes() {
        // A team:alpha search must keep team:alpha + global local rows and drop
        // an unrelated project / different-team row (team ∪ global semantics).
        let local = vec![
            search_result("a", serde_json::json!({ "team": "alpha" })),
            search_result("b", Value::String("global".to_string())),
            search_result("c", serde_json::json!({ "project": "proj" })),
            search_result("d", serde_json::json!({ "team": "beta" })),
        ];
        let scope = Scope::Team("alpha".to_string());
        let kept = local_results_to_team_results(&local, Some(&scope));
        let contents: Vec<&str> = kept.iter().map(|r| r.bullet.content.as_str()).collect();
        assert_eq!(kept.len(), 2, "only team:alpha + global survive, got {contents:?}");
        assert!(contents.contains(&"c-a"), "team:alpha row kept");
        assert!(contents.contains(&"c-b"), "global row kept");
        assert!(!contents.contains(&"c-c"), "unrelated project row dropped");
        assert!(!contents.contains(&"c-d"), "other-team row dropped");
    }

    #[test]
    fn local_arm_without_scope_keeps_everything() {
        // No scope filter (None) preserves the prior pass-through behavior.
        let local = vec![
            search_result("a", serde_json::json!({ "team": "alpha" })),
            search_result("c", serde_json::json!({ "project": "proj" })),
        ];
        let kept = local_results_to_team_results(&local, None);
        assert_eq!(kept.len(), 2, "unfiltered merge keeps all local rows");
    }
}
