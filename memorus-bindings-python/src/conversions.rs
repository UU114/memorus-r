//! Bidirectional conversions between Rust data types and Python dicts/lists.
//!
//! All `DateTime<Utc>` values are converted to ISO 8601 strings.
//! All `Option<T>` values map to Python `None` when absent.
//! Missing dict keys use Rust default values.

use std::collections::HashMap;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyNone, PyString};

use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::import_export::ImportResult;
use memorus_core::memory::{
    AddResult, AddResultItem, HistoryEntry, MemoryEvent, SearchResult,
};
use memorus_core::models::{BulletMetadata, Scope, VerifiedStatus};

use memorus_ace::curator::conflict::ConflictInfo;
use memorus_ace::decay::DecaySweepResult;
use memorus_ace::reflector::inbox::InboxCounts;
use memorus_ace::topic::engine::TopicRunReport;
use memorus_ace::topic::store::TopicPage;

use memorus_core::models::Anchor;
use memorus_core::purpose::PoolPurpose;
use memorus_core::traits::verifier::VerificationOutcome;

/// Metadata key under which a bullet's scope is encoded. Mirrors the Python
/// `memorus_scope` convention so add()/export()/status() agree on the wire.
pub(crate) const SCOPE_METADATA_KEY: &str = "memorus_scope";

// ---------------------------------------------------------------------------
// BulletMetadata -> Python dict
// ---------------------------------------------------------------------------

/// Convert a BulletMetadata to a Python dict with all fields.
pub fn bullet_to_pydict<'py>(py: Python<'py>, bullet: &BulletMetadata) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);

    dict.set_item("id", bullet.id.to_string())?;
    dict.set_item("content", &bullet.content)?;
    dict.set_item("hash", &bullet.hash)?;
    dict.set_item("section", serde_json::to_value(&bullet.section)
        .unwrap_or_default()
        .as_str()
        .unwrap_or("general"))?;
    dict.set_item("knowledge_type", serde_json::to_value(&bullet.knowledge_type)
        .unwrap_or_default()
        .as_str()
        .unwrap_or("method"))?;
    dict.set_item("instructivity_score", bullet.instructivity_score)?;
    dict.set_item("recall_count", bullet.recall_count)?;
    dict.set_item("last_recall", match &bullet.last_recall {
        Some(dt) => dt.to_rfc3339().into_pyobject(py)?.into_any().unbind(),
        None => py.None(),
    })?;
    dict.set_item("decay_weight", bullet.decay_weight)?;
    dict.set_item("related_tools", vec_str_to_pylist(py, &bullet.related_tools)?)?;
    dict.set_item("related_files", vec_str_to_pylist(py, &bullet.related_files)?)?;
    dict.set_item("key_entities", vec_str_to_pylist(py, &bullet.key_entities)?)?;
    dict.set_item("tags", vec_str_to_pylist(py, &bullet.tags)?)?;
    dict.set_item("distilled_rule", match &bullet.distilled_rule {
        Some(s) => s.into_pyobject(py)?.into_any().unbind(),
        None => py.None(),
    })?;
    dict.set_item("source_type", serde_json::to_value(&bullet.source_type)
        .unwrap_or_default()
        .as_str()
        .unwrap_or("interaction"))?;
    dict.set_item("memory_category", serde_json::to_value(&bullet.memory_category)
        .unwrap_or_default()
        .as_str()
        .unwrap_or("general"))?;
    // BulletMetadata was renamed in STORY-R099; keep the legacy wire key
    // for Python consumers still reading "last_verified_at".
    dict.set_item("last_verified_at", match &bullet.verified_at {
        Some(dt) => dt.to_rfc3339().into_pyobject(py)?.into_any().unbind(),
        None => py.None(),
    })?;
    dict.set_item("scope", scope_to_string(&bullet.scope))?;
    dict.set_item("schema_version", bullet.schema_version)?;
    dict.set_item("incompatible_tags", vec_str_to_pylist(py, &bullet.incompatible_tags)?)?;
    dict.set_item("metadata", json_map_to_pydict(py, &bullet.metadata)?)?;
    dict.set_item("user_id", match &bullet.user_id {
        Some(s) => s.into_pyobject(py)?.into_any().unbind(),
        None => py.None(),
    })?;
    dict.set_item("agent_id", match &bullet.agent_id {
        Some(s) => s.into_pyobject(py)?.into_any().unbind(),
        None => py.None(),
    })?;
    dict.set_item("run_id", match &bullet.run_id {
        Some(s) => s.into_pyobject(py)?.into_any().unbind(),
        None => py.None(),
    })?;
    dict.set_item("created_at", bullet.created_at.to_rfc3339())?;
    dict.set_item("updated_at", bullet.updated_at.to_rfc3339())?;

    Ok(dict)
}

/// Convert a Vec<BulletMetadata> to a Python list of dicts.
pub fn bullets_to_pylist<'py>(
    py: Python<'py>,
    bullets: &[BulletMetadata],
) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<Bound<'py, PyDict>> = bullets
        .iter()
        .map(|b| bullet_to_pydict(py, b))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

// ---------------------------------------------------------------------------
// SearchResult -> Python dict
// ---------------------------------------------------------------------------

/// Convert a SearchResult to a Python dict.
///
/// STORY-R102 — when verifier is active, also emits `verified_status` and
/// `trust_score` keys. Absent fields stay absent on the Python side so the
/// pre-R102 dict shape is preserved for verifier-off deployments.
pub fn search_result_to_pydict<'py>(
    py: Python<'py>,
    result: &SearchResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("id", &result.id)?;
    dict.set_item("memory", &result.memory)?;
    dict.set_item("score", result.score)?;
    dict.set_item("metadata", json_map_to_pydict(py, &result.metadata)?)?;
    if let Some(status) = result.verified_status {
        // Reuse the enum's serde form so Python callers get the same
        // "verified" / "stale" / "unverifiable" / "not_applicable" strings.
        let status_str = match serde_json::to_value(status) {
            Ok(serde_json::Value::String(s)) => s,
            _ => String::new(),
        };
        if !status_str.is_empty() {
            dict.set_item("verified_status", status_str)?;
        }
    }
    if let Some(trust) = result.trust_score {
        dict.set_item("trust_score", trust)?;
    }
    // STORY-R103 — when the active verification policy dropped stale bullets
    // from this search call, every surviving result carries the count so the
    // shim can surface a "filtered N stale" hint. Mirror the core's
    // skip-when-zero wire shape: omit the key entirely for the flag/demote
    // (and verifier-off) paths so the pre-R103 dict shape is preserved.
    if result.dropped_stale_count > 0 {
        dict.set_item("dropped_stale_count", result.dropped_stale_count)?;
    }
    Ok(dict)
}

/// Convert a Vec<SearchResult> to a Python list of dicts.
pub fn search_results_to_pylist<'py>(
    py: Python<'py>,
    results: &[SearchResult],
) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<Bound<'py, PyDict>> = results
        .iter()
        .map(|r| search_result_to_pydict(py, r))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

// ---------------------------------------------------------------------------
// HistoryEntry -> Python dict
// ---------------------------------------------------------------------------

/// Convert a HistoryEntry to a Python dict.
pub fn history_entry_to_pydict<'py>(
    py: Python<'py>,
    entry: &HistoryEntry,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("id", &entry.id)?;
    dict.set_item("memory_id", &entry.memory_id)?;
    dict.set_item("old_memory", match &entry.old_memory {
        Some(s) => s.into_pyobject(py)?.into_any().unbind(),
        None => py.None(),
    })?;
    dict.set_item("new_memory", match &entry.new_memory {
        Some(s) => s.into_pyobject(py)?.into_any().unbind(),
        None => py.None(),
    })?;
    dict.set_item("event", memory_event_to_str(&entry.event))?;
    dict.set_item("created_at", entry.created_at.to_rfc3339())?;
    Ok(dict)
}

/// Convert a Vec<HistoryEntry> to a Python list of dicts.
pub fn history_entries_to_pylist<'py>(
    py: Python<'py>,
    entries: &[HistoryEntry],
) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<Bound<'py, PyDict>> = entries
        .iter()
        .map(|e| history_entry_to_pydict(py, e))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

// ---------------------------------------------------------------------------
// AddResult -> Python dict
// ---------------------------------------------------------------------------

/// Convert an AddResult to a Python dict.
pub fn add_result_to_pydict<'py>(
    py: Python<'py>,
    result: &AddResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let items: Vec<Bound<'py, PyDict>> = result
        .results
        .iter()
        .map(|item| add_result_item_to_pydict(py, item))
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("results", PyList::new(py, items)?)?;
    Ok(dict)
}

/// Convert an AddResultItem to a Python dict.
fn add_result_item_to_pydict<'py>(
    py: Python<'py>,
    item: &AddResultItem,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("id", &item.id)?;
    dict.set_item("memory", &item.memory)?;
    dict.set_item("event", memory_event_to_str(&item.event))?;
    Ok(dict)
}

// ---------------------------------------------------------------------------
// High-level operation results -> Python objects
// ---------------------------------------------------------------------------

/// Build the `status()` result dict from an already-loaded bullet corpus.
///
/// Shape mirrors `memorus.core.memory.Memory.status`:
/// `{total, ace_enabled, sections, knowledge_types, avg_decay_weight}`.
/// `sections` and `knowledge_types` are count maps keyed by the bullet's serde
/// enum string; `avg_decay_weight` is rounded to 2 decimals (0.0 when empty).
pub(crate) fn status_to_pydict<'py>(
    py: Python<'py>,
    bullets: &[BulletMetadata],
    ace_enabled: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mut sections: HashMap<String, u64> = HashMap::new();
    let mut knowledge_types: HashMap<String, u64> = HashMap::new();
    let mut total_decay: f64 = 0.0;

    for bullet in bullets {
        // Reuse the same serde-string forms emitted by bullet_to_pydict so the
        // distribution keys match the per-bullet `section`/`knowledge_type`.
        let section = serde_json::to_value(&bullet.section)
            .unwrap_or_default()
            .as_str()
            .unwrap_or("general")
            .to_string();
        let ktype = serde_json::to_value(&bullet.knowledge_type)
            .unwrap_or_default()
            .as_str()
            .unwrap_or("method")
            .to_string();
        *sections.entry(section).or_insert(0) += 1;
        *knowledge_types.entry(ktype).or_insert(0) += 1;
        total_decay += bullet.decay_weight;
    }

    let count = bullets.len();
    let avg_decay = if count > 0 {
        // Match the Python side's round(.., 2).
        let raw = total_decay / count as f64;
        (raw * 100.0).round() / 100.0
    } else {
        0.0
    };

    let dict = PyDict::new(py);
    dict.set_item("total", count)?;
    dict.set_item("ace_enabled", ace_enabled)?;

    let sections_dict = PyDict::new(py);
    for (k, v) in &sections {
        sections_dict.set_item(k, v)?;
    }
    dict.set_item("sections", sections_dict)?;

    let ktypes_dict = PyDict::new(py);
    for (k, v) in &knowledge_types {
        ktypes_dict.set_item(k, v)?;
    }
    dict.set_item("knowledge_types", ktypes_dict)?;
    dict.set_item("avg_decay_weight", avg_decay)?;
    Ok(dict)
}

/// Build the `export(format="json")` envelope dict.
///
/// Shape mirrors `memorus.core.memory.Memory.export`:
/// `{version, exported_at, total, memories}` where `memories` is the same
/// list-of-dicts produced by [`bullets_to_pylist`].
pub(crate) fn export_json_to_pydict<'py>(
    py: Python<'py>,
    bullets: &[BulletMetadata],
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("version", "1.0")?;
    dict.set_item("exported_at", chrono::Utc::now().to_rfc3339())?;
    dict.set_item("total", bullets.len())?;
    dict.set_item("memories", bullets_to_pylist(py, bullets)?)?;
    Ok(dict)
}

/// Build the `import_data()` result dict from an [`ImportResult`].
///
/// Shape mirrors `memorus.core.memory.Memory.import_data`:
/// `{imported, skipped, merged}`. The core `ImportResult` has no separate
/// "merged" counter (dedupe surfaces as `skipped`), so `merged` is reported as
/// 0 to keep the contract's three-key shape intact.
pub(crate) fn import_result_to_pydict<'py>(
    py: Python<'py>,
    result: &ImportResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("imported", result.imported)?;
    dict.set_item("skipped", result.skipped)?;
    dict.set_item("merged", 0usize)?;
    Ok(dict)
}

/// Build the `run_decay_sweep()` result dict from a [`DecaySweepResult`].
///
/// Shape mirrors `memorus.core.memory.Memory.run_decay_sweep`:
/// `{updated, archived, permanent, unchanged, errors}`. All four classifier
/// buckets are reported as counts; `errors` is a (currently always empty) list
/// so callers can append per-bullet write failures from the Bind stage.
///
/// `unchanged` counts updated bullets whose recomputed weight equals the prior
/// stored weight (sweep emits every active bullet as an update), so the Python
/// distinction between "rewritten" and "no-op" rows is preserved.
pub(crate) fn decay_sweep_to_pydict<'py>(
    py: Python<'py>,
    result: &DecaySweepResult,
) -> PyResult<Bound<'py, PyDict>> {
    let unchanged = result
        .updated
        .iter()
        .filter(|u| (u.old_weight - u.new_weight).abs() < f64::EPSILON)
        .count();
    let updated = result.updated.len().saturating_sub(unchanged);

    let dict = PyDict::new(py);
    dict.set_item("updated", updated)?;
    dict.set_item("archived", result.archived.len())?;
    dict.set_item("permanent", result.permanent.len())?;
    dict.set_item("unchanged", unchanged)?;
    dict.set_item("errors", PyList::empty(py))?;
    Ok(dict)
}

/// Convert a single `ConflictInfo` to a Python dict.
///
/// Keys mirror `memorus.core.engines.curator.conflict.Conflict`:
/// `memory_a_content`, `memory_b_id`, `memory_b_content`, `similarity`,
/// `reason`, and the snake_case `conflict_type` wire string.
pub(crate) fn conflict_to_pydict<'py>(
    py: Python<'py>,
    conflict: &ConflictInfo,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("memory_a_content", &conflict.candidate_content)?;
    dict.set_item("memory_b_id", conflict.existing_id.to_string())?;
    dict.set_item("memory_b_content", &conflict.existing_content)?;
    dict.set_item("similarity", conflict.similarity)?;
    dict.set_item("reason", &conflict.reason)?;
    dict.set_item("conflict_type", conflict.conflict_type.as_wire_str())?;
    Ok(dict)
}

/// Convert a slice of `ConflictInfo` to a Python list of dicts.
pub(crate) fn conflicts_to_pylist<'py>(
    py: Python<'py>,
    conflicts: &[ConflictInfo],
) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<Bound<'py, PyDict>> = conflicts
        .iter()
        .map(|c| conflict_to_pydict(py, c))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

// ---------------------------------------------------------------------------
// Deep-ACE command results -> Python objects
// ---------------------------------------------------------------------------

/// Map a [`VerifiedStatus`] to its serde wire string ("verified" / "stale" /
/// "unverifiable" / "not_applicable"), matching the Python `VerifiedStatus`.
pub(crate) fn verified_status_wire(status: VerifiedStatus) -> String {
    match serde_json::to_value(status) {
        Ok(serde_json::Value::String(s)) => s,
        _ => String::new(),
    }
}

/// Build a single per-bullet verify outcome dict.
///
/// Shape: `{id, status, trust_score, verified_at, anchors_added}` where
/// `status` is the wire string, `trust_score` is `None` for NotApplicable, and
/// `anchors_added` is the count of anchors rehydrated onto this bullet (0 when
/// the rehydrate phase was off or found nothing).
pub(crate) fn verify_outcome_to_pydict<'py>(
    py: Python<'py>,
    id: &str,
    outcome: &VerificationOutcome,
    anchors_added: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("id", id)?;
    dict.set_item("status", verified_status_wire(outcome.verified_status))?;
    match outcome.trust_score {
        Some(t) => dict.set_item("trust_score", t)?,
        None => dict.set_item("trust_score", py.None())?,
    }
    dict.set_item("verified_at", outcome.verified_at.to_rfc3339())?;
    dict.set_item("anchors_added", anchors_added)?;
    Ok(dict)
}

/// Build the `verify()` summary dict.
///
/// Mirrors the Rust CLI verify report counters plus a `per_bullet` list and a
/// `persisted` flag. `outcomes` pairs each verified bullet id with its outcome
/// and the per-bullet anchors-added count. Counters are derived from the
/// outcome statuses so the summary and the per-bullet list never disagree.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_summary_to_pydict<'py>(
    py: Python<'py>,
    outcomes: &[(String, VerificationOutcome, usize)],
    anchors_added_total: u64,
    elapsed_ms: u64,
    persisted: bool,
    persist_note: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let (mut verified, mut stale, mut unverifiable, mut not_applicable) = (0u64, 0u64, 0u64, 0u64);
    let per_bullet: Vec<Bound<'py, PyDict>> = outcomes
        .iter()
        .map(|(id, outcome, added)| {
            match outcome.verified_status {
                VerifiedStatus::Verified => verified += 1,
                VerifiedStatus::Stale => stale += 1,
                VerifiedStatus::Unverifiable => unverifiable += 1,
                VerifiedStatus::NotApplicable => not_applicable += 1,
            }
            verify_outcome_to_pydict(py, id, outcome, *added)
        })
        .collect::<PyResult<Vec<_>>>()?;

    dict.set_item("verified", verified)?;
    dict.set_item("stale", stale)?;
    dict.set_item("unverifiable", unverifiable)?;
    dict.set_item("not_applicable", not_applicable)?;
    dict.set_item("anchors_added", anchors_added_total)?;
    dict.set_item("elapsed_ms", elapsed_ms)?;
    dict.set_item("persisted", persisted)?;
    if let Some(note) = persist_note {
        dict.set_item("persist_note", note)?;
    }
    dict.set_item("per_bullet", PyList::new(py, per_bullet)?)?;
    Ok(dict)
}

/// Build the `inbox_status()` dict.
///
/// Shape mirrors the CLI inbox status JSON:
/// `{path, pending, in_progress, consumed_last_hour, skipped, total}`.
pub(crate) fn inbox_counts_to_pydict<'py>(
    py: Python<'py>,
    path: &str,
    counts: &InboxCounts,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("path", path)?;
    dict.set_item("pending", counts.pending)?;
    dict.set_item("in_progress", counts.in_progress)?;
    dict.set_item("consumed_last_hour", counts.consumed_last_hour)?;
    dict.set_item("skipped", counts.skipped)?;
    dict.set_item("total", counts.total)?;
    Ok(dict)
}

/// Convert a [`TopicPage`] to a Python dict.
///
/// Shape mirrors the CLI `topics list --json` row:
/// `{id, slug, title, summary, bullet_count, bullet_ids, source_hash,
/// model_hash, created_at, updated_at}`.
pub(crate) fn topic_page_to_pydict<'py>(
    py: Python<'py>,
    page: &TopicPage,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("id", &page.id)?;
    dict.set_item("slug", &page.slug)?;
    dict.set_item("title", &page.title)?;
    dict.set_item("summary", &page.summary)?;
    dict.set_item("bullet_count", page.bullet_ids.len())?;
    dict.set_item("bullet_ids", vec_str_to_pylist(py, &page.bullet_ids)?)?;
    dict.set_item("source_hash", &page.source_hash)?;
    dict.set_item("model_hash", &page.model_hash)?;
    dict.set_item("created_at", page.created_at.to_rfc3339())?;
    dict.set_item("updated_at", page.updated_at.to_rfc3339())?;
    Ok(dict)
}

/// Convert a slice of [`TopicPage`] to a Python list of dicts.
pub(crate) fn topic_pages_to_pylist<'py>(
    py: Python<'py>,
    pages: &[TopicPage],
) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<Bound<'py, PyDict>> = pages
        .iter()
        .map(|p| topic_page_to_pydict(py, p))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

/// Build the `topics_regen()` report dict from a [`TopicRunReport`].
///
/// Shape mirrors the CLI `topics regen --json`.
pub(crate) fn topic_run_report_to_pydict<'py>(
    py: Python<'py>,
    report: &TopicRunReport,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("clusters_found", report.clusters_found)?;
    dict.set_item("pages_created", report.pages_created)?;
    dict.set_item("pages_updated", report.pages_updated)?;
    dict.set_item("pages_unchanged", report.pages_unchanged)?;
    dict.set_item("orphan_candidates", vec_str_to_pylist(py, &report.orphan_candidates)?)?;
    dict.set_item("llm_calls", report.llm_calls)?;
    dict.set_item("fallback_calls", report.fallback_calls)?;
    dict.set_item("duration_seconds", report.duration_seconds)?;
    Ok(dict)
}

/// Build a `purpose_show()` dict from a resolved [`PoolPurpose`].
///
/// Shape mirrors the CLI `purpose show --json`:
/// `{scope, keywords, excluded_topics, intent_body, source_path,
/// nominate_threshold}`. The caller decides whether to return this (non-empty)
/// or `None` (empty purpose).
pub(crate) fn purpose_to_pydict<'py>(
    py: Python<'py>,
    purpose: &PoolPurpose,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("scope", &purpose.scope)?;
    dict.set_item("keywords", vec_str_to_pylist(py, &purpose.keywords)?)?;
    dict.set_item("excluded_topics", vec_str_to_pylist(py, &purpose.excluded_topics)?)?;
    dict.set_item("intent_body", &purpose.intent_body)?;
    match &purpose.source_path {
        Some(p) => dict.set_item("source_path", p.display().to_string())?,
        None => dict.set_item("source_path", py.None())?,
    }
    dict.set_item("nominate_threshold", purpose.nominate_threshold)?;
    Ok(dict)
}

/// Build the `purpose_check()` dict.
///
/// Shape mirrors the CLI `purpose check --json`:
/// `{bullet_id, base_score, adjusted_score, keyword_hits, exclusion_hits,
/// purpose_empty}`.
pub(crate) fn purpose_check_to_pydict<'py>(
    py: Python<'py>,
    bullet_id: &str,
    base_score: f64,
    adjusted_score: f64,
    keyword_hits: &[String],
    exclusion_hits: &[String],
    purpose_empty: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("bullet_id", bullet_id)?;
    dict.set_item("base_score", base_score)?;
    dict.set_item("adjusted_score", adjusted_score)?;
    dict.set_item("keyword_hits", vec_str_to_pylist(py, keyword_hits)?)?;
    dict.set_item("exclusion_hits", vec_str_to_pylist(py, exclusion_hits)?)?;
    dict.set_item("purpose_empty", purpose_empty)?;
    Ok(dict)
}

/// Convert a `serde_json::Value` to a Python object (public re-export of the
/// internal recursive converter, used by review_list to surface raw JSONL rows).
pub(crate) fn json_value_to_py(py: Python<'_>, value: &serde_json::Value) -> PyResult<PyObject> {
    json_value_to_pyobject(py, value)
}

// Compile-time witness that the Anchor type round-tripped by verify stays in
// scope (the verify methods build per-bullet anchor lists from it).
const _: fn() = || {
    let _: Anchor;
};

// ---------------------------------------------------------------------------
// Python dict -> metadata HashMap<String, Value>
// ---------------------------------------------------------------------------

/// Parse an optional Python dict into a HashMap<String, serde_json::Value>.
///
/// Values are converted to their closest JSON equivalents:
/// - str -> String, int -> Number, float -> Number, bool -> Bool,
/// - None -> Null, list -> Array, dict -> Object.
pub fn pydict_to_metadata(
    dict: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<HashMap<String, serde_json::Value>>> {
    let Some(dict) = dict else {
        return Ok(None);
    };
    let mut map = HashMap::new();
    for (key, value) in dict.iter() {
        let k: String = key.extract()?;
        let v = pyany_to_json_value(&value)?;
        map.insert(k, v);
    }
    Ok(Some(map))
}

// ---------------------------------------------------------------------------
// Python dict -> FilterExpression (recursive)
// ---------------------------------------------------------------------------

/// Convert a Python dict to a FilterExpression (recursive for AND/OR/NOT).
pub fn pydict_to_filter(dict: &Bound<'_, PyDict>) -> PyResult<FilterExpression> {
    // Check for AND
    if let Some(and_val) = dict.get_item("AND")? {
        let py_list = and_val
            .downcast::<PyList>()
            .map_err(|_| PyTypeError::new_err("'AND' value must be a list"))?;
        let mut filters = Vec::new();
        for item in py_list.iter() {
            let sub_dict = item
                .downcast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("Each AND filter must be a dict"))?;
            filters.push(pydict_to_filter(sub_dict)?);
        }
        return Ok(FilterExpression::And(filters));
    }

    // Check for OR
    if let Some(or_val) = dict.get_item("OR")? {
        let py_list = or_val
            .downcast::<PyList>()
            .map_err(|_| PyTypeError::new_err("'OR' value must be a list"))?;
        let mut filters = Vec::new();
        for item in py_list.iter() {
            let sub_dict = item
                .downcast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("Each OR filter must be a dict"))?;
            filters.push(pydict_to_filter(sub_dict)?);
        }
        return Ok(FilterExpression::Or(filters));
    }

    // Check for NOT
    if let Some(not_val) = dict.get_item("NOT")? {
        let sub_dict = not_val
            .downcast::<PyDict>()
            .map_err(|_| PyTypeError::new_err("'NOT' value must be a dict"))?;
        return Ok(FilterExpression::Not(Box::new(pydict_to_filter(sub_dict)?)));
    }

    // Field comparison: { "field": ..., "op": ..., "value": ... }
    let field = dict
        .get_item("field")?
        .ok_or_else(|| {
            PyValueError::new_err("Filter dict must have 'field', 'op', 'value' or 'AND'/'OR'/'NOT'")
        })?
        .extract::<String>()?;
    // Reject injection-bearing field names at the untrusted boundary (fail-closed).
    if !FilterExpression::is_safe_field_name(&field) {
        return Err(PyValueError::new_err(format!(
            "Invalid filter field name '{field}': only letters, digits, '_' and '.' are allowed"
        )));
    }

    let op_str = dict
        .get_item("op")?
        .ok_or_else(|| PyValueError::new_err("Filter dict must have 'op'"))?
        .extract::<String>()?;

    let value_obj = dict
        .get_item("value")?
        .ok_or_else(|| PyValueError::new_err("Filter dict must have 'value'"))?;

    let op = str_to_compare_op(&op_str)?;
    let value = pyany_to_json_value(&value_obj)?;

    Ok(FilterExpression::Comparison { field, op, value })
}

// ---------------------------------------------------------------------------
// Python dict -> search parameters
// ---------------------------------------------------------------------------

/// Parsed search configuration from a Python dict.
pub struct SearchParams {
    pub limit: Option<usize>,
    pub filter: Option<FilterExpression>,
    pub threshold: Option<f64>,
    /// Offline team-pool JSONL path for the `scope="team:NAME"` shadow-merge
    /// read-path. `MemorusConfig` has no `[team]` section, so the path is
    /// supplied per-search here; `None` falls back to the
    /// `.ace/playbook.jsonl` convention (see `team::resolve_team_pool_path`).
    pub team_pool_path: Option<String>,
}

/// Parse a Python dict into search parameters (top_k, min_score, filter).
pub fn pydict_to_search_params(dict: &Bound<'_, PyDict>) -> PyResult<SearchParams> {
    let limit = match dict.get_item("top_k")? {
        Some(v) => Some(v.extract::<usize>()?),
        None => dict.get_item("limit")?.map(|v| v.extract::<usize>()).transpose()?,
    };

    let threshold = match dict.get_item("min_score")? {
        Some(v) => Some(v.extract::<f64>()?),
        None => dict.get_item("threshold")?.map(|v| v.extract::<f64>()).transpose()?,
    };

    let filter = match dict.get_item("filter")? {
        Some(v) => {
            let filter_dict = v
                .downcast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("'filter' must be a dict"))?;
            Some(pydict_to_filter(filter_dict)?)
        }
        None => None,
    };

    let team_pool_path = match dict.get_item("team_pool_path")? {
        Some(v) => Some(v.extract::<String>()?),
        None => None,
    };

    Ok(SearchParams {
        limit,
        filter,
        threshold,
        team_pool_path,
    })
}

// ---------------------------------------------------------------------------
// Python dict -> MemorusConfig
// ---------------------------------------------------------------------------

/// Parse a Python dict into a MemorusConfig, merging with defaults.
///
/// Supports top-level keys: "memory", "ace", "privacy", "integration", "daemon".
/// Each sub-dict maps to its corresponding config struct, and every nested
/// field (the 11 named sub-configs: vector_store / embedding / llm / history
/// under `memory`; reflector / curator / decay / retrieval / consolidate /
/// topics / verification under `ace`) deserializes through serde's default
/// handling for any omitted key.
///
/// The Python public contract also exposes a flat `ace_enabled` convenience
/// key; it is normalized here into `ace.enabled` so the serde round-trip below
/// stays the single source of truth for the config shape.
pub fn pydict_to_config(dict: &Bound<'_, PyDict>) -> PyResult<memorus_core::config::MemorusConfig> {
    // Serialize the dict to JSON, then deserialize into MemorusConfig.
    // This leverages serde's default handling for missing fields.
    let mut json_value = pyany_to_json_value(dict.as_any())?;
    normalize_config_aliases(&mut json_value);
    serde_json::from_value(json_value).map_err(|e| {
        PyValueError::new_err(format!("Invalid config dict: {e}"))
    })
}

/// Fold Python-contract convenience aliases into their canonical config path.
///
/// Currently maps the flat `ace_enabled` top-level key onto `ace.enabled`.
/// An explicit `ace.enabled` already present in the dict takes precedence and
/// the alias is dropped to avoid a contradictory double-source.
fn normalize_config_aliases(value: &mut serde_json::Value) {
    let serde_json::Value::Object(map) = value else {
        return;
    };
    if let Some(ace_enabled) = map.remove("ace_enabled") {
        let ace_entry = map
            .entry("ace".to_string())
            .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
        if let serde_json::Value::Object(ace_map) = ace_entry {
            ace_map.entry("enabled".to_string()).or_insert(ace_enabled);
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Convert the core `config::DecayConfig` into the ace `decay::DecayConfig`.
///
/// The canonical field mapping now lives in
/// [`memorus_ace::pipeline::decay_config_from_core`]; this thin wrapper simply
/// delegates so the two crates share a single drift-proof implementation.
/// Retained as a `pub(crate)` shim only because `async_memory.rs` still calls
/// it through this module — callers are migrating to the ace function directly.
pub(crate) fn core_decay_to_ace(
    core: &memorus_core::config::DecayConfig,
) -> memorus_ace::decay::DecayConfig {
    memorus_ace::pipeline::decay_config_from_core(core)
}

/// Filter a loaded bullet corpus down to a single Python scope.
///
/// Resolution order for a bullet's effective scope (most authoritative first):
/// 1. the typed `bullet.scope` field (now stamped by `add_with_options` on the
///    write path — the canonical carrier);
/// 2. the legacy `bullet.metadata[SCOPE_METADATA_KEY]` string written by
///    [`inject_scope_metadata`] for rows added before the field was wired;
/// 3. `"global"` for fully untagged legacy rows.
///
/// `"global"` therefore matches bullets explicitly tagged global AND untagged
/// legacy bullets, so the default scope behaves as a catch-all rather than
/// excluding pre-scope data.
pub(crate) fn filter_bullets_by_scope(
    bullets: Vec<BulletMetadata>,
    scope: &str,
) -> PyResult<Vec<BulletMetadata>> {
    // Validate + canonicalize the requested scope string up front.
    let canonical = scope_to_string(&parse_scope_string(scope)?);
    let is_global = canonical == "global";
    Ok(bullets
        .into_iter()
        .filter(|b| {
            // 1. Prefer the typed scope field when it is non-default OR the
            //    bullet carries no legacy metadata tag. A bullet whose field is
            //    Global but which has a non-global metadata tag is treated as a
            //    legacy row (field left at default), so fall through to (2).
            let field_scope = scope_to_string(&b.scope);
            let meta_scope = match b.metadata.get(SCOPE_METADATA_KEY) {
                Some(serde_json::Value::String(s)) => Some(s.as_str()),
                _ => None,
            };
            let effective = match (field_scope.as_str(), meta_scope) {
                // Field carries a real (non-global) scope: authoritative.
                (f, _) if f != "global" => f.to_string(),
                // Field is global but a legacy metadata tag exists: trust it.
                ("global", Some(m)) => m.to_string(),
                // Field is global, no tag: genuinely global (or untagged).
                _ => "global".to_string(),
            };
            if effective == canonical {
                true
            } else {
                // Untagged-and-global rows still match the default scope.
                is_global && effective == "global"
            }
        })
        .collect())
}

/// Convert a Scope enum to a Python-friendly string.
fn scope_to_string(scope: &Scope) -> String {
    match scope {
        Scope::Global => "global".to_string(),
        Scope::Project(name) => format!("project:{name}"),
        Scope::Team(name) => format!("team:{name}"),
    }
}

/// Parse a Python scope string ("global" / "project:NAME" / "team:NAME") into
/// the canonical `Scope` enum.
///
/// An empty or `"global"` string maps to `Scope::Global`. A bare prefix with
/// no name (e.g. `"project:"`) is rejected so callers cannot silently create
/// an unnamed project/team scope.
pub(crate) fn parse_scope_string(scope: &str) -> PyResult<Scope> {
    if scope.is_empty() || scope == "global" {
        return Ok(Scope::Global);
    }
    if let Some(name) = scope.strip_prefix("project:") {
        if name.is_empty() {
            return Err(PyValueError::new_err("scope 'project:' is missing a name"));
        }
        return Ok(Scope::Project(name.to_string()));
    }
    if let Some(name) = scope.strip_prefix("team:") {
        if name.is_empty() {
            return Err(PyValueError::new_err("scope 'team:' is missing a name"));
        }
        return Ok(Scope::Team(name.to_string()));
    }
    Err(PyValueError::new_err(format!(
        "Unknown scope: '{scope}'. Expected 'global', 'project:NAME', or 'team:NAME'"
    )))
}

/// Inject a scope string into an add()-bound metadata map.
///
/// The scope is validated via [`parse_scope_string`] then re-encoded to its
/// canonical string form under [`SCOPE_METADATA_KEY`], so storage and the
/// later export/status scope filters all read the same value. `"global"` is
/// still written explicitly to keep the metadata self-describing.
pub(crate) fn inject_scope_metadata(
    metadata: &mut HashMap<String, serde_json::Value>,
    scope: &str,
) -> PyResult<()> {
    let parsed = parse_scope_string(scope)?;
    metadata.insert(
        SCOPE_METADATA_KEY.to_string(),
        serde_json::Value::String(scope_to_string(&parsed)),
    );
    Ok(())
}

/// Build a `FilterExpression` selecting bullets in the given scope, with
/// union semantics for non-Global scopes.
///
/// Delegates to [`memorus_core::filter::scope_union_filter`] so a project /
/// team search also matches the Global pool (project ∪ global, team ∪ global),
/// matching the core add/search semantics and the Python generator behavior
/// (generator/engine.py:150-154). `Global` stays a single `Eq` on `"global"`.
///
/// The expression matches on the canonical `scope` field via its serde JSON
/// form (`"global"` for Global, `{"project":"NAME"}` / `{"team":"NAME"}`
/// otherwise — `Scope` is `rename_all = "lowercase"`), so it lines up with
/// `FilterExpression`'s `extract_field("scope")` path rather than the Python
/// `"project:NAME"` string form.
pub(crate) fn scope_to_filter(scope: &str) -> PyResult<FilterExpression> {
    let parsed = parse_scope_string(scope)?;
    Ok(memorus_core::filter::scope_union_filter(&parsed))
}

/// Convert a MemoryEvent to a string.
fn memory_event_to_str(event: &MemoryEvent) -> &'static str {
    match event {
        MemoryEvent::Add => "ADD",
        MemoryEvent::Update => "UPDATE",
        MemoryEvent::Delete => "DELETE",
        MemoryEvent::Noop => "NOOP",
    }
}

/// Convert a string to CompareOp.
fn str_to_compare_op(s: &str) -> PyResult<CompareOp> {
    match s {
        "eq" => Ok(CompareOp::Eq),
        "ne" => Ok(CompareOp::Ne),
        "gt" => Ok(CompareOp::Gt),
        "gte" => Ok(CompareOp::Gte),
        "lt" => Ok(CompareOp::Lt),
        "lte" => Ok(CompareOp::Lte),
        "in" => Ok(CompareOp::In),
        "nin" => Ok(CompareOp::Nin),
        "contains" => Ok(CompareOp::Contains),
        "icontains" => Ok(CompareOp::IContains),
        _ => Err(PyValueError::new_err(format!(
            "Unknown comparison operator: '{s}'. Valid operators: eq, ne, gt, gte, lt, lte, in, nin, contains, icontains"
        ))),
    }
}

/// Convert a Vec<String> to a Python list of strings.
fn vec_str_to_pylist<'py>(
    py: Python<'py>,
    items: &[String],
) -> PyResult<Bound<'py, PyList>> {
    PyList::new(py, items)
}

/// Convert a HashMap<String, serde_json::Value> to a Python dict.
fn json_map_to_pydict<'py>(
    py: Python<'py>,
    map: &HashMap<String, serde_json::Value>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (k, v) in map {
        dict.set_item(k, json_value_to_pyobject(py, v)?)?;
    }
    Ok(dict)
}

/// Convert a serde_json::Value to a PyObject.
fn json_value_to_pyobject(py: Python<'_>, value: &serde_json::Value) -> PyResult<PyObject> {
    match value {
        serde_json::Value::Null => Ok(py.None()),
        serde_json::Value::Bool(b) => Ok(PyBool::new(py, *b).to_owned().into_any().unbind()),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any().unbind())
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.into_any().unbind())
            } else {
                Ok(py.None())
            }
        }
        serde_json::Value::String(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        serde_json::Value::Array(arr) => {
            let items: Vec<PyObject> = arr
                .iter()
                .map(|v| json_value_to_pyobject(py, v))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, items)?.into_any().unbind())
        }
        serde_json::Value::Object(obj) => {
            let dict = PyDict::new(py);
            for (k, v) in obj {
                dict.set_item(k, json_value_to_pyobject(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

/// Convert a Python object to a serde_json::Value.
fn pyany_to_json_value(obj: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    // None / null
    if obj.is_instance_of::<PyNone>() || obj.is_none() {
        return Ok(serde_json::Value::Null);
    }

    // Bool must be checked before int (Python bool is a subclass of int)
    if let Ok(b) = obj.downcast::<PyBool>() {
        return Ok(serde_json::Value::Bool(b.is_true()));
    }

    // Integer
    if let Ok(i) = obj.downcast::<PyInt>() {
        let val: i64 = i.extract()?;
        return Ok(serde_json::Value::Number(val.into()));
    }

    // Float
    if let Ok(f) = obj.downcast::<PyFloat>() {
        let val: f64 = f.extract()?;
        return serde_json::Number::from_f64(val)
            .map(serde_json::Value::Number)
            .ok_or_else(|| PyValueError::new_err("Cannot convert float to JSON (NaN/Inf)"));
    }

    // String
    if let Ok(s) = obj.downcast::<PyString>() {
        return Ok(serde_json::Value::String(s.to_string()));
    }

    // List / tuple
    if let Ok(list) = obj.downcast::<PyList>() {
        let items: Vec<serde_json::Value> = list
            .iter()
            .map(|item| pyany_to_json_value(&item))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(serde_json::Value::Array(items));
    }

    // Dict
    if let Ok(dict) = obj.downcast::<PyDict>() {
        let mut map = serde_json::Map::new();
        for (key, value) in dict.iter() {
            let k: String = key.extract()?;
            let v = pyany_to_json_value(&value)?;
            map.insert(k, v);
        }
        return Ok(serde_json::Value::Object(map));
    }

    // Fallback: convert to string
    let s = obj.str()?.to_string();
    Ok(serde_json::Value::String(s))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use pyo3::prepare_freethreaded_python;

    #[test]
    fn test_scope_to_string() {
        assert_eq!(scope_to_string(&Scope::Global), "global");
        assert_eq!(
            scope_to_string(&Scope::Project("my-proj".to_string())),
            "project:my-proj"
        );
        assert_eq!(
            scope_to_string(&Scope::Team("my-team".to_string())),
            "team:my-team"
        );
    }

    #[test]
    fn test_parse_scope_string() {
        assert!(matches!(parse_scope_string("global").unwrap(), Scope::Global));
        assert!(matches!(parse_scope_string("").unwrap(), Scope::Global));
        assert!(matches!(
            parse_scope_string("project:p").unwrap(),
            Scope::Project(n) if n == "p"
        ));
        assert!(matches!(
            parse_scope_string("team:t").unwrap(),
            Scope::Team(n) if n == "t"
        ));
        assert!(parse_scope_string("project:").is_err());
        assert!(parse_scope_string("bogus").is_err());
    }

    #[test]
    fn test_inject_scope_metadata() {
        let mut meta = HashMap::new();
        inject_scope_metadata(&mut meta, "project:demo").unwrap();
        assert_eq!(
            meta[SCOPE_METADATA_KEY],
            serde_json::Value::String("project:demo".to_string())
        );
    }

    #[test]
    fn test_scope_to_filter() {
        // Project/Team now use union semantics: Or([Eq scope=X, Eq scope=global]).
        // The first arm carries the serde JSON object form, not "project:NAME".
        match scope_to_filter("project:demo").unwrap() {
            FilterExpression::Or(arms) => {
                assert_eq!(arms.len(), 2);
                match &arms[0] {
                    FilterExpression::Comparison { field, op, value } => {
                        assert_eq!(field, "scope");
                        assert_eq!(*op, CompareOp::Eq);
                        assert_eq!(*value, serde_json::json!({ "project": "demo" }));
                    }
                    _ => panic!("Expected Comparison arm[0]"),
                }
                match &arms[1] {
                    FilterExpression::Comparison { value, .. } => {
                        assert_eq!(*value, serde_json::Value::String("global".to_string()));
                    }
                    _ => panic!("Expected Comparison arm[1]"),
                }
            }
            _ => panic!("Expected Or for project scope"),
        }
        // Global stays a single Eq (no union with itself).
        match scope_to_filter("global").unwrap() {
            FilterExpression::Comparison { value, .. } => {
                assert_eq!(value, serde_json::Value::String("global".to_string()));
            }
            _ => panic!("Expected Comparison"),
        }
    }

    #[test]
    fn test_scope_to_filter_project_is_union() {
        // A team scope is also a union (team ∪ global).
        match scope_to_filter("team:alpha").unwrap() {
            FilterExpression::Or(arms) => {
                assert_eq!(arms.len(), 2);
                match &arms[0] {
                    FilterExpression::Comparison { value, .. } => {
                        assert_eq!(*value, serde_json::json!({ "team": "alpha" }));
                    }
                    _ => panic!("Expected Comparison arm[0]"),
                }
                match &arms[1] {
                    FilterExpression::Comparison { value, .. } => {
                        assert_eq!(*value, serde_json::Value::String("global".to_string()));
                    }
                    _ => panic!("Expected Comparison arm[1]"),
                }
            }
            _ => panic!("Expected Or for team scope"),
        }
    }

    #[test]
    fn test_filter_bullets_by_scope_reads_bullet_scope_field() {
        // A bullet whose typed scope field is Project("demo") (no legacy
        // metadata tag) must be selected by a project:demo filter and excluded
        // from project:other, proving the field — not just metadata — is read.
        let mut demo = BulletMetadata::new("demo content".to_string());
        demo.scope = Scope::Project("demo".to_string());
        let mut other = BulletMetadata::new("other content".to_string());
        other.scope = Scope::Project("other".to_string());
        let global = BulletMetadata::new("global content".to_string());

        let corpus = vec![demo.clone(), other.clone(), global.clone()];
        let kept = filter_bullets_by_scope(corpus, "project:demo").unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].content, "demo content");

        // Global filter sees the global bullet (and untagged-global rows).
        let corpus2 = vec![demo, other, global];
        let kept_global = filter_bullets_by_scope(corpus2, "global").unwrap();
        assert_eq!(kept_global.len(), 1);
        assert_eq!(kept_global[0].content, "global content");
    }

    #[test]
    fn test_filter_bullets_by_scope_falls_back_to_metadata() {
        // Legacy row: field left at default Global, scope only in metadata.
        let mut legacy = BulletMetadata::new("legacy demo".to_string());
        legacy.metadata.insert(
            SCOPE_METADATA_KEY.to_string(),
            serde_json::Value::String("project:demo".to_string()),
        );
        let kept = filter_bullets_by_scope(vec![legacy], "project:demo").unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].content, "legacy demo");
    }

    #[test]
    fn test_normalize_config_aliases_ace_enabled() {
        let mut v = serde_json::json!({ "ace_enabled": false });
        normalize_config_aliases(&mut v);
        assert_eq!(v, serde_json::json!({ "ace": { "enabled": false } }));

        // Explicit ace.enabled wins over the alias.
        let mut v2 = serde_json::json!({ "ace_enabled": false, "ace": { "enabled": true } });
        normalize_config_aliases(&mut v2);
        assert_eq!(v2["ace"]["enabled"], serde_json::Value::Bool(true));
    }

    #[test]
    fn test_memory_event_to_str() {
        assert_eq!(memory_event_to_str(&MemoryEvent::Add), "ADD");
        assert_eq!(memory_event_to_str(&MemoryEvent::Update), "UPDATE");
        assert_eq!(memory_event_to_str(&MemoryEvent::Delete), "DELETE");
        assert_eq!(memory_event_to_str(&MemoryEvent::Noop), "NOOP");
    }

    #[test]
    fn test_str_to_compare_op() {
        assert_eq!(str_to_compare_op("eq").unwrap(), CompareOp::Eq);
        assert_eq!(str_to_compare_op("ne").unwrap(), CompareOp::Ne);
        assert_eq!(str_to_compare_op("gt").unwrap(), CompareOp::Gt);
        assert_eq!(str_to_compare_op("gte").unwrap(), CompareOp::Gte);
        assert_eq!(str_to_compare_op("lt").unwrap(), CompareOp::Lt);
        assert_eq!(str_to_compare_op("lte").unwrap(), CompareOp::Lte);
        assert_eq!(str_to_compare_op("in").unwrap(), CompareOp::In);
        assert_eq!(str_to_compare_op("nin").unwrap(), CompareOp::Nin);
        assert_eq!(str_to_compare_op("contains").unwrap(), CompareOp::Contains);
        assert_eq!(str_to_compare_op("icontains").unwrap(), CompareOp::IContains);
        assert!(str_to_compare_op("invalid").is_err());
    }

    #[test]
    fn test_bullet_to_pydict() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            let bullet = BulletMetadata::new("test content".to_string());
            let dict = bullet_to_pydict(py, &bullet).unwrap();

            assert_eq!(
                dict.get_item("content").unwrap().unwrap().extract::<String>().unwrap(),
                "test content"
            );
            assert_eq!(
                dict.get_item("section").unwrap().unwrap().extract::<String>().unwrap(),
                "general"
            );
            assert_eq!(
                dict.get_item("scope").unwrap().unwrap().extract::<String>().unwrap(),
                "global"
            );
            assert_eq!(
                dict.get_item("instructivity_score").unwrap().unwrap().extract::<u8>().unwrap(),
                0
            );
            // tags should be an empty list
            let tags = dict.get_item("tags").unwrap().unwrap();
            let tags_list = tags.downcast::<PyList>().unwrap();
            assert_eq!(tags_list.len(), 0);
            // user_id should be None
            assert!(dict.get_item("user_id").unwrap().unwrap().is_none());
        });
    }

    #[test]
    fn test_search_result_to_pydict() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            let result = SearchResult {
                id: "test-id".to_string(),
                memory: "test memory".to_string(),
                score: 0.95,
                metadata: HashMap::new(),
                verified_status: None,
                trust_score: None,
                dropped_stale_count: 0,
            };
            let dict = search_result_to_pydict(py, &result).unwrap();

            assert_eq!(
                dict.get_item("id").unwrap().unwrap().extract::<String>().unwrap(),
                "test-id"
            );
            let score: f64 = dict.get_item("score").unwrap().unwrap().extract().unwrap();
            assert!((score - 0.95).abs() < f64::EPSILON);
        });
    }

    #[test]
    fn test_pydict_to_filter_comparison() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            let dict = PyDict::new(py);
            dict.set_item("field", "tags").unwrap();
            dict.set_item("op", "contains").unwrap();
            dict.set_item("value", "rust").unwrap();

            let filter = pydict_to_filter(&dict).unwrap();
            match filter {
                FilterExpression::Comparison { field, op, value } => {
                    assert_eq!(field, "tags");
                    assert_eq!(op, CompareOp::Contains);
                    assert_eq!(value, serde_json::Value::String("rust".to_string()));
                }
                _ => panic!("Expected Comparison"),
            }
        });
    }

    #[test]
    fn test_pydict_to_filter_and() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            let f1 = PyDict::new(py);
            f1.set_item("field", "tags").unwrap();
            f1.set_item("op", "contains").unwrap();
            f1.set_item("value", "rust").unwrap();

            let f2 = PyDict::new(py);
            f2.set_item("field", "user_id").unwrap();
            f2.set_item("op", "eq").unwrap();
            f2.set_item("value", "dev-1").unwrap();

            let and_list = PyList::new(py, vec![f1, f2]).unwrap();
            let dict = PyDict::new(py);
            dict.set_item("AND", and_list).unwrap();

            let filter = pydict_to_filter(&dict).unwrap();
            match filter {
                FilterExpression::And(filters) => {
                    assert_eq!(filters.len(), 2);
                }
                _ => panic!("Expected And"),
            }
        });
    }

    #[test]
    fn test_pydict_to_filter_not() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            let inner = PyDict::new(py);
            inner.set_item("field", "user_id").unwrap();
            inner.set_item("op", "eq").unwrap();
            inner.set_item("value", "banned").unwrap();

            let dict = PyDict::new(py);
            dict.set_item("NOT", inner).unwrap();

            let filter = pydict_to_filter(&dict).unwrap();
            match filter {
                FilterExpression::Not(inner_filter) => {
                    assert!(matches!(*inner_filter, FilterExpression::Comparison { .. }));
                }
                _ => panic!("Expected Not"),
            }
        });
    }

    #[test]
    fn test_pydict_to_filter_invalid_op() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            let dict = PyDict::new(py);
            dict.set_item("field", "tags").unwrap();
            dict.set_item("op", "invalid_op").unwrap();
            dict.set_item("value", "rust").unwrap();

            let result = pydict_to_filter(&dict);
            assert!(result.is_err());
        });
    }

    #[test]
    fn test_pydict_to_filter_missing_field() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            let dict = PyDict::new(py);
            dict.set_item("op", "eq").unwrap();
            dict.set_item("value", "rust").unwrap();

            let result = pydict_to_filter(&dict);
            assert!(result.is_err());
        });
    }

    #[test]
    fn test_pydict_to_metadata() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            // None returns None
            assert!(pydict_to_metadata(None).unwrap().is_none());

            // Dict with mixed types
            let dict = PyDict::new(py);
            dict.set_item("key1", "value1").unwrap();
            dict.set_item("key2", 42).unwrap();
            dict.set_item("key3", true).unwrap();

            let result = pydict_to_metadata(Some(&dict)).unwrap().unwrap();
            assert_eq!(result["key1"], serde_json::Value::String("value1".to_string()));
            assert_eq!(result["key2"], serde_json::json!(42));
            assert_eq!(result["key3"], serde_json::Value::Bool(true));
        });
    }

    #[test]
    fn test_pydict_to_search_params() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            let dict = PyDict::new(py);
            dict.set_item("top_k", 5).unwrap();
            dict.set_item("min_score", 0.1).unwrap();

            let params = pydict_to_search_params(&dict).unwrap();
            assert_eq!(params.limit, Some(5));
            assert!((params.threshold.unwrap() - 0.1).abs() < f64::EPSILON);
            assert!(params.filter.is_none());
        });
    }

    #[test]
    fn test_pydict_to_search_params_with_filter() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            let filter_dict = PyDict::new(py);
            filter_dict.set_item("field", "tags").unwrap();
            filter_dict.set_item("op", "contains").unwrap();
            filter_dict.set_item("value", "rust").unwrap();

            let dict = PyDict::new(py);
            dict.set_item("top_k", 10).unwrap();
            dict.set_item("filter", filter_dict).unwrap();

            let params = pydict_to_search_params(&dict).unwrap();
            assert_eq!(params.limit, Some(10));
            assert!(params.filter.is_some());
        });
    }

    #[test]
    fn test_history_entry_to_pydict() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            let entry = HistoryEntry {
                id: "h1".to_string(),
                memory_id: "m1".to_string(),
                old_memory: None,
                new_memory: Some("new content".to_string()),
                event: MemoryEvent::Add,
                created_at: Utc::now(),
            };
            let dict = history_entry_to_pydict(py, &entry).unwrap();

            assert_eq!(
                dict.get_item("id").unwrap().unwrap().extract::<String>().unwrap(),
                "h1"
            );
            assert_eq!(
                dict.get_item("event").unwrap().unwrap().extract::<String>().unwrap(),
                "ADD"
            );
            assert!(dict.get_item("old_memory").unwrap().unwrap().is_none());
            assert_eq!(
                dict.get_item("new_memory").unwrap().unwrap().extract::<String>().unwrap(),
                "new content"
            );
        });
    }

    #[test]
    fn test_add_result_to_pydict() {
        prepare_freethreaded_python();
        Python::with_gil(|py| {
            let result = AddResult {
                results: vec![AddResultItem {
                    id: "id-1".to_string(),
                    memory: "some memory".to_string(),
                    event: MemoryEvent::Add,
                }],
            };
            let dict = add_result_to_pydict(py, &result).unwrap();

            let results_list = dict
                .get_item("results")
                .unwrap()
                .unwrap()
                .downcast_into::<PyList>()
                .unwrap();
            assert_eq!(results_list.len(), 1);

            let item = results_list.get_item(0).unwrap();
            let item_dict = item.downcast::<PyDict>().unwrap();
            assert_eq!(
                item_dict.get_item("id").unwrap().unwrap().extract::<String>().unwrap(),
                "id-1"
            );
        });
    }
}
