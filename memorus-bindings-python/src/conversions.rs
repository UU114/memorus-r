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
use memorus_core::memory::{
    AddResult, AddResultItem, HistoryEntry, MemoryEvent, SearchResult,
};
use memorus_core::models::{BulletMetadata, Scope};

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

    Ok(SearchParams {
        limit,
        filter,
        threshold,
    })
}

// ---------------------------------------------------------------------------
// Python dict -> MemorusConfig
// ---------------------------------------------------------------------------

/// Parse a Python dict into a MemorusConfig, merging with defaults.
///
/// Supports top-level keys: "memory", "ace", "privacy", "integration", "daemon".
/// Each sub-dict maps to its corresponding config struct.
pub fn pydict_to_config(dict: &Bound<'_, PyDict>) -> PyResult<memorus_core::config::MemorusConfig> {
    // Serialize the dict to JSON, then deserialize into MemorusConfig.
    // This leverages serde's default handling for missing fields.
    let json_value = pyany_to_json_value(dict.as_any())?;
    serde_json::from_value(json_value).map_err(|e| {
        PyValueError::new_err(format!("Invalid config dict: {e}"))
    })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Convert a Scope enum to a Python-friendly string.
fn scope_to_string(scope: &Scope) -> String {
    match scope {
        Scope::Global => "global".to_string(),
        Scope::Project(name) => format!("project:{name}"),
        Scope::Team(name) => format!("team:{name}"),
    }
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
