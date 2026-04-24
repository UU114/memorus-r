//! Synchronous Memory wrapper: bridges Rust async API to Python via block_on.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use memorus_core::config::MemorusConfig;
use memorus_core::memory::Memory as RustMemory;

use crate::conversions;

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
        let inner = RustMemory::new(memorus_config)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to create Memory: {e}")))?;
        Ok(Self { inner })
    }

    /// Add content to the memory store.
    ///
    /// Args:
    ///     content: The text content to store.
    ///     metadata: Optional dict of metadata key-value pairs.
    ///
    /// Returns:
    ///     A dict with 'results' list containing added memory items.
    #[pyo3(signature = (content, metadata=None))]
    fn add<'py>(
        &self,
        py: Python<'py>,
        content: &str,
        metadata: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let meta = conversions::pydict_to_metadata(metadata)?;
        let result = self
            .inner
            .add(content, None, None, None, meta, false)
            .map_err(|e| PyRuntimeError::new_err(format!("add failed: {e}")))?;
        conversions::add_result_to_pydict(py, &result)
    }

    /// Semantic search across stored memories.
    ///
    /// Args:
    ///     query: The search query string.
    ///     config: Optional dict with search params (top_k, min_score, filter, etc.).
    ///
    /// Returns:
    ///     A list of dicts, each containing 'id', 'memory', 'score', 'metadata'.
    #[pyo3(signature = (query, config=None))]
    fn search<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        config: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<PyObject> {
        let (limit, filter, threshold) = match config {
            Some(dict) => {
                let params = conversions::pydict_to_search_params(dict)?;
                (params.limit, params.filter, params.threshold)
            }
            None => (None, None, None),
        };
        let results = self
            .inner
            .search(query, limit, filter, threshold, None)
            .map_err(|e| PyRuntimeError::new_err(format!("search failed: {e}")))?;
        Ok(conversions::search_results_to_pylist(py, &results)?.into_any().unbind())
    }

    /// Retrieve all memories.
    ///
    /// Returns:
    ///     A list of dicts, each representing a BulletMetadata.
    #[pyo3(signature = ())]
    fn get_all<'py>(&self, py: Python<'py>) -> PyResult<PyObject> {
        let results = self
            .inner
            .get_all(None, None, None, None)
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
    #[pyo3(signature = ())]
    fn delete_all(&self) -> PyResult<()> {
        self.inner
            .delete_all(None, None, None)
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
}
