//! AsyncMemory: async Python wrapper bridging tokio futures to Python asyncio.
//!
//! Uses `asyncio.Future` + `call_soon_threadsafe` to bridge tokio tasks
//! to Python's event loop without requiring external pyo3-async crates.

use std::sync::Arc;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use tokio::runtime::Runtime;

use memorus_core::config::MemorusConfig;
use memorus_core::memory::AsyncMemory as RustAsyncMemory;

use crate::conversions;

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
    ///     config_path: Optional path to a TOML/YAML config file.
    #[new]
    #[pyo3(signature = (config_path=None))]
    fn new(config_path: Option<String>) -> PyResult<Self> {
        let config = match config_path {
            Some(ref path) => MemorusConfig::from_file(path).map_err(|e| {
                PyRuntimeError::new_err(format!("Failed to load config: {e}"))
            })?,
            None => MemorusConfig::default(),
        };
        let rt = Runtime::new()
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to create runtime: {e}")))?;
        let inner = rt
            .block_on(RustAsyncMemory::new(config))
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to create AsyncMemory: {e}")))?;
        Ok(Self {
            inner: Arc::new(inner),
            rt: Arc::new(rt),
        })
    }

    /// Add content to the memory store (async).
    #[pyo3(signature = (content, metadata=None))]
    fn add(
        &self,
        py: Python<'_>,
        content: String,
        metadata: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyObject> {
        let meta = conversions::pydict_to_metadata(metadata)?;
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let result = inner
                .add(&content, None, None, None, meta, false)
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
    #[pyo3(signature = (query, config=None))]
    fn search(
        &self,
        py: Python<'_>,
        query: String,
        config: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyObject> {
        let (limit, filter, threshold) = match config {
            Some(dict) => {
                let params = conversions::pydict_to_search_params(dict)?;
                (params.limit, params.filter, params.threshold)
            }
            None => (None, None, None),
        };
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let results = inner
                .search(&query, limit, filter, threshold, None)
                .await
                .map_err(|e| PyRuntimeError::new_err(format!("search failed: {e}")))?;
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
    #[pyo3(signature = ())]
    fn get_all(&self, py: Python<'_>) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            let results = inner
                .get_all(None, None, None, None)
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
    #[pyo3(signature = ())]
    fn delete_all(&self, py: Python<'_>) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        future_into_py(py, &self.rt, async move {
            inner
                .delete_all(None, None, None)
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
}
