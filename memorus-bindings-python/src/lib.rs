//! memorus-bindings-python: PyO3 Python bindings for the Memorus memory engine.

use pyo3::prelude::*;

mod async_memory;
pub mod conversions;
mod memory;
mod team;

/// Python module `memorus_r` — exposes Memory and AsyncMemory classes.
#[pymodule]
fn memorus_r(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<memory::Memory>()?;
    m.add_class::<async_memory::AsyncMemory>()?;
    Ok(())
}
