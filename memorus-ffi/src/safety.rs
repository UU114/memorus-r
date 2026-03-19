//! Panic-catching wrapper to prevent unwinding across the FFI boundary.

use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::error::set_last_error;

/// Execute `f` inside `catch_unwind`. If a panic occurs, the panic message
/// is stored as the last error and `None` is returned.
pub fn catch_panic<F, T>(f: F) -> Option<T>
where
    F: FnOnce() -> T,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(val) => Some(val),
        Err(e) => {
            let msg = if let Some(s) = e.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = e.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown panic".to_string()
            };
            set_last_error(format!("panic: {msg}"));
            None
        }
    }
}
