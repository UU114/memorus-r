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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::last_error_message;
    use std::ffi::CStr;

    #[test]
    fn test_catch_panic_success() {
        let result = catch_panic(|| 42);
        assert_eq!(result, Some(42));
    }

    #[test]
    fn test_catch_panic_with_str_panic() {
        let result: Option<i32> = catch_panic(|| {
            panic!("something went wrong");
        });
        assert!(result.is_none());

        let ptr = last_error_message();
        assert!(!ptr.is_null());
        let msg = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap();
        assert!(msg.contains("panic:"));
        assert!(msg.contains("something went wrong"));
    }

    #[test]
    fn test_catch_panic_with_string_panic() {
        let result: Option<i32> = catch_panic(|| {
            panic!("{}", format!("formatted error {}", 123));
        });
        assert!(result.is_none());

        let ptr = last_error_message();
        assert!(!ptr.is_null());
        let msg = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap();
        assert!(msg.contains("formatted error 123"));
    }

    #[test]
    fn test_catch_panic_with_non_string_panic() {
        let result: Option<i32> = catch_panic(|| {
            std::panic::panic_any(42i32);
        });
        assert!(result.is_none());

        let ptr = last_error_message();
        assert!(!ptr.is_null());
        let msg = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap();
        assert!(msg.contains("unknown panic"));
    }

    #[test]
    fn test_catch_panic_returns_complex_type() {
        let result = catch_panic(|| vec![1, 2, 3]);
        assert_eq!(result, Some(vec![1, 2, 3]));
    }
}
