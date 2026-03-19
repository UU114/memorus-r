//! Thread-local last-error storage for FFI consumers.

use std::cell::RefCell;
use std::ffi::{c_char, CString};

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

/// Store an error message for later retrieval via `memorus_last_error`.
pub fn set_last_error(msg: impl Into<String>) {
    let msg = msg.into();
    // CString::new can fail if the string contains interior NULs;
    // in that case fall back to a truncated version.
    let cstr = CString::new(msg.clone())
        .unwrap_or_else(|_| CString::new(msg.replace('\0', "")).unwrap_or_default());
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = Some(cstr);
    });
}

/// Return a pointer to the last error message, or null if none.
/// The pointer is valid until the next FFI call on the same thread.
pub fn last_error_message() -> *const c_char {
    LAST_ERROR.with(|cell| {
        let borrow = cell.borrow();
        match borrow.as_ref() {
            Some(cstr) => cstr.as_ptr(),
            None => std::ptr::null(),
        }
    })
}
