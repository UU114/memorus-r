#![allow(unsafe_code)]

//! memorus-ffi: C FFI bindings for the Memorus AI memory engine.
//!
//! Exposes an opaque `MemorusHandle` and a set of `extern "C"` functions
//! that can be called from Go, Swift, C++, or any language with C FFI support.

pub mod error;
pub mod safety;
pub mod types;

use std::ffi::{CStr, CString, c_char};
use std::ptr;

use memorus_core::config::MemorusConfig;
use memorus_core::memory::Memory;

use crate::error::{last_error_message, set_last_error};
use crate::safety::catch_panic;
use crate::types::*;

// ---------------------------------------------------------------------------
// Opaque handle
// ---------------------------------------------------------------------------

/// Opaque handle wrapping a synchronous `Memory` instance.
/// Created via `memorus_new` / `memorus_new_with_config`, freed via `memorus_free`.
pub struct MemorusHandle {
    memory: Memory,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Convert a nullable `*const c_char` to `Option<&str>`.
///
/// # Safety
/// Caller must guarantee the pointer is either null or points to a valid
/// NUL-terminated C string.
unsafe fn ptr_to_opt_str<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(p) }.to_str().ok()
    }
}

/// Convert a `&str` into a heap-allocated `*mut c_char`.
/// Caller is responsible for freeing via `memorus_free_string`.
fn str_to_c(s: &str) -> *mut c_char {
    CString::new(s)
        .unwrap_or_default()
        .into_raw()
}

/// Map a `memorus_core::error::MemoryError` to `MemorusErrorCode` and store
/// the error message in thread-local storage.
fn map_error(e: &memorus_core::error::MemoryError) -> MemorusErrorCode {
    set_last_error(e.to_string());
    match e {
        memorus_core::error::MemoryError::NotFound { .. } => MemorusErrorCode::NotFound,
        memorus_core::error::MemoryError::StorageError { .. } => MemorusErrorCode::Storage,
        memorus_core::error::MemoryError::ConfigError { .. } => MemorusErrorCode::Config,
        memorus_core::error::MemoryError::IoError { .. } => MemorusErrorCode::Storage,
        _ => MemorusErrorCode::Storage,
    }
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

/// Create a new Memorus instance with default configuration.
///
/// Returns a heap-allocated handle on success, or null on failure.
/// On failure the error is retrievable via `memorus_last_error`.
/// The caller must eventually free the handle with `memorus_free`.
#[unsafe(export_name = "memorus_new")]
pub extern "C" fn memorus_new() -> *mut MemorusHandle {
    catch_panic(|| {
        match Memory::new(MemorusConfig::default()) {
            Ok(memory) => Box::into_raw(Box::new(MemorusHandle { memory })),
            Err(e) => {
                set_last_error(e.to_string());
                ptr::null_mut()
            }
        }
    })
    .unwrap_or(ptr::null_mut())
}

/// Create a new Memorus instance from a TOML/YAML config file.
///
/// `config_path` must be a valid NUL-terminated file path.
/// Returns null on failure; check `memorus_last_error`.
///
/// # Safety
/// `config_path` must point to a valid NUL-terminated C string.
#[unsafe(export_name = "memorus_new_with_config")]
pub unsafe extern "C" fn memorus_new_with_config(
    config_path: *const c_char,
) -> *mut MemorusHandle {
    catch_panic(|| {
        if config_path.is_null() {
            set_last_error("config_path is null");
            return ptr::null_mut();
        }
        let path_str = match unsafe { CStr::from_ptr(config_path) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 in config_path: {e}"));
                return ptr::null_mut();
            }
        };
        let config = match MemorusConfig::from_file(path_str) {
            Ok(c) => c,
            Err(e) => {
                set_last_error(e.to_string());
                return ptr::null_mut();
            }
        };
        match Memory::new(config) {
            Ok(memory) => Box::into_raw(Box::new(MemorusHandle { memory })),
            Err(e) => {
                set_last_error(e.to_string());
                ptr::null_mut()
            }
        }
    })
    .unwrap_or(ptr::null_mut())
}

/// Free a Memorus handle previously obtained from `memorus_new` or
/// `memorus_new_with_config`. Passing null is a safe no-op.
///
/// # Safety
/// `handle` must be either null or a valid pointer returned by `memorus_new`
/// / `memorus_new_with_config` that has not yet been freed.
#[unsafe(export_name = "memorus_free")]
pub unsafe extern "C" fn memorus_free(handle: *mut MemorusHandle) {
    catch_panic(|| {
        if !handle.is_null() {
            drop(unsafe { Box::from_raw(handle) });
        }
    });
}

// ---------------------------------------------------------------------------
// CRUD
// ---------------------------------------------------------------------------

/// Add a memory entry.
///
/// `content` is the text to memorise. `options` may be null for defaults.
/// On success the returned `MemorusResult` has `error_code == Ok` and `id`
/// pointing to the first extracted memory id. Caller must free `id` and
/// `error_message` via `memorus_free_string`.
///
/// # Safety
/// - `handle` must be a valid, non-null `MemorusHandle` pointer.
/// - `content` must point to a valid NUL-terminated C string.
/// - `options` may be null; if non-null it must point to a valid `MemorusAddOptions`.
#[unsafe(export_name = "memorus_add")]
pub unsafe extern "C" fn memorus_add(
    handle: *mut MemorusHandle,
    content: *const c_char,
    options: *const MemorusAddOptions,
) -> MemorusResult {
    let fail = |code: MemorusErrorCode, msg: &str| -> MemorusResult {
        set_last_error(msg);
        MemorusResult {
            error_code: code,
            id: ptr::null_mut(),
            error_message: str_to_c(msg),
        }
    };

    catch_panic(|| {
        if handle.is_null() {
            return fail(MemorusErrorCode::NullPointer, "handle is null");
        }
        if content.is_null() {
            return fail(MemorusErrorCode::NullPointer, "content is null");
        }

        let handle_ref = unsafe { &*handle };
        let content_str = match unsafe { CStr::from_ptr(content) }.to_str() {
            Ok(s) => s,
            Err(e) => return fail(MemorusErrorCode::Utf8, &format!("invalid UTF-8 in content: {e}")),
        };

        let (user_id, agent_id, infer) = if options.is_null() {
            (None, None, false)
        } else {
            let opts = unsafe { &*options };
            unsafe {
                (
                    ptr_to_opt_str(opts.user_id),
                    ptr_to_opt_str(opts.agent_id),
                    opts.infer,
                )
            }
        };

        match handle_ref
            .memory
            .add(content_str, user_id, agent_id, None, None, infer)
        {
            Ok(result) => {
                let first_id = result
                    .results
                    .first()
                    .map(|r| r.id.as_str())
                    .unwrap_or("");
                MemorusResult {
                    error_code: MemorusErrorCode::Ok,
                    id: str_to_c(first_id),
                    error_message: ptr::null_mut(),
                }
            }
            Err(e) => {
                let code = map_error(&e);
                MemorusResult {
                    error_code: code,
                    id: ptr::null_mut(),
                    error_message: str_to_c(&e.to_string()),
                }
            }
        }
    })
    .unwrap_or_else(|| MemorusResult {
        error_code: MemorusErrorCode::Runtime,
        id: ptr::null_mut(),
        error_message: str_to_c("panic in memorus_add"),
    })
}

/// Search for memories matching `query`.
///
/// Returns a heap-allocated `MemorusSearchResults`. Caller must free via
/// `memorus_free_search_results`. Returns null on error.
///
/// # Safety
/// - `handle` must be a valid, non-null `MemorusHandle` pointer.
/// - `query` must point to a valid NUL-terminated C string.
#[unsafe(export_name = "memorus_search")]
pub unsafe extern "C" fn memorus_search(
    handle: *mut MemorusHandle,
    query: *const c_char,
    limit: u32,
    threshold: f64,
) -> *mut MemorusSearchResults {
    catch_panic(|| {
        if handle.is_null() || query.is_null() {
            set_last_error("handle or query is null");
            return ptr::null_mut();
        }

        let handle_ref = unsafe { &*handle };
        let query_str = match unsafe { CStr::from_ptr(query) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 in query: {e}"));
                return ptr::null_mut();
            }
        };

        let limit_opt = if limit == 0 { None } else { Some(limit as usize) };
        let threshold_opt = if threshold <= 0.0 {
            None
        } else {
            Some(threshold)
        };

        match handle_ref
            .memory
            .search(query_str, limit_opt, None, threshold_opt, None)
        {
            Ok(results) => {
                let count = results.len() as u32;
                // Collect into a boxed slice so the allocation's capacity equals its
                // length. `memorus_free_search_results` reconstructs the Vec with
                // capacity == length == count; a plain `Vec` from `.collect()` may
                // over-allocate (capacity > length), which would make the allocator
                // free a smaller block than was reserved — heap corruption. The boxed
                // slice guarantees capacity == length, keeping the free path sound.
                let items: Box<[MemorusSearchItem]> = results
                    .iter()
                    .map(|r| MemorusSearchItem {
                        id: str_to_c(&r.id),
                        content: str_to_c(&r.memory),
                        score: r.score,
                    })
                    .collect();
                let items_ptr = Box::into_raw(items) as *mut MemorusSearchItem;
                Box::into_raw(Box::new(MemorusSearchResults {
                    items: items_ptr,
                    count,
                }))
            }
            Err(e) => {
                set_last_error(e.to_string());
                ptr::null_mut()
            }
        }
    })
    .unwrap_or(ptr::null_mut())
}

/// Retrieve a single memory by id.
///
/// Returns a heap-allocated `MemorusBullet`. Caller must free via
/// `memorus_free_bullet`. Returns null if not found or on error.
///
/// # Safety
/// - `handle` must be a valid, non-null `MemorusHandle` pointer.
/// - `id` must point to a valid NUL-terminated C string.
#[unsafe(export_name = "memorus_get")]
pub unsafe extern "C" fn memorus_get(
    handle: *mut MemorusHandle,
    id: *const c_char,
) -> *mut MemorusBullet {
    catch_panic(|| {
        if handle.is_null() || id.is_null() {
            set_last_error("handle or id is null");
            return ptr::null_mut();
        }

        let handle_ref = unsafe { &*handle };
        let id_str = match unsafe { CStr::from_ptr(id) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 in id: {e}"));
                return ptr::null_mut();
            }
        };

        match handle_ref.memory.get(id_str) {
            Ok(bullet) => {
                let cat_str = format!("{:?}", bullet.memory_category).to_lowercase();
                Box::into_raw(Box::new(MemorusBullet {
                    id: str_to_c(&bullet.id.to_string()),
                    content: str_to_c(&bullet.content),
                    memory_category: str_to_c(&cat_str),
                    created_at: bullet.created_at.timestamp(),
                    updated_at: bullet.updated_at.timestamp(),
                }))
            },
            Err(e) => {
                set_last_error(e.to_string());
                ptr::null_mut()
            }
        }
    })
    .unwrap_or(ptr::null_mut())
}

/// Delete a memory by id.
///
/// Returns `MemorusErrorCode::Ok` on success.
///
/// # Safety
/// - `handle` must be a valid, non-null `MemorusHandle` pointer.
/// - `id` must point to a valid NUL-terminated C string.
#[unsafe(export_name = "memorus_delete")]
pub unsafe extern "C" fn memorus_delete(
    handle: *mut MemorusHandle,
    id: *const c_char,
) -> MemorusErrorCode {
    catch_panic(|| {
        if handle.is_null() || id.is_null() {
            set_last_error("handle or id is null");
            return MemorusErrorCode::NullPointer;
        }

        let handle_ref = unsafe { &*handle };
        let id_str = match unsafe { CStr::from_ptr(id) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 in id: {e}"));
                return MemorusErrorCode::Utf8;
            }
        };

        match handle_ref.memory.delete(id_str) {
            Ok(()) => MemorusErrorCode::Ok,
            Err(e) => map_error(&e),
        }
    })
    .unwrap_or(MemorusErrorCode::Runtime)
}

/// Update the content of a memory by id.
///
/// Returns `MemorusErrorCode::Ok` on success.
///
/// # Safety
/// - `handle` must be a valid, non-null `MemorusHandle` pointer.
/// - `id` must point to a valid NUL-terminated C string.
/// - `content` must point to a valid NUL-terminated C string.
#[unsafe(export_name = "memorus_update")]
pub unsafe extern "C" fn memorus_update(
    handle: *mut MemorusHandle,
    id: *const c_char,
    content: *const c_char,
) -> MemorusErrorCode {
    catch_panic(|| {
        if handle.is_null() || id.is_null() || content.is_null() {
            set_last_error("handle, id, or content is null");
            return MemorusErrorCode::NullPointer;
        }

        let handle_ref = unsafe { &*handle };
        let id_str = match unsafe { CStr::from_ptr(id) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 in id: {e}"));
                return MemorusErrorCode::Utf8;
            }
        };
        let content_str = match unsafe { CStr::from_ptr(content) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 in content: {e}"));
                return MemorusErrorCode::Utf8;
            }
        };

        match handle_ref.memory.update(id_str, content_str) {
            Ok(_) => MemorusErrorCode::Ok,
            Err(e) => map_error(&e),
        }
    })
    .unwrap_or(MemorusErrorCode::Runtime)
}

/// Return the number of stored memories (approximate).
///
/// Returns 0 on error. Currently delegates to `get_all` with no filters.
///
/// # Safety
/// `handle` must be a valid, non-null `MemorusHandle` pointer.
#[unsafe(export_name = "memorus_count")]
pub unsafe extern "C" fn memorus_count(handle: *mut MemorusHandle) -> u32 {
    catch_panic(|| {
        if handle.is_null() {
            set_last_error("handle is null");
            return 0;
        }

        let handle_ref = unsafe { &*handle };
        match handle_ref.memory.get_all(None, None, None, None) {
            Ok(all) => all.len() as u32,
            Err(e) => {
                set_last_error(e.to_string());
                0
            }
        }
    })
    .unwrap_or(0)
}

/// Reset the entire memory store, deleting all entries.
///
/// Returns `MemorusErrorCode::Ok` on success.
///
/// # Safety
/// `handle` must be a valid, non-null `MemorusHandle` pointer.
#[unsafe(export_name = "memorus_reset")]
pub unsafe extern "C" fn memorus_reset(handle: *mut MemorusHandle) -> MemorusErrorCode {
    catch_panic(|| {
        if handle.is_null() {
            set_last_error("handle is null");
            return MemorusErrorCode::NullPointer;
        }

        let handle_ref = unsafe { &*handle };
        match handle_ref.memory.reset() {
            Ok(()) => MemorusErrorCode::Ok,
            Err(e) => map_error(&e),
        }
    })
    .unwrap_or(MemorusErrorCode::Runtime)
}

// ---------------------------------------------------------------------------
// Error retrieval
// ---------------------------------------------------------------------------

/// Return a pointer to the last error message on this thread, or null if none.
///
/// The returned pointer is valid until the next FFI call on the same thread.
/// Do **not** free this pointer; it is owned by the library.
#[unsafe(export_name = "memorus_last_error")]
pub extern "C" fn memorus_last_error() -> *const c_char {
    // No catch_panic here: this function itself must never fail.
    last_error_message()
}

// ---------------------------------------------------------------------------
// Deallocation
// ---------------------------------------------------------------------------

/// Free a C string previously returned by a `memorus_*` function.
/// Passing null is a safe no-op.
///
/// # Safety
/// `s` must be either null or a pointer previously returned by a
/// `memorus_*` function that allocates strings.
#[unsafe(export_name = "memorus_free_string")]
pub unsafe extern "C" fn memorus_free_string(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}

/// Free search results previously returned by `memorus_search`.
/// Passing null is a safe no-op.
///
/// # Safety
/// `results` must be either null or a valid pointer returned by `memorus_search`
/// that has not yet been freed.
#[unsafe(export_name = "memorus_free_search_results")]
pub unsafe extern "C" fn memorus_free_search_results(results: *mut MemorusSearchResults) {
    catch_panic(|| {
        if results.is_null() {
            return;
        }
        let results = unsafe { Box::from_raw(results) };
        if !results.items.is_null() && results.count > 0 {
            // Sound only because `memorus_search` allocates the items via
            // `Box<[_]>` (capacity == length == count). Reconstructing the Vec
            // with capacity == length frees exactly the block that was reserved.
            let items = unsafe {
                Vec::from_raw_parts(results.items, results.count as usize, results.count as usize)
            };
            for item in items {
                if !item.id.is_null() {
                    drop(unsafe { CString::from_raw(item.id) });
                }
                if !item.content.is_null() {
                    drop(unsafe { CString::from_raw(item.content) });
                }
            }
        }
    });
}

/// Free a bullet previously returned by `memorus_get`.
/// Passing null is a safe no-op.
///
/// # Safety
/// `bullet` must be either null or a valid pointer returned by `memorus_get`
/// that has not yet been freed.
#[unsafe(export_name = "memorus_free_bullet")]
pub unsafe extern "C" fn memorus_free_bullet(bullet: *mut MemorusBullet) {
    catch_panic(|| {
        if bullet.is_null() {
            return;
        }
        let bullet = unsafe { Box::from_raw(bullet) };
        if !bullet.id.is_null() {
            drop(unsafe { CString::from_raw(bullet.id) });
        }
        if !bullet.content.is_null() {
            drop(unsafe { CString::from_raw(bullet.content) });
        }
        if !bullet.memory_category.is_null() {
            drop(unsafe { CString::from_raw(bullet.memory_category) });
        }
    });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_and_free() {
        let handle = memorus_new();
        assert!(!handle.is_null());
        unsafe { memorus_free(handle) };
    }

    #[test]
    fn test_free_null_is_safe() {
        unsafe { memorus_free(ptr::null_mut()) };
    }

    #[test]
    fn test_free_string_null() {
        unsafe { memorus_free_string(ptr::null_mut()) };
    }

    #[test]
    fn test_free_search_results_null() {
        unsafe { memorus_free_search_results(ptr::null_mut()) };
    }

    #[test]
    fn test_free_bullet_null() {
        unsafe { memorus_free_bullet(ptr::null_mut()) };
    }

    #[test]
    fn test_last_error_initial() {
        let err = memorus_last_error();
        // May or may not be null depending on prior tests; just must not crash.
        let _ = err;
    }

    #[test]
    fn test_add_null_handle() {
        let result = unsafe { memorus_add(ptr::null_mut(), c"hello".as_ptr(), ptr::null()) };
        assert_eq!(result.error_code, MemorusErrorCode::NullPointer);
        if !result.error_message.is_null() {
            unsafe { memorus_free_string(result.error_message) };
        }
    }

    #[test]
    fn test_add_null_content() {
        let handle = memorus_new();
        assert!(!handle.is_null());
        let result = unsafe { memorus_add(handle, ptr::null(), ptr::null()) };
        assert_eq!(result.error_code, MemorusErrorCode::NullPointer);
        if !result.error_message.is_null() {
            unsafe { memorus_free_string(result.error_message) };
        }
        unsafe { memorus_free(handle) };
    }

    #[test]
    fn test_search_null_handle() {
        let results = unsafe { memorus_search(ptr::null_mut(), c"query".as_ptr(), 10, 0.0) };
        assert!(results.is_null());
    }

    #[test]
    fn test_get_null_handle() {
        let bullet = unsafe { memorus_get(ptr::null_mut(), c"id".as_ptr()) };
        assert!(bullet.is_null());
    }

    #[test]
    fn test_delete_null_handle() {
        let code = unsafe { memorus_delete(ptr::null_mut(), c"id".as_ptr()) };
        assert_eq!(code, MemorusErrorCode::NullPointer);
    }

    #[test]
    fn test_update_null_handle() {
        let code = unsafe { memorus_update(ptr::null_mut(), c"id".as_ptr(), c"content".as_ptr()) };
        assert_eq!(code, MemorusErrorCode::NullPointer);
    }

    #[test]
    fn test_count_null_handle() {
        let count = unsafe { memorus_count(ptr::null_mut()) };
        assert_eq!(count, 0);
    }

    #[test]
    fn test_reset_null_handle() {
        let code = unsafe { memorus_reset(ptr::null_mut()) };
        assert_eq!(code, MemorusErrorCode::NullPointer);
    }

    #[test]
    fn test_new_with_config_null() {
        let handle = unsafe { memorus_new_with_config(ptr::null()) };
        assert!(handle.is_null());
    }

    #[test]
    fn test_roundtrip_add_count_reset() {
        let handle = memorus_new();
        assert!(!handle.is_null());

        // Add a memory
        let result = unsafe { memorus_add(handle, c"Rust is great".as_ptr(), ptr::null()) };
        assert_eq!(result.error_code, MemorusErrorCode::Ok);
        assert!(!result.id.is_null());
        unsafe { memorus_free_string(result.id) };

        // Count should be >= 1
        let count = unsafe { memorus_count(handle) };
        assert!(count >= 1);

        // Reset
        let code = unsafe { memorus_reset(handle) };
        assert_eq!(code, MemorusErrorCode::Ok);

        unsafe { memorus_free(handle) };
    }

    #[test]
    fn test_roundtrip_add_search_get_delete() {
        let handle = memorus_new();
        assert!(!handle.is_null());

        // Add
        let result = unsafe { memorus_add(handle, c"Rust ownership model".as_ptr(), ptr::null()) };
        assert_eq!(result.error_code, MemorusErrorCode::Ok);
        assert!(!result.id.is_null());
        let id_cstr = unsafe { CStr::from_ptr(result.id) };
        let id_str = id_cstr.to_str().unwrap().to_string();
        unsafe { memorus_free_string(result.id) };

        // Search
        let search_results = unsafe { memorus_search(handle, c"ownership".as_ptr(), 10, 0.0) };
        assert!(!search_results.is_null());
        let sr = unsafe { &*search_results };
        assert!(sr.count >= 1);
        unsafe { memorus_free_search_results(search_results) };

        // Get
        let id_cstring = CString::new(id_str.clone()).unwrap();
        let bullet = unsafe { memorus_get(handle, id_cstring.as_ptr()) };
        assert!(!bullet.is_null());
        let b = unsafe { &*bullet };
        assert!(!b.content.is_null());
        unsafe { memorus_free_bullet(bullet) };

        // Update
        let code = unsafe { memorus_update(handle, id_cstring.as_ptr(), c"updated content".as_ptr()) };
        assert_eq!(code, MemorusErrorCode::Ok);

        // Delete
        let code = unsafe { memorus_delete(handle, id_cstring.as_ptr()) };
        assert_eq!(code, MemorusErrorCode::Ok);

        // Verify deleted - get should fail
        let bullet = unsafe { memorus_get(handle, id_cstring.as_ptr()) };
        assert!(bullet.is_null());

        unsafe { memorus_free(handle) };
    }

    #[test]
    fn test_add_with_user_id() {
        let handle = memorus_new();
        assert!(!handle.is_null());

        let opts = MemorusAddOptions {
            user_id: c"user-42".as_ptr(),
            agent_id: ptr::null(),
            infer: false,
        };
        let result = unsafe { memorus_add(handle, c"user content".as_ptr(), &opts) };
        assert_eq!(result.error_code, MemorusErrorCode::Ok);
        assert!(!result.id.is_null());
        unsafe { memorus_free_string(result.id) };

        let count = unsafe { memorus_count(handle) };
        assert!(count >= 1);

        unsafe { memorus_free(handle) };
    }

    #[test]
    fn test_search_null_query() {
        let handle = memorus_new();
        assert!(!handle.is_null());
        let results = unsafe { memorus_search(handle, ptr::null(), 10, 0.0) };
        assert!(results.is_null());
        unsafe { memorus_free(handle) };
    }

    #[test]
    fn test_get_null_id() {
        let handle = memorus_new();
        assert!(!handle.is_null());
        let bullet = unsafe { memorus_get(handle, ptr::null()) };
        assert!(bullet.is_null());
        unsafe { memorus_free(handle) };
    }

    #[test]
    fn test_delete_null_id() {
        let handle = memorus_new();
        assert!(!handle.is_null());
        let code = unsafe { memorus_delete(handle, ptr::null()) };
        assert_eq!(code, MemorusErrorCode::NullPointer);
        unsafe { memorus_free(handle) };
    }

    #[test]
    fn test_update_null_id() {
        let handle = memorus_new();
        assert!(!handle.is_null());
        let code = unsafe { memorus_update(handle, ptr::null(), c"content".as_ptr()) };
        assert_eq!(code, MemorusErrorCode::NullPointer);
        unsafe { memorus_free(handle) };
    }

    #[test]
    fn test_update_null_content() {
        let handle = memorus_new();
        assert!(!handle.is_null());
        let code = unsafe { memorus_update(handle, c"id".as_ptr(), ptr::null()) };
        assert_eq!(code, MemorusErrorCode::NullPointer);
        unsafe { memorus_free(handle) };
    }
}
