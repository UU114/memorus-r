//! C FFI end-to-end integration tests.
//!
//! Tests the complete lifecycle of the FFI layer: create handle, add/search/
//! get/update/delete memories, and free all allocated resources.

use std::ffi::{CStr, CString, c_char};
use std::ptr;

// Re-export FFI functions and types from the library crate.
use memorus_ffi::types::*;
use memorus_ffi::{
    memorus_add, memorus_count, memorus_delete, memorus_free, memorus_free_bullet,
    memorus_free_search_results, memorus_free_string, memorus_get, memorus_last_error,
    memorus_new, memorus_reset, memorus_search, memorus_update,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Convert a Rust &str to a CString and return its pointer.
/// Keeps ownership — caller must keep the CString alive while using the pointer.
fn c_str(s: &str) -> CString {
    CString::new(s).unwrap()
}

/// Read a C string pointer into a Rust String. Returns empty string for null.
unsafe fn read_c_str(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

// ---------------------------------------------------------------------------
// Full lifecycle tests
// ---------------------------------------------------------------------------

#[test]
fn test_full_crud_lifecycle() {
    // Create handle
    let handle = memorus_new();
    assert!(!handle.is_null(), "memorus_new should return valid handle");

    // Add memory
    let content = c_str("Rust FFI integration test content");
    let result = unsafe { memorus_add(handle, content.as_ptr(), ptr::null()) };
    assert_eq!(result.error_code, MemorusErrorCode::Ok);
    assert!(!result.id.is_null());

    let id_str = unsafe { read_c_str(result.id) };
    assert!(!id_str.is_empty());

    // Get the memory by id
    let id_c = c_str(&id_str);
    let bullet = unsafe { memorus_get(handle, id_c.as_ptr()) };
    assert!(!bullet.is_null());
    let content_read = unsafe { read_c_str((*bullet).content) };
    assert!(content_read.contains("FFI integration"));
    unsafe { memorus_free_bullet(bullet) };

    // Update
    let new_content = c_str("Updated FFI content");
    let code = unsafe { memorus_update(handle, id_c.as_ptr(), new_content.as_ptr()) };
    assert_eq!(code, MemorusErrorCode::Ok);

    // Verify update
    let bullet = unsafe { memorus_get(handle, id_c.as_ptr()) };
    assert!(!bullet.is_null());
    let content_updated = unsafe { read_c_str((*bullet).content) };
    assert!(content_updated.contains("Updated"));
    unsafe { memorus_free_bullet(bullet) };

    // Delete
    let code = unsafe { memorus_delete(handle, id_c.as_ptr()) };
    assert_eq!(code, MemorusErrorCode::Ok);

    // Verify deleted — get should return null
    let bullet = unsafe { memorus_get(handle, id_c.as_ptr()) };
    assert!(bullet.is_null());

    // Free resources
    unsafe { memorus_free_string(result.id) };
    if !result.error_message.is_null() {
        unsafe { memorus_free_string(result.error_message) };
    }
    unsafe { memorus_free(handle) };
}

#[test]
fn test_search_workflow() {
    let handle = memorus_new();
    assert!(!handle.is_null());

    // Add some memories
    let c1 = c_str("The Eiffel Tower is in Paris");
    let r1 = unsafe { memorus_add(handle, c1.as_ptr(), ptr::null()) };
    assert_eq!(r1.error_code, MemorusErrorCode::Ok);
    unsafe { memorus_free_string(r1.id) };

    let c2 = c_str("Tokyo Tower is in Japan");
    let r2 = unsafe { memorus_add(handle, c2.as_ptr(), ptr::null()) };
    assert_eq!(r2.error_code, MemorusErrorCode::Ok);
    unsafe { memorus_free_string(r2.id) };

    // Search
    let query = c_str("tower");
    let results = unsafe { memorus_search(handle, query.as_ptr(), 10, 0.0) };
    assert!(!results.is_null());

    let count = unsafe { (*results).count };
    assert!(count >= 1, "Should find at least one result");

    // Free search results
    unsafe { memorus_free_search_results(results) };
    unsafe { memorus_free(handle) };
}

#[test]
fn test_count_and_reset() {
    let handle = memorus_new();
    assert!(!handle.is_null());

    // Initially empty
    let count = unsafe { memorus_count(handle) };
    assert_eq!(count, 0);

    // Add a memory
    let content = c_str("Counting test memory");
    let result = unsafe { memorus_add(handle, content.as_ptr(), ptr::null()) };
    assert_eq!(result.error_code, MemorusErrorCode::Ok);
    unsafe { memorus_free_string(result.id) };

    // Count should be >= 1
    let count = unsafe { memorus_count(handle) };
    assert!(count >= 1);

    // Reset
    let code = unsafe { memorus_reset(handle) };
    assert_eq!(code, MemorusErrorCode::Ok);

    // Count should be 0
    let count = unsafe { memorus_count(handle) };
    assert_eq!(count, 0);

    unsafe { memorus_free(handle) };
}

// ---------------------------------------------------------------------------
// Null safety tests
// ---------------------------------------------------------------------------

#[test]
fn test_null_handle_add() {
    let content = c_str("test");
    let result = unsafe { memorus_add(ptr::null_mut(), content.as_ptr(), ptr::null()) };
    assert_eq!(result.error_code, MemorusErrorCode::NullPointer);
    if !result.error_message.is_null() {
        unsafe { memorus_free_string(result.error_message) };
    }
}

#[test]
fn test_null_content_add() {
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
fn test_null_handle_search() {
    let query = c_str("test");
    let results = unsafe { memorus_search(ptr::null_mut(), query.as_ptr(), 10, 0.0) };
    assert!(results.is_null());
}

#[test]
fn test_null_handle_get() {
    let id = c_str("some-id");
    let bullet = unsafe { memorus_get(ptr::null_mut(), id.as_ptr()) };
    assert!(bullet.is_null());
}

#[test]
fn test_null_handle_delete() {
    let id = c_str("some-id");
    let code = unsafe { memorus_delete(ptr::null_mut(), id.as_ptr()) };
    assert_eq!(code, MemorusErrorCode::NullPointer);
}

#[test]
fn test_null_handle_update() {
    let id = c_str("some-id");
    let content = c_str("new content");
    let code = unsafe { memorus_update(ptr::null_mut(), id.as_ptr(), content.as_ptr()) };
    assert_eq!(code, MemorusErrorCode::NullPointer);
}

// ---------------------------------------------------------------------------
// Error handling tests
// ---------------------------------------------------------------------------

#[test]
fn test_last_error_after_null() {
    // Trigger an error
    let _ = unsafe { memorus_delete(ptr::null_mut(), c_str("x").as_ptr()) };

    let err_ptr = memorus_last_error();
    assert!(!err_ptr.is_null());
    let msg = unsafe { read_c_str(err_ptr) };
    assert!(!msg.is_empty(), "last_error should contain a message");
}

#[test]
fn test_delete_nonexistent_id() {
    let handle = memorus_new();
    assert!(!handle.is_null());

    // Deleting a nonexistent id may return Ok or NotFound depending on
    // the storage backend. Either is acceptable; the key invariant is
    // that the function does not crash.
    let id = c_str("nonexistent-id-12345");
    let code = unsafe { memorus_delete(handle, id.as_ptr()) };
    assert!(
        code == MemorusErrorCode::Ok || code == MemorusErrorCode::NotFound,
        "Expected Ok or NotFound, got {:?}",
        code
    );

    unsafe { memorus_free(handle) };
}

// ---------------------------------------------------------------------------
// Free functions safety tests
// ---------------------------------------------------------------------------

#[test]
fn test_free_null_handle() {
    // Freeing null handle should not crash
    unsafe { memorus_free(ptr::null_mut()) };
}

#[test]
fn test_free_null_string() {
    unsafe { memorus_free_string(ptr::null_mut()) };
}

#[test]
fn test_free_null_search_results() {
    unsafe { memorus_free_search_results(ptr::null_mut()) };
}

#[test]
fn test_free_null_bullet() {
    unsafe { memorus_free_bullet(ptr::null_mut()) };
}

// ---------------------------------------------------------------------------
// Unicode / edge case tests
// ---------------------------------------------------------------------------

#[test]
fn test_unicode_chinese_content() {
    let handle = memorus_new();
    assert!(!handle.is_null());

    let content = c_str("Rust 的所有权系统确保内存安全");
    let result = unsafe { memorus_add(handle, content.as_ptr(), ptr::null()) };
    assert_eq!(result.error_code, MemorusErrorCode::Ok);
    assert!(!result.id.is_null());

    // Retrieve and verify content preserved
    let id_str = unsafe { read_c_str(result.id) };
    let id_c = c_str(&id_str);
    let bullet = unsafe { memorus_get(handle, id_c.as_ptr()) };
    assert!(!bullet.is_null());
    let stored = unsafe { read_c_str((*bullet).content) };
    assert!(stored.contains("所有权"));

    unsafe { memorus_free_bullet(bullet) };
    unsafe { memorus_free_string(result.id) };
    unsafe { memorus_free(handle) };
}
