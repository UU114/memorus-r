//! C-compatible types for the Memorus FFI layer.

use std::ffi::c_char;

/// Error codes returned by FFI functions.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemorusErrorCode {
    /// Operation succeeded.
    Ok = 0,
    /// A null pointer was passed where a valid pointer was expected.
    NullPointer = 1,
    /// The requested memory entry was not found.
    NotFound = 2,
    /// Storage backend error.
    Storage = 3,
    /// Configuration error.
    Config = 4,
    /// Tokio runtime creation or execution error.
    Runtime = 5,
    /// UTF-8 conversion error.
    Utf8 = 6,
}

/// Result of an `add` operation, carrying the new memory id or an error.
#[repr(C)]
pub struct MemorusResult {
    /// Error code (0 = success).
    pub error_code: MemorusErrorCode,
    /// Heap-allocated id string on success, null on failure.
    /// Caller must free via `memorus_free_string`.
    pub id: *mut c_char,
    /// Heap-allocated error message on failure, null on success.
    /// Caller must free via `memorus_free_string`.
    pub error_message: *mut c_char,
}

/// Simplified bullet representation exposed over FFI.
#[repr(C)]
pub struct MemorusBullet {
    /// Heap-allocated id string. Free via `memorus_free_string`.
    pub id: *mut c_char,
    /// Heap-allocated content string. Free via `memorus_free_string`.
    pub content: *mut c_char,
    /// Heap-allocated memory category string (e.g. "general", "feedback").
    /// Free via `memorus_free_string`.
    pub memory_category: *mut c_char,
    /// Unix timestamp (seconds since epoch) of creation.
    pub created_at: i64,
    /// Unix timestamp (seconds since epoch) of last update.
    pub updated_at: i64,
}

/// A single item in search results.
#[repr(C)]
pub struct MemorusSearchItem {
    /// Heap-allocated id string. Free via `memorus_free_string`.
    pub id: *mut c_char,
    /// Heap-allocated content string. Free via `memorus_free_string`.
    pub content: *mut c_char,
    /// Relevance score (0.0–1.0).
    pub score: f64,
}

/// Collection of search results returned by `memorus_search`.
#[repr(C)]
pub struct MemorusSearchResults {
    /// Pointer to array of search items.
    pub items: *mut MemorusSearchItem,
    /// Number of items in the array.
    pub count: u32,
}

/// Options for the `memorus_add` call.
#[repr(C)]
pub struct MemorusAddOptions {
    /// Optional user id (null = none). Borrowed, not freed by callee.
    pub user_id: *const c_char,
    /// Optional agent id (null = none). Borrowed, not freed by callee.
    pub agent_id: *const c_char,
    /// Whether to use LLM inference for memory extraction.
    pub infer: bool,
}
