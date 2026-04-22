//! Data structures and JS <-> Rust conversion helpers.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use wasm_bindgen::prelude::*;

/// A single memory bullet stored in the WASM memory engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmBullet {
    pub id: String,
    pub content: String,
    pub hash: String,
    pub memory_category: String,
    pub metadata: HashMap<String, serde_json::Value>,
    pub created_at: String,
    pub updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_verified_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
}

/// A search result returned to JS.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmSearchResult {
    pub id: String,
    pub content: String,
    pub score: f32,
    pub metadata: HashMap<String, serde_json::Value>,
}

/// Configuration passed from JS to construct a Memory instance.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct WasmConfig {
    /// Storage backend type (currently only "memory" is supported).
    #[serde(default)]
    pub storage: Option<String>,
    /// Logical database / namespace name.
    #[serde(default)]
    pub db_name: Option<String>,
    /// URL of an OpenAI-compatible embedding API.
    #[serde(default)]
    pub embedding_url: Option<String>,
    /// API key for the embedding endpoint.
    #[serde(default)]
    pub embedding_api_key: Option<String>,
    /// Embedding vector dimension (default 384).
    #[serde(default)]
    pub embedding_dimension: Option<usize>,
}

// ---------------------------------------------------------------------------
// Conversion helpers
// ---------------------------------------------------------------------------

/// Convert a Rust value to a JsValue via serde-wasm-bindgen.
pub fn to_js<T: Serialize>(value: &T) -> Result<JsValue, JsError> {
    serde_wasm_bindgen::to_value(value).map_err(|e| JsError::new(&e.to_string()))
}

/// Convert a JsValue to a Rust type via serde-wasm-bindgen.
pub fn from_js<T: for<'de> Deserialize<'de>>(js: JsValue) -> Result<T, JsError> {
    serde_wasm_bindgen::from_value(js).map_err(|e| JsError::new(&e.to_string()))
}

/// Parse an optional `limit` field out of a JS options object.
/// Returns `None` when the value is absent, undefined, or not a number.
pub fn parse_limit(options: &JsValue) -> Option<usize> {
    if options.is_undefined() || options.is_null() {
        return None;
    }
    let limit = js_sys::Reflect::get(options, &JsValue::from_str("limit")).ok()?;
    limit.as_f64().map(|v| v as usize)
}

/// Parse an optional `threshold` field out of a JS options object.
/// Returns `None` when the value is absent, undefined, or not a number.
pub fn parse_threshold(options: &JsValue) -> Option<f32> {
    if options.is_undefined() || options.is_null() {
        return None;
    }
    let th = js_sys::Reflect::get(options, &JsValue::from_str("threshold")).ok()?;
    th.as_f64().map(|v| v as f32)
}

/// Parse optional metadata from a JS options object.
pub fn parse_metadata(options: &JsValue) -> Option<HashMap<String, serde_json::Value>> {
    if options.is_undefined() || options.is_null() {
        return None;
    }
    let meta = js_sys::Reflect::get(options, &JsValue::from_str("metadata")).ok()?;
    if meta.is_undefined() || meta.is_null() {
        return None;
    }
    from_js(meta).ok()
}

/// Compute a simple deterministic hash for content deduplication.
pub fn simple_hash(content: &str) -> String {
    // FNV-1a inspired hash, good enough for dedup in a WASM demo.
    let mut h: u64 = 0xcbf29ce484222325;
    for b in content.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}
