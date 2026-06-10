//! Embedding provider for WASM.
//!
//! When an embedding API URL is configured, uses the browser Fetch API
//! to call an OpenAI-compatible embedding endpoint.
//! Otherwise falls back to a deterministic hash-based mock embedding.

use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::{Headers, Request, RequestInit, Response};

/// Default embedding vector dimension used by the mock embedder.
const DEFAULT_DIMENSION: usize = 384;

/// Embedding provider that works inside a browser / WASM environment.
#[derive(Debug, Clone)]
pub struct FetchEmbedder {
    /// Optional URL of an OpenAI-compatible `/v1/embeddings` endpoint.
    url: Option<String>,
    /// Optional API key sent as `Authorization: Bearer <key>`.
    api_key: Option<String>,
    /// Embedding vector dimension.
    dimension: usize,
}

impl Default for FetchEmbedder {
    fn default() -> Self {
        Self {
            url: None,
            api_key: None,
            dimension: DEFAULT_DIMENSION,
        }
    }
}

impl FetchEmbedder {
    /// Create a new embedder with the given configuration.
    pub fn new(url: Option<String>, api_key: Option<String>, dimension: Option<usize>) -> Self {
        Self {
            url,
            api_key,
            dimension: dimension.unwrap_or(DEFAULT_DIMENSION),
        }
    }

    /// Return the configured dimension.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Embed the given text, returning a vector of `self.dimension` floats.
    ///
    /// If a remote URL is configured, calls the OpenAI-compatible embedding
    /// API via the browser Fetch API. Otherwise produces a deterministic
    /// mock embedding derived from the text content.
    pub async fn embed(&self, text: &str) -> Result<Vec<f32>, JsError> {
        match &self.url {
            Some(url) if !url.is_empty() => self.embed_remote(url, text).await,
            _ => Ok(self.mock_embed(text)),
        }
    }

    /// Call a remote OpenAI-compatible embedding API via fetch.
    async fn embed_remote(&self, url: &str, text: &str) -> Result<Vec<f32>, JsError> {
        let body = serde_json::json!({
            "input": text,
            "model": "text-embedding-3-small"
        });

        let headers = Headers::new().map_err(|e| JsError::new(&format!("Headers::new: {e:?}")))?;
        headers
            .set("Content-Type", "application/json")
            .map_err(|e| JsError::new(&format!("set content-type: {e:?}")))?;

        if let Some(key) = &self.api_key {
            headers
                .set("Authorization", &format!("Bearer {key}"))
                .map_err(|e| JsError::new(&format!("set auth: {e:?}")))?;
        }

        let opts = RequestInit::new();
        opts.set_method("POST");
        opts.set_headers(&headers);
        opts.set_body(&JsValue::from_str(
            &serde_json::to_string(&body)
                .map_err(|e| JsError::new(&format!("serialize body: {e}")))?,
        ));

        let request = Request::new_with_str_and_init(url, &opts)
            .map_err(|e| JsError::new(&format!("Request::new: {e:?}")))?;

        // Use the global fetch function.
        let global = js_sys::global();
        let window: web_sys::Window = global
            .dyn_into()
            .map_err(|_| JsError::new("cannot access global Window for fetch"))?;

        let resp_value = JsFuture::from(window.fetch_with_request(&request))
            .await
            .map_err(|e| JsError::new(&format!("fetch failed: {e:?}")))?;

        let resp: Response = resp_value
            .dyn_into()
            .map_err(|_| JsError::new("response is not a Response object"))?;

        if !resp.ok() {
            return Err(JsError::new(&format!(
                "embedding API returned HTTP {}",
                resp.status()
            )));
        }

        let json_promise = resp
            .json()
            .map_err(|e| JsError::new(&format!("resp.json(): {e:?}")))?;
        let json_value = JsFuture::from(json_promise)
            .await
            .map_err(|e| JsError::new(&format!("parse json: {e:?}")))?;

        Self::parse_embedding_response(&json_value)
    }

    /// Extract the embedding vector from a parsed JSON response value.
    ///
    /// Supports several common response schemas:
    /// - OpenAI shape: `{ "data": [ { "embedding": [..] } ] }`
    /// - Bare object: `{ "embedding": [..] }`
    /// - Nested array: `[[..]]`
    /// - Flat array: `[..]`
    ///
    /// The embedding itself is a plain JS `Array` of numbers (never a typed
    /// `Float64Array`), so it is iterated element-by-element via `.as_f64()`.
    fn parse_embedding_response(json_value: &JsValue) -> Result<Vec<f32>, JsError> {
        let embedding_js = Self::locate_embedding_array(json_value)?;

        let embedding_array: js_sys::Array = embedding_js
            .dyn_into()
            .map_err(|_| JsError::new("embedding is not a JSON array"))?;

        let mut result = Vec::with_capacity(embedding_array.length() as usize);
        for value in embedding_array.iter() {
            let f = value
                .as_f64()
                .ok_or_else(|| JsError::new("embedding element is not a number"))?;
            result.push(f as f32);
        }
        Ok(result)
    }

    /// Navigate the response value to the JS value holding the embedding array.
    ///
    /// Returns the value that should be a JS `Array` of numbers, resolving the
    /// nested OpenAI/`embedding` field shapes before the array is iterated.
    fn locate_embedding_array(json_value: &JsValue) -> Result<JsValue, JsError> {
        // OpenAI shape: { "data": [ { "embedding": [..] } ] }
        let data = js_sys::Reflect::get(json_value, &JsValue::from_str("data"))
            .map_err(|e| JsError::new(&format!("read data field: {e:?}")))?;
        if data.is_array() {
            let first = js_sys::Reflect::get_u32(&data, 0)
                .map_err(|e| JsError::new(&format!("read data[0]: {e:?}")))?;
            // data[0] may itself be the embedding array ([[..]]) or an object
            // carrying an `embedding` field.
            if first.is_array() {
                return Ok(first);
            }
            let embedding = js_sys::Reflect::get(&first, &JsValue::from_str("embedding"))
                .map_err(|e| JsError::new(&format!("read data[0].embedding: {e:?}")))?;
            if embedding.is_array() {
                return Ok(embedding);
            }
        }

        // Bare object shape: { "embedding": [..] }
        let embedding = js_sys::Reflect::get(json_value, &JsValue::from_str("embedding"))
            .map_err(|e| JsError::new(&format!("read embedding field: {e:?}")))?;
        if embedding.is_array() {
            return Ok(embedding);
        }

        // Top-level array shapes: [[..]] or [..]
        if json_value.is_array() {
            let first = js_sys::Reflect::get_u32(json_value, 0)
                .map_err(|e| JsError::new(&format!("read [0]: {e:?}")))?;
            if first.is_array() {
                return Ok(first);
            }
            return Ok(json_value.clone());
        }

        Err(JsError::new(
            "response does not contain a recognizable embedding array",
        ))
    }

    /// Produce a deterministic mock embedding from text content.
    ///
    /// Uses a simple hash-based approach: each dimension is derived from
    /// the FNV-1a hash of (text + dimension_index), mapped to [-1, 1],
    /// then the vector is L2-normalized.
    fn mock_embed(&self, text: &str) -> Vec<f32> {
        let mut vec = Vec::with_capacity(self.dimension);
        for i in 0..self.dimension {
            let mut h: u64 = 0xcbf29ce484222325;
            for b in text.bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            // Mix in the dimension index.
            h ^= i as u64;
            h = h.wrapping_mul(0x100000001b3);
            // Map to [-1, 1].
            let val = ((h as f32) / (u64::MAX as f32)) * 2.0 - 1.0;
            vec.push(val);
        }
        // L2-normalize the vector.
        let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut vec {
                *v /= norm;
            }
        }
        vec
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    /// Parse a JSON string into a `JsValue` using the JS engine.
    fn parse_json(s: &str) -> JsValue {
        js_sys::JSON::parse(s).expect("valid JSON")
    }

    #[wasm_bindgen_test]
    fn parses_openai_shape() {
        let json = parse_json(r#"{"data":[{"embedding":[0.1,0.2,0.3]}]}"#);
        let v = FetchEmbedder::parse_embedding_response(&json).expect("parsed");
        assert_eq!(v.len(), 3);
        assert!((v[0] - 0.1).abs() < 1e-6);
        assert!((v[1] - 0.2).abs() < 1e-6);
        assert!((v[2] - 0.3).abs() < 1e-6);
    }

    #[wasm_bindgen_test]
    fn parses_bare_embedding_object() {
        let json = parse_json(r#"{"embedding":[1.0,2.0,3.0,4.0]}"#);
        let v = FetchEmbedder::parse_embedding_response(&json).expect("parsed");
        assert_eq!(v, vec![1.0f32, 2.0, 3.0, 4.0]);
    }

    #[wasm_bindgen_test]
    fn parses_nested_array() {
        let json = parse_json(r#"[[0.5,1.5]]"#);
        let v = FetchEmbedder::parse_embedding_response(&json).expect("parsed");
        assert_eq!(v, vec![0.5f32, 1.5]);
    }

    #[wasm_bindgen_test]
    fn parses_flat_array() {
        let json = parse_json(r#"[7.0,8.0,9.0]"#);
        let v = FetchEmbedder::parse_embedding_response(&json).expect("parsed");
        assert_eq!(v, vec![7.0f32, 8.0, 9.0]);
    }

    #[wasm_bindgen_test]
    fn rejects_unrecognized_shape() {
        let json = parse_json(r#"{"unexpected":true}"#);
        assert!(FetchEmbedder::parse_embedding_response(&json).is_err());
    }

    #[wasm_bindgen_test]
    fn rejects_non_numeric_element() {
        let json = parse_json(r#"{"embedding":[1.0,"oops",3.0]}"#);
        assert!(FetchEmbedder::parse_embedding_response(&json).is_err());
    }
}
