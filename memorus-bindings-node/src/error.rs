//! MemoryError -> napi::Error mapping.

use napi::Error as NapiError;
use std::fmt::Display;

/// Convert any Display-able error into a napi::Error.
pub fn to_napi_error<E: Display>(err: E) -> NapiError {
    NapiError::from_reason(err.to_string())
}
