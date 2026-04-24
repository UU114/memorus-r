//! Verifier backend implementations.
//!
//! Provides the production [`FileSystemVerifier`] that walks the project
//! filesystem to confirm bullet anchors. The trait and [`MockVerifier`] live
//! in `memorus-core` so retrieval / engine code can hold an
//! `Option<Box<dyn Verifier>>` without depending on this crate.

pub mod filesystem;

pub use filesystem::FileSystemVerifier;

// Re-export the trait + value types from core so downstream crates can import
// them as `memorus_providers::verifier::*`, mirroring the reranker layout.
pub use memorus_core::traits::verifier::{
    MockVerifier, VerificationOutcome, Verifier,
};
