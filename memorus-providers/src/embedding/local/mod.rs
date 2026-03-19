//! Local embedding providers (fastembed, ONNX).

#[cfg(feature = "fastembed")]
pub mod fastembed_embed;

#[cfg(feature = "onnx")]
pub mod onnx_embed;

#[cfg(feature = "fastembed")]
pub use fastembed_embed::FastEmbedEmbedder;

#[cfg(feature = "onnx")]
pub use onnx_embed::OnnxEmbedder;
