pub mod factory;
pub mod local;

#[cfg(feature = "openai-compatible")]
pub mod openai_compatible;

#[cfg(feature = "gemini-embedding")]
pub mod gemini;
#[cfg(feature = "vertex-ai-embedding")]
pub mod vertex_ai;
#[cfg(feature = "bedrock-embedding")]
pub mod bedrock;
#[cfg(feature = "huggingface-embedding")]
pub mod huggingface;

#[cfg(feature = "onnx-embedding")]
pub mod model_manager;
#[cfg(feature = "onnx-embedding")]
pub mod onnx;

pub use factory::EmbedderFactory;

#[cfg(feature = "openai-compatible")]
pub use openai_compatible::OpenAiCompatibleEmbedder;

#[cfg(feature = "fastembed")]
pub use local::FastEmbedEmbedder;

#[cfg(feature = "onnx")]
pub use local::OnnxEmbedder;

#[cfg(feature = "onnx-embedding")]
pub use onnx::OnnxNativeEmbedder;
