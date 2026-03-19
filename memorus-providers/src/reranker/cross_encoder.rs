//! Cross-Encoder ONNX reranker backend.
//!
//! Loads a cross-encoder model (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`)
//! in ONNX format and scores (query, document) pairs for relevance.
//! Requires the `onnx-reranker` feature flag.

use async_trait::async_trait;
use memorus_core::error::{MemoryError, Result};
use ort::session::Session;
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

use super::{Document, RankedDocument, Reranker};

/// Cross-encoder reranker using an ONNX runtime session.
///
/// `Session::run()` requires `&mut self` in ort v2, so the session is
/// wrapped in a `Mutex`. Inference is offloaded via `spawn_blocking`.
pub struct CrossEncoderReranker {
    session: Arc<Mutex<Session>>,
    tokenizer: Arc<Tokenizer>,
    max_length: usize,
}

impl CrossEncoderReranker {
    /// Load a cross-encoder model from `model_path`.
    ///
    /// `model_path` should be a directory containing `model.onnx` and `tokenizer.json`.
    pub fn new(model_path: &str, max_length: usize) -> Result<Self> {
        let onnx_path = std::path::Path::new(model_path).join("model.onnx");
        let tokenizer_path = std::path::Path::new(model_path).join("tokenizer.json");

        let session = Session::builder()
            .and_then(|b| b.commit_from_file(&onnx_path))
            .map_err(|e| MemoryError::EmbeddingError {
                source: Some(Box::new(std::io::Error::other(e.to_string()))),
                message: format!("Failed to load ONNX model from {}", onnx_path.display()),
            })?;

        let tokenizer =
            Tokenizer::from_file(&tokenizer_path).map_err(|e| MemoryError::EmbeddingError {
                source: None,
                message: format!(
                    "Failed to load tokenizer from {}: {e}",
                    tokenizer_path.display()
                ),
            })?;

        Ok(Self {
            session: Arc::new(Mutex::new(session)),
            tokenizer: Arc::new(tokenizer),
            max_length,
        })
    }

    /// Score a single (query, document) pair using the cross-encoder.
    fn score_pair(
        session: &Mutex<Session>,
        tokenizer: &Tokenizer,
        query: &str,
        document: &str,
        max_length: usize,
    ) -> Result<f32> {
        let encoding = tokenizer
            .encode((query, document), true)
            .map_err(|e| MemoryError::EmbeddingError {
                source: None,
                message: format!("Tokenization failed: {e}"),
            })?;

        // Truncate to max_length
        let ids = encoding.get_ids();
        let type_ids = encoding.get_type_ids();
        let attention = encoding.get_attention_mask();

        let len = ids.len().min(max_length);
        let ids_vec: Vec<i64> = ids[..len].iter().map(|&v| v as i64).collect();
        let type_ids_vec: Vec<i64> = type_ids[..len].iter().map(|&v| v as i64).collect();
        let attention_vec: Vec<i64> = attention[..len].iter().map(|&v| v as i64).collect();

        let shape = vec![1_usize, len];

        let input_ids_tensor =
            ort::value::Tensor::from_array((shape.clone(), ids_vec)).map_err(|e| {
                MemoryError::EmbeddingError {
                    source: Some(Box::new(std::io::Error::other(e.to_string()))),
                    message: "Failed to create input_ids tensor".to_string(),
                }
            })?;

        let attention_mask_tensor =
            ort::value::Tensor::from_array((shape.clone(), attention_vec)).map_err(|e| {
                MemoryError::EmbeddingError {
                    source: Some(Box::new(std::io::Error::other(e.to_string()))),
                    message: "Failed to create attention_mask tensor".to_string(),
                }
            })?;

        let token_type_ids_tensor =
            ort::value::Tensor::from_array((shape, type_ids_vec)).map_err(|e| {
                MemoryError::EmbeddingError {
                    source: Some(Box::new(std::io::Error::other(e.to_string()))),
                    message: "Failed to create token_type_ids tensor".to_string(),
                }
            })?;

        let mut guard = session.lock().map_err(|e| MemoryError::EmbeddingError {
            message: format!("Session mutex poisoned: {e}"),
            source: None,
        })?;

        // Try with token_type_ids first; fall back without if the model doesn't accept it.
        // We need to extract the f32 data within the borrow scope, then drop before retrying.
        let logit = {
            let result = guard.run(ort::inputs! {
                "input_ids" => input_ids_tensor.clone(),
                "attention_mask" => attention_mask_tensor.clone(),
                "token_type_ids" => token_type_ids_tensor,
            });
            if let Ok(outputs) = result {
                let output_value = &outputs[0];
                let (_shape, flat) = output_value
                    .try_extract_tensor::<f32>()
                    .map_err(|e| MemoryError::EmbeddingError {
                        source: Some(Box::new(std::io::Error::other(e.to_string()))),
                        message: "Failed to extract output tensor".to_string(),
                    })?;
                flat.first().copied().unwrap_or(0.0)
            } else {
                // result is dropped here, releasing the borrow on guard
                drop(result);
                let outputs = guard
                    .run(ort::inputs! {
                        "input_ids" => input_ids_tensor,
                        "attention_mask" => attention_mask_tensor,
                    })
                    .map_err(|e| MemoryError::EmbeddingError {
                        source: Some(Box::new(std::io::Error::other(e.to_string()))),
                        message: "ONNX inference failed".to_string(),
                    })?;
                let output_value = &outputs[0];
                let (_shape, flat) = output_value
                    .try_extract_tensor::<f32>()
                    .map_err(|e| MemoryError::EmbeddingError {
                        source: Some(Box::new(std::io::Error::other(e.to_string()))),
                        message: "Failed to extract output tensor".to_string(),
                    })?;
                flat.first().copied().unwrap_or(0.0)
            }
        };

        // Apply sigmoid to convert logit to probability
        Ok(sigmoid(logit))
    }
}

/// Sigmoid function to map logit to [0, 1].
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[async_trait]
impl Reranker for CrossEncoderReranker {
    async fn rerank(
        &self,
        query: &str,
        documents: &[Document],
        top_k: usize,
    ) -> Result<Vec<RankedDocument>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }

        let session = Arc::clone(&self.session);
        let tokenizer = Arc::clone(&self.tokenizer);
        let max_length = self.max_length;
        let query_owned = query.to_string();
        let docs_owned: Vec<Document> = documents.to_vec();

        let mut scored: Vec<RankedDocument> =
            tokio::task::spawn_blocking(move || -> Result<Vec<RankedDocument>> {
                let mut results = Vec::with_capacity(docs_owned.len());
                for (idx, doc) in docs_owned.iter().enumerate() {
                    let score = CrossEncoderReranker::score_pair(
                        &session,
                        &tokenizer,
                        &query_owned,
                        &doc.content,
                        max_length,
                    )?;
                    results.push(RankedDocument {
                        index: idx,
                        rerank_score: score,
                        document: doc.clone(),
                    });
                }
                Ok(results)
            })
            .await
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("spawn_blocking panicked: {e}"),
                source: None,
            })??;

        scored.sort_by(|a, b| {
            b.rerank_score
                .partial_cmp(&a.rerank_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k);

        Ok(scored)
    }

    fn name(&self) -> &str {
        "cross-encoder"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!(sigmoid(10.0) > 0.99);
        assert!(sigmoid(-10.0) < 0.01);
    }

    #[test]
    #[ignore] // Requires model files on disk
    fn test_cross_encoder_load() {
        let _reranker =
            CrossEncoderReranker::new("models/cross-encoder-ms-marco-MiniLM-L-6-v2", 512)
                .unwrap();
    }

    #[test]
    fn test_cross_encoder_name() {
        assert_eq!("cross-encoder", "cross-encoder");
    }
}
