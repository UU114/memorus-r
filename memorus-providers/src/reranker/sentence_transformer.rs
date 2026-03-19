//! Sentence-Transformer cosine reranker backend.
//!
//! Re-uses an existing `Embedder` instance to embed the query and each
//! document, then ranks by cosine similarity. Faster but less accurate
//! than a dedicated cross-encoder model.
//! Requires the `onnx-reranker` feature flag.

use async_trait::async_trait;
use memorus_core::error::Result;
use memorus_core::traits::{Embedder, MemoryAction};
use std::sync::Arc;

use super::{Document, RankedDocument, Reranker};

/// Reranker that computes cosine similarity between query and document
/// embeddings produced by any `Embedder` implementation.
pub struct SentenceTransformerReranker {
    embedder: Arc<dyn Embedder>,
}

impl SentenceTransformerReranker {
    /// Create a new cosine reranker wrapping an existing embedder.
    pub fn new(embedder: Arc<dyn Embedder>) -> Self {
        Self { embedder }
    }
}

#[async_trait]
impl Reranker for SentenceTransformerReranker {
    async fn rerank(
        &self,
        query: &str,
        documents: &[Document],
        top_k: usize,
    ) -> Result<Vec<RankedDocument>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }

        // Embed query
        let query_vec = self
            .embedder
            .embed(query, Some(MemoryAction::Search))
            .await?;

        // Embed all documents in batch
        let doc_texts: Vec<&str> = documents.iter().map(|d| d.content.as_str()).collect();
        let doc_vecs = self
            .embedder
            .embed_batch(&doc_texts, Some(MemoryAction::Search))
            .await?;

        // Score by cosine similarity
        let mut scored: Vec<RankedDocument> = documents
            .iter()
            .enumerate()
            .map(|(idx, doc)| {
                let score = cosine_similarity(&query_vec, &doc_vecs[idx]);
                RankedDocument {
                    index: idx,
                    rerank_score: score,
                    document: doc.clone(),
                }
            })
            .collect();

        scored.sort_by(|a, b| {
            b.rerank_score
                .partial_cmp(&a.rerank_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k);

        Ok(scored)
    }

    fn name(&self) -> &str {
        "sentence-transformer"
    }
}

/// Cosine similarity between two vectors.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom > 0.0 {
        dot / denom
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use memorus_core::traits::MockEmbedder;

    #[test]
    fn test_cosine_similarity_identical() {
        let a = vec![1.0, 2.0, 3.0];
        let score = cosine_similarity(&a, &a);
        assert!((score - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        let score = cosine_similarity(&a, &b);
        assert!(score.abs() < 1e-5);
    }

    #[test]
    fn test_cosine_similarity_opposite() {
        let a = vec![1.0, 0.0];
        let b = vec![-1.0, 0.0];
        let score = cosine_similarity(&a, &b);
        assert!((score - (-1.0)).abs() < 1e-5);
    }

    #[test]
    fn test_cosine_similarity_empty() {
        let a: Vec<f32> = vec![];
        let b: Vec<f32> = vec![];
        assert_eq!(cosine_similarity(&a, &b), 0.0);
    }

    #[test]
    fn test_cosine_similarity_mismatched_len() {
        let a = vec![1.0, 2.0];
        let b = vec![1.0];
        assert_eq!(cosine_similarity(&a, &b), 0.0);
    }

    fn make_doc(id: &str, content: &str) -> Document {
        Document {
            id: id.to_string(),
            content: content.to_string(),
            metadata: std::collections::HashMap::new(),
            original_score: 0.5,
        }
    }

    #[tokio::test]
    async fn test_sentence_transformer_rerank_empty() {
        let embedder = Arc::new(MockEmbedder::new(64));
        let reranker = SentenceTransformerReranker::new(embedder);
        let result = reranker.rerank("query", &[], 5).await.unwrap();
        assert!(result.is_empty());
    }

    #[tokio::test]
    async fn test_sentence_transformer_rerank_basic() {
        let embedder = Arc::new(MockEmbedder::new(64));
        let reranker = SentenceTransformerReranker::new(embedder);

        let docs = vec![
            make_doc("1", "hello world"),
            make_doc("2", "foo bar baz"),
            make_doc("3", "hello universe"),
        ];
        let result = reranker.rerank("hello world", &docs, 2).await.unwrap();

        // Should return top 2
        assert_eq!(result.len(), 2);
        // The identical text should have the highest cosine similarity
        assert_eq!(result[0].document.id, "1");
    }

    #[tokio::test]
    async fn test_sentence_transformer_name() {
        let embedder = Arc::new(MockEmbedder::new(64));
        let reranker = SentenceTransformerReranker::new(embedder);
        assert_eq!(reranker.name(), "sentence-transformer");
    }
}
