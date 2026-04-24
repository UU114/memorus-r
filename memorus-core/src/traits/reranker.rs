//! Reranker trait: relevance re-scoring for search results.
//!
//! The concrete backends live in `memorus-providers` (cohere, cross-encoder,
//! sentence-transformer, zero-entropy, llm). Keeping the trait in core lets
//! `MemoryCrudEngine` hold an `Option<Box<dyn Reranker>>` without taking a
//! dependency on providers.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

use crate::error::Result;

/// A document to be reranked.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    /// Unique identifier for the document.
    pub id: String,
    /// The text content to score against the query.
    pub content: String,
    /// Arbitrary metadata (preserved through reranking).
    #[serde(default)]
    pub metadata: HashMap<String, Value>,
    /// Score from the initial retrieval stage.
    pub original_score: f32,
}

/// A document after reranking, with its new score.
#[derive(Debug, Clone)]
pub struct RankedDocument {
    /// Index in the original input slice.
    pub index: usize,
    /// Relevance score assigned by the reranker.
    pub rerank_score: f32,
    /// The original document.
    pub document: Document,
}

/// Unified reranker abstraction.
///
/// Given a query and a list of documents from an initial retrieval pass,
/// score each document and return the top-k most relevant ones in
/// descending relevance order.
#[async_trait]
pub trait Reranker: Send + Sync {
    /// Rerank `documents` by relevance to `query`, returning at most `top_k` results.
    async fn rerank(
        &self,
        query: &str,
        documents: &[Document],
        top_k: usize,
    ) -> Result<Vec<RankedDocument>>;

    /// Human-readable name of this reranker backend.
    fn name(&self) -> &str;
}

// ---------------------------------------------------------------------------
// MockReranker — test helper that reverses document order
// ---------------------------------------------------------------------------

/// A deterministic test reranker: returns documents in reverse input order
/// with scores `1.0, 0.9, 0.8, ...`.
///
/// Useful for asserting that reranking actually ran: if the initial retrieval
/// order was `[A, B, C]`, this produces `[C, B, A]`.
pub struct MockReranker;

impl MockReranker {
    pub fn new() -> Self {
        Self
    }
}

impl Default for MockReranker {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Reranker for MockReranker {
    async fn rerank(
        &self,
        _query: &str,
        documents: &[Document],
        top_k: usize,
    ) -> Result<Vec<RankedDocument>> {
        let take = top_k.min(documents.len());
        let out = documents
            .iter()
            .enumerate()
            .rev()
            .take(take)
            .enumerate()
            .map(|(new_rank, (orig_idx, doc))| RankedDocument {
                index: orig_idx,
                rerank_score: 1.0 - (new_rank as f32) * 0.1,
                document: doc.clone(),
            })
            .collect();
        Ok(out)
    }

    fn name(&self) -> &str {
        "mock"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(id: &str, score: f32) -> Document {
        Document {
            id: id.to_string(),
            content: format!("content {id}"),
            metadata: HashMap::new(),
            original_score: score,
        }
    }

    #[tokio::test]
    async fn mock_reranker_reverses_order() {
        let r = MockReranker::new();
        let docs = vec![doc("a", 0.9), doc("b", 0.8), doc("c", 0.7)];
        let ranked = r.rerank("q", &docs, 10).await.unwrap();
        assert_eq!(ranked.len(), 3);
        assert_eq!(ranked[0].document.id, "c");
        assert_eq!(ranked[1].document.id, "b");
        assert_eq!(ranked[2].document.id, "a");
    }

    #[tokio::test]
    async fn mock_reranker_respects_top_k() {
        let r = MockReranker::new();
        let docs = vec![doc("a", 0.9), doc("b", 0.8), doc("c", 0.7)];
        let ranked = r.rerank("q", &docs, 2).await.unwrap();
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].document.id, "c");
        assert_eq!(ranked[1].document.id, "b");
    }

    #[test]
    fn document_serde_roundtrip() {
        let d = doc("x", 0.5);
        let json = serde_json::to_string(&d).unwrap();
        let back: Document = serde_json::from_str(&json).unwrap();
        assert_eq!(back.id, "x");
        assert!((back.original_score - 0.5).abs() < 1e-6);
    }
}
