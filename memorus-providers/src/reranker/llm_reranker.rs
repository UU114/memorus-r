//! LLM-based reranker backend.
//!
//! Prompts an LLM provider to score each (query, document) pair for relevance
//! on a 0-10 scale, then normalises to [0, 1]. Falls back to the
//! [`ZeroEntropyReranker`] when the LLM call fails.
//! Requires the `llm-reranker` feature flag.

use async_trait::async_trait;
use memorus_core::error::Result;
use memorus_core::traits::{LlmProvider, Message};
use std::sync::Arc;
use tracing::warn;

use super::zero_entropy::ZeroEntropyReranker;
use super::{Document, RankedDocument, Reranker};

/// Reranker that uses an LLM to assess document relevance.
pub struct LlmReranker {
    llm_provider: Arc<dyn LlmProvider>,
    fallback: ZeroEntropyReranker,
}

impl LlmReranker {
    /// Create a new LLM reranker wrapping the given provider.
    pub fn new(llm_provider: Arc<dyn LlmProvider>) -> Self {
        Self {
            llm_provider,
            fallback: ZeroEntropyReranker::new(),
        }
    }

    /// Build a scoring prompt for a single (query, document) pair.
    fn build_prompt(query: &str, document: &str) -> String {
        format!(
            "You are a relevance scoring assistant. Score how relevant the following document is to the query.\n\
             Respond with ONLY a single integer from 0 to 10, where 0 means completely irrelevant and 10 means perfectly relevant.\n\n\
             Query: {query}\n\n\
             Document: {document}\n\n\
             Score (0-10):"
        )
    }

    /// Parse a score from LLM text output. Extracts the first integer found.
    fn parse_score(text: &str) -> Option<f32> {
        // Look for a number 0-10 in the response
        for word in text.split_whitespace() {
            let cleaned: String = word.chars().filter(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = cleaned.parse::<u32>() {
                if n <= 10 {
                    return Some(n as f32 / 10.0);
                }
            }
        }
        None
    }
}

#[async_trait]
impl Reranker for LlmReranker {
    async fn rerank(
        &self,
        query: &str,
        documents: &[Document],
        top_k: usize,
    ) -> Result<Vec<RankedDocument>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }

        let mut scored: Vec<RankedDocument> = Vec::with_capacity(documents.len());
        let mut any_failed = false;

        for (idx, doc) in documents.iter().enumerate() {
            let prompt = Self::build_prompt(query, &doc.content);
            let messages = vec![Message::user(prompt)];

            match self
                .llm_provider
                .generate_response(&messages, None, None)
                .await
            {
                Ok(response) => {
                    let text = match &response {
                        memorus_core::traits::LlmResponse::Text(t) => t.clone(),
                        memorus_core::traits::LlmResponse::ToolCalls(_) => String::new(),
                    };
                    let score = Self::parse_score(&text).unwrap_or(0.5);
                    scored.push(RankedDocument {
                        index: idx,
                        rerank_score: score,
                        document: doc.clone(),
                    });
                }
                Err(e) => {
                    warn!("LLM reranker failed for document {idx}, falling back: {e}");
                    any_failed = true;
                    break;
                }
            }
        }

        // If any LLM call failed, fall back entirely to zero-entropy
        if any_failed {
            warn!("LLM reranker degrading to zero-entropy fallback");
            return self.fallback.rerank(query, documents, top_k).await;
        }

        scored.sort_by(|a, b| {
            b.rerank_score
                .partial_cmp(&a.rerank_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k);

        Ok(scored)
    }

    fn name(&self) -> &str {
        "llm"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use memorus_core::error::MemoryError;
    use memorus_core::traits::{
        LlmProvider, LlmResponse, Message, ToolChoice, ToolDefinition,
    };
    use std::collections::HashMap;

    /// Local mock LLM provider for tests (the core mock is #[cfg(test)] only).
    struct MockLlm {
        response: String,
        should_fail: bool,
    }

    impl MockLlm {
        fn ok(response: &str) -> Self {
            Self {
                response: response.to_string(),
                should_fail: false,
            }
        }

        fn failing() -> Self {
            Self {
                response: String::new(),
                should_fail: true,
            }
        }
    }

    #[async_trait]
    impl LlmProvider for MockLlm {
        async fn generate_response(
            &self,
            _messages: &[Message],
            _tools: Option<&[ToolDefinition]>,
            _tool_choice: Option<ToolChoice>,
        ) -> memorus_core::error::Result<LlmResponse> {
            if self.should_fail {
                return Err(MemoryError::LlmError {
                    source: None,
                    message: "mock failure".to_string(),
                });
            }
            Ok(LlmResponse::Text(self.response.clone()))
        }

        fn model(&self) -> &str {
            "mock"
        }
    }

    fn make_doc(id: &str, content: &str) -> Document {
        Document {
            id: id.to_string(),
            content: content.to_string(),
            metadata: HashMap::new(),
            original_score: 0.5,
        }
    }

    #[test]
    fn test_parse_score_valid() {
        assert_eq!(LlmReranker::parse_score("8"), Some(0.8));
        assert_eq!(LlmReranker::parse_score("10"), Some(1.0));
        assert_eq!(LlmReranker::parse_score("0"), Some(0.0));
        assert_eq!(LlmReranker::parse_score("Score: 7"), Some(0.7));
    }

    #[test]
    fn test_parse_score_with_noise() {
        assert_eq!(LlmReranker::parse_score("I would rate this a 9 out of 10"), Some(0.9));
    }

    #[test]
    fn test_parse_score_invalid() {
        assert_eq!(LlmReranker::parse_score("no number here"), None);
        assert_eq!(LlmReranker::parse_score(""), None);
    }

    #[test]
    fn test_parse_score_out_of_range() {
        assert_eq!(LlmReranker::parse_score("99"), None);
    }

    #[test]
    fn test_build_prompt() {
        let prompt = LlmReranker::build_prompt("rust async", "Rust has async/await support");
        assert!(prompt.contains("rust async"));
        assert!(prompt.contains("Rust has async/await support"));
        assert!(prompt.contains("Score (0-10):"));
    }

    #[tokio::test]
    async fn test_llm_reranker_basic() {
        let mock = MockLlm::ok("8");
        let reranker = LlmReranker::new(Arc::new(mock));

        let docs = vec![
            make_doc("1", "relevant document"),
            make_doc("2", "another document"),
        ];
        let result = reranker.rerank("test query", &docs, 2).await.unwrap();
        assert_eq!(result.len(), 2);
        for r in &result {
            assert!((r.rerank_score - 0.8).abs() < 1e-6);
        }
    }

    #[tokio::test]
    async fn test_llm_reranker_empty() {
        let mock = MockLlm::ok("5");
        let reranker = LlmReranker::new(Arc::new(mock));
        let result = reranker.rerank("query", &[], 5).await.unwrap();
        assert!(result.is_empty());
    }

    #[tokio::test]
    async fn test_llm_reranker_fallback_on_failure() {
        let mock = MockLlm::failing();
        let reranker = LlmReranker::new(Arc::new(mock));

        let docs = vec![
            make_doc("1", "test document one"),
            make_doc("2", "test document two"),
        ];
        let result = reranker.rerank("test", &docs, 2).await.unwrap();
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_llm_reranker_name() {
        let mock = MockLlm::ok("5");
        let reranker = LlmReranker::new(Arc::new(mock));
        assert_eq!(reranker.name(), "llm");
    }
}
