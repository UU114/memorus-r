//! Cohere Rerank API backend.
//!
//! Uses the Cohere v2 rerank endpoint to score query-document pairs.
//! Requires the `cohere-reranker` feature flag and a valid API key.

use async_trait::async_trait;
use memorus_core::error::{MemoryError, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};

use super::{Document, RankedDocument, Reranker};

/// Reranker backed by the Cohere Rerank API.
pub struct CohereReranker {
    client: Client,
    api_key: String,
    model: String,
    base_url: String,
}

impl CohereReranker {
    /// Create a new Cohere reranker with the given API key and model.
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            api_key: api_key.into(),
            model: model.into(),
            base_url: "https://api.cohere.com".to_string(),
        }
    }

    /// Override the base URL (useful for testing or proxying).
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }
}

// ---------------------------------------------------------------------------
// API request/response types
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct CohereRerankRequest {
    model: String,
    query: String,
    documents: Vec<String>,
    top_n: usize,
}

#[derive(Deserialize)]
struct CohereRerankResponse {
    results: Vec<CohereRerankResult>,
}

#[derive(Deserialize)]
struct CohereRerankResult {
    index: usize,
    relevance_score: f64,
}

#[derive(Deserialize)]
struct CohereErrorResponse {
    message: Option<String>,
}

#[async_trait]
impl Reranker for CohereReranker {
    async fn rerank(
        &self,
        query: &str,
        documents: &[Document],
        top_k: usize,
    ) -> Result<Vec<RankedDocument>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }

        let doc_texts: Vec<String> = documents.iter().map(|d| d.content.clone()).collect();

        let request = CohereRerankRequest {
            model: self.model.clone(),
            query: query.to_string(),
            documents: doc_texts,
            top_n: top_k,
        };

        let url = format!("{}/v2/rerank", self.base_url);
        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&request)
            .send()
            .await
            .map_err(|e| MemoryError::LlmError {
                source: Some(Box::new(e)),
                message: "Cohere rerank API request failed".to_string(),
            })?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            let detail = serde_json::from_str::<CohereErrorResponse>(&body)
                .ok()
                .and_then(|e| e.message)
                .unwrap_or(body);
            return Err(MemoryError::LlmError {
                source: None,
                message: format!("Cohere rerank API returned {status}: {detail}"),
            });
        }

        let cohere_response: CohereRerankResponse =
            response.json().await.map_err(|e| MemoryError::LlmError {
                source: Some(Box::new(e)),
                message: "Failed to parse Cohere rerank response".to_string(),
            })?;

        let ranked: Vec<RankedDocument> = cohere_response
            .results
            .into_iter()
            .filter_map(|r| {
                documents.get(r.index).map(|doc| RankedDocument {
                    index: r.index,
                    rerank_score: r.relevance_score as f32,
                    document: doc.clone(),
                })
            })
            .collect();

        Ok(ranked)
    }

    fn name(&self) -> &str {
        "cohere"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cohere_reranker_name() {
        let reranker = CohereReranker::new("test-key", "rerank-v3.5");
        assert_eq!(reranker.name(), "cohere");
    }

    #[test]
    fn test_cohere_reranker_custom_base_url() {
        let reranker = CohereReranker::new("key", "model")
            .with_base_url("http://localhost:8080");
        assert_eq!(reranker.base_url, "http://localhost:8080");
    }

    #[tokio::test]
    async fn test_cohere_rerank_empty_docs() {
        let reranker = CohereReranker::new("test-key", "rerank-v3.5");
        let result = reranker.rerank("query", &[], 5).await.unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn test_cohere_request_serialization() {
        let req = CohereRerankRequest {
            model: "rerank-v3.5".to_string(),
            query: "test query".to_string(),
            documents: vec!["doc one".to_string(), "doc two".to_string()],
            top_n: 2,
        };
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["model"], "rerank-v3.5");
        assert_eq!(json["query"], "test query");
        assert_eq!(json["top_n"], 2);
        assert_eq!(json["documents"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn test_cohere_response_deserialization() {
        let json = r#"{
            "results": [
                {"index": 1, "relevance_score": 0.95},
                {"index": 0, "relevance_score": 0.72}
            ]
        }"#;
        let resp: CohereRerankResponse = serde_json::from_str(json).unwrap();
        assert_eq!(resp.results.len(), 2);
        assert_eq!(resp.results[0].index, 1);
        assert!((resp.results[0].relevance_score - 0.95).abs() < 1e-6);
    }
}
