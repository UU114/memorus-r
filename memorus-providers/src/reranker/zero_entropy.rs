//! Zero Entropy Reranker: a zero-external-dependency reranker combining
//! token overlap, TF-IDF scoring, and position boost.
//!
//! This backend is always available regardless of feature flags and serves
//! as the default fallback reranker.

use async_trait::async_trait;
use memorus_core::error::Result;
use std::collections::{HashMap, HashSet};

use super::{Document, RankedDocument, Reranker};

/// Zero-dependency reranker using token overlap, TF-IDF, and position boost.
///
/// Final score for each document:
///   `alpha * overlap + beta * tfidf + gamma * position_boost`
///
/// Default weights: alpha=0.3, beta=0.5, gamma=0.2
pub struct ZeroEntropyReranker {
    /// Weight for token overlap score.
    alpha: f32,
    /// Weight for TF-IDF score.
    beta: f32,
    /// Weight for position boost (earlier documents get a higher boost).
    gamma: f32,
}

impl ZeroEntropyReranker {
    /// Create a new instance with default weights (0.3, 0.5, 0.2).
    pub fn new() -> Self {
        Self {
            alpha: 0.3,
            beta: 0.5,
            gamma: 0.2,
        }
    }

    /// Override the token overlap weight.
    pub fn with_alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    /// Override the TF-IDF weight.
    pub fn with_beta(mut self, beta: f32) -> Self {
        self.beta = beta;
        self
    }

    /// Override the position boost weight.
    pub fn with_gamma(mut self, gamma: f32) -> Self {
        self.gamma = gamma;
        self
    }
}

impl Default for ZeroEntropyReranker {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Reranker for ZeroEntropyReranker {
    async fn rerank(
        &self,
        query: &str,
        documents: &[Document],
        top_k: usize,
    ) -> Result<Vec<RankedDocument>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }

        let query_tokens = tokenize(query);
        let query_token_set: HashSet<&str> = query_tokens.iter().map(|s| s.as_str()).collect();

        // Build corpus document frequency (DF) for TF-IDF
        let doc_token_lists: Vec<Vec<String>> =
            documents.iter().map(|d| tokenize(&d.content)).collect();
        let num_docs = documents.len() as f32;
        let df = compute_document_frequency(&doc_token_lists);

        let mut scored: Vec<RankedDocument> = documents
            .iter()
            .enumerate()
            .map(|(idx, doc)| {
                let doc_tokens = &doc_token_lists[idx];
                let overlap = token_overlap_score(&query_token_set, doc_tokens);
                let tfidf = tfidf_score(&query_tokens, doc_tokens, &df, num_docs);
                let pos_boost = position_boost(idx, documents.len());

                let score = self.alpha * overlap + self.beta * tfidf + self.gamma * pos_boost;

                RankedDocument {
                    index: idx,
                    rerank_score: score,
                    document: doc.clone(),
                }
            })
            .collect();

        // Sort descending by rerank_score
        scored.sort_by(|a, b| {
            b.rerank_score
                .partial_cmp(&a.rerank_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        scored.truncate(top_k);
        Ok(scored)
    }

    fn name(&self) -> &str {
        "zero-entropy"
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Simple whitespace + punctuation tokenizer.
/// Lowercases, strips common punctuation, removes empty tokens.
pub(crate) fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | '.' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}'))
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}

/// Compute document frequency: how many documents each token appears in.
fn compute_document_frequency(doc_token_lists: &[Vec<String>]) -> HashMap<String, u32> {
    let mut df: HashMap<String, u32> = HashMap::new();
    for tokens in doc_token_lists {
        let unique: HashSet<&str> = tokens.iter().map(|s| s.as_str()).collect();
        for token in unique {
            *df.entry(token.to_string()).or_insert(0) += 1;
        }
    }
    df
}

/// Fraction of query tokens that appear in the document.
fn token_overlap_score(query_tokens: &HashSet<&str>, doc_tokens: &[String]) -> f32 {
    if query_tokens.is_empty() {
        return 0.0;
    }
    let doc_set: HashSet<&str> = doc_tokens.iter().map(|s| s.as_str()).collect();
    let intersection = query_tokens.intersection(&doc_set).count();
    intersection as f32 / query_tokens.len() as f32
}

/// TF-IDF cosine similarity between query and document.
fn tfidf_score(
    query_tokens: &[String],
    doc_tokens: &[String],
    df: &HashMap<String, u32>,
    num_docs: f32,
) -> f32 {
    if query_tokens.is_empty() || doc_tokens.is_empty() {
        return 0.0;
    }

    // TF for document
    let mut doc_tf: HashMap<&str, f32> = HashMap::new();
    for t in doc_tokens {
        *doc_tf.entry(t.as_str()).or_insert(0.0) += 1.0;
    }
    let doc_len = doc_tokens.len() as f32;
    for v in doc_tf.values_mut() {
        *v /= doc_len;
    }

    // TF for query
    let mut query_tf: HashMap<&str, f32> = HashMap::new();
    for t in query_tokens {
        *query_tf.entry(t.as_str()).or_insert(0.0) += 1.0;
    }
    let query_len = query_tokens.len() as f32;
    for v in query_tf.values_mut() {
        *v /= query_len;
    }

    // Collect all terms
    let mut all_terms: HashSet<&str> = HashSet::new();
    all_terms.extend(query_tf.keys());
    all_terms.extend(doc_tf.keys());

    // Compute TF-IDF vectors and cosine similarity
    let mut dot = 0.0_f32;
    let mut norm_q = 0.0_f32;
    let mut norm_d = 0.0_f32;

    for term in all_terms {
        let idf = {
            let d = df.get(term).copied().unwrap_or(0) as f32;
            if d > 0.0 {
                (num_docs / d).ln() + 1.0
            } else {
                1.0
            }
        };
        let q_tfidf = query_tf.get(term).copied().unwrap_or(0.0) * idf;
        let d_tfidf = doc_tf.get(term).copied().unwrap_or(0.0) * idf;

        dot += q_tfidf * d_tfidf;
        norm_q += q_tfidf * q_tfidf;
        norm_d += d_tfidf * d_tfidf;
    }

    let denom = norm_q.sqrt() * norm_d.sqrt();
    if denom > 0.0 {
        dot / denom
    } else {
        0.0
    }
}

/// Position boost: earlier documents (lower index) get a higher score.
/// Returns a value in [0, 1].
fn position_boost(index: usize, total: usize) -> f32 {
    if total <= 1 {
        return 1.0;
    }
    1.0 - (index as f32 / (total - 1) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenize_basic() {
        let tokens = tokenize("Hello, World! This is a test.");
        assert_eq!(tokens, vec!["hello", "world", "this", "is", "a", "test"]);
    }

    #[test]
    fn test_tokenize_empty() {
        let tokens = tokenize("");
        assert!(tokens.is_empty());
    }

    #[test]
    fn test_tokenize_punctuation() {
        let tokens = tokenize("foo-bar baz_qux (test)");
        // hyphen and underscore are not split chars
        assert!(tokens.contains(&"foo-bar".to_string()));
        assert!(tokens.contains(&"baz_qux".to_string()));
        assert!(tokens.contains(&"test".to_string()));
    }

    #[test]
    fn test_token_overlap_identical() {
        let query_tokens: HashSet<&str> = ["hello", "world"].into();
        let doc_tokens = vec!["hello".to_string(), "world".to_string()];
        let score = token_overlap_score(&query_tokens, &doc_tokens);
        assert!((score - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_token_overlap_partial() {
        let query_tokens: HashSet<&str> = ["hello", "world", "test"].into();
        let doc_tokens = vec!["hello".to_string(), "foo".to_string()];
        let score = token_overlap_score(&query_tokens, &doc_tokens);
        assert!((score - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_token_overlap_none() {
        let query_tokens: HashSet<&str> = ["hello", "world"].into();
        let doc_tokens = vec!["foo".to_string(), "bar".to_string()];
        let score = token_overlap_score(&query_tokens, &doc_tokens);
        assert!((score - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_token_overlap_empty_query() {
        let query_tokens: HashSet<&str> = HashSet::new();
        let doc_tokens = vec!["foo".to_string()];
        let score = token_overlap_score(&query_tokens, &doc_tokens);
        assert!((score - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_tfidf_identical_docs() {
        let query = vec!["hello".to_string(), "world".to_string()];
        let doc = vec!["hello".to_string(), "world".to_string()];
        let mut df = HashMap::new();
        df.insert("hello".to_string(), 1);
        df.insert("world".to_string(), 1);
        let score = tfidf_score(&query, &doc, &df, 2.0);
        // Should be positive
        assert!(score > 0.0);
    }

    #[test]
    fn test_tfidf_no_overlap() {
        let query = vec!["hello".to_string()];
        let doc = vec!["world".to_string()];
        let mut df = HashMap::new();
        df.insert("hello".to_string(), 1);
        df.insert("world".to_string(), 1);
        let score = tfidf_score(&query, &doc, &df, 2.0);
        assert!((score - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_tfidf_empty() {
        let query: Vec<String> = vec![];
        let doc = vec!["world".to_string()];
        let df = HashMap::new();
        let score = tfidf_score(&query, &doc, &df, 1.0);
        assert!((score - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_position_boost_first() {
        let boost = position_boost(0, 5);
        assert!((boost - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_position_boost_last() {
        let boost = position_boost(4, 5);
        assert!((boost - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_position_boost_middle() {
        let boost = position_boost(2, 5);
        assert!((boost - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_position_boost_single() {
        let boost = position_boost(0, 1);
        assert!((boost - 1.0).abs() < 1e-6);
    }

    fn make_doc(id: &str, content: &str, score: f32) -> Document {
        Document {
            id: id.to_string(),
            content: content.to_string(),
            metadata: std::collections::HashMap::new(),
            original_score: score,
        }
    }

    #[tokio::test]
    async fn test_rerank_empty() {
        let reranker = ZeroEntropyReranker::new();
        let result = reranker.rerank("query", &[], 5).await.unwrap();
        assert!(result.is_empty());
    }

    #[tokio::test]
    async fn test_rerank_single_doc() {
        let reranker = ZeroEntropyReranker::new();
        let docs = vec![make_doc("1", "hello world", 0.9)];
        let result = reranker.rerank("hello", &docs, 5).await.unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].document.id, "1");
        assert!(result[0].rerank_score > 0.0);
    }

    #[tokio::test]
    async fn test_rerank_relevance_ordering() {
        let reranker = ZeroEntropyReranker::new();
        let docs = vec![
            make_doc("1", "cats and dogs are pets", 0.8),
            make_doc("2", "rust programming language", 0.9),
            make_doc("3", "rust is a systems programming language for performance", 0.7),
        ];
        let result = reranker
            .rerank("rust programming", &docs, 3)
            .await
            .unwrap();

        // Documents about "rust programming" should rank higher than "cats and dogs"
        assert_eq!(result.len(), 3);
        let cat_idx = result.iter().position(|r| r.document.id == "1").unwrap();
        let rust_idx = result.iter().position(|r| r.document.id == "2").unwrap();
        assert!(
            rust_idx < cat_idx,
            "rust doc should rank above cats doc"
        );
    }

    #[tokio::test]
    async fn test_rerank_top_k_truncation() {
        let reranker = ZeroEntropyReranker::new();
        let docs: Vec<Document> = (0..10)
            .map(|i| make_doc(&format!("{i}"), &format!("document number {i}"), 0.5))
            .collect();
        let result = reranker.rerank("document", &docs, 3).await.unwrap();
        assert_eq!(result.len(), 3);
    }

    #[tokio::test]
    async fn test_rerank_custom_weights() {
        let reranker = ZeroEntropyReranker::new()
            .with_alpha(1.0)
            .with_beta(0.0)
            .with_gamma(0.0);

        let docs = vec![
            make_doc("1", "exact match words", 0.5),
            make_doc("2", "completely unrelated content here", 0.5),
        ];
        let result = reranker
            .rerank("exact match words", &docs, 2)
            .await
            .unwrap();

        // With only overlap weight, exact match should score 1.0
        assert_eq!(result[0].document.id, "1");
        assert!(result[0].rerank_score > result[1].rerank_score);
    }

    #[test]
    fn test_name() {
        let reranker = ZeroEntropyReranker::new();
        assert_eq!(reranker.name(), "zero-entropy");
    }

    #[test]
    fn test_default() {
        let reranker = ZeroEntropyReranker::default();
        assert_eq!(reranker.alpha, 0.3);
        assert_eq!(reranker.beta, 0.5);
        assert_eq!(reranker.gamma, 0.2);
    }
}
