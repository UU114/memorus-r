//! MultiPoolRetriever: combines multiple StorageBackend instances for parallel search.
//!
//! Searches all available backends concurrently with per-backend timeouts.
//! Backends that are unavailable, fail, or timeout are gracefully degraded
//! (warning logged, empty results returned).

use std::sync::Arc;
use std::time::Duration;

use futures::future::join_all;
use tokio::time::timeout;
use tracing::warn;

use crate::storage_backend::{StorageBackend, TeamSearchResult};

/// Default timeout per backend search (milliseconds).
const BACKEND_TIMEOUT_MS: u64 = 50;

/// Result from a single backend, tagged with backend name.
#[derive(Debug)]
pub struct BackendResults {
    /// Name of the backend that produced these results.
    pub backend_name: String,
    /// Search results from this backend.
    pub results: Vec<TeamSearchResult>,
}

/// Combines multiple StorageBackend instances for parallel search.
pub struct MultiPoolRetriever {
    backends: Vec<Arc<dyn StorageBackend>>,
    timeout_ms: u64,
}

impl MultiPoolRetriever {
    /// Create a new empty MultiPoolRetriever with default timeout.
    pub fn new() -> Self {
        Self {
            backends: Vec::new(),
            timeout_ms: BACKEND_TIMEOUT_MS,
        }
    }

    /// Set custom timeout per backend (in milliseconds).
    pub fn with_timeout(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    /// Register an additional StorageBackend.
    pub fn add_backend(&mut self, backend: Arc<dyn StorageBackend>) {
        self.backends.push(backend);
    }

    /// Number of registered backends.
    pub fn backend_count(&self) -> usize {
        self.backends.len()
    }

    /// Search all available backends in parallel, collecting results.
    ///
    /// - Backends where `is_available()` returns false are skipped.
    /// - Backends that fail or timeout produce a warning log and empty results.
    /// - Returns results grouped by backend name.
    pub async fn search_all(&self, query: &str, top_k: usize) -> Vec<BackendResults> {
        let timeout_duration = Duration::from_millis(self.timeout_ms);

        let futures: Vec<_> = self
            .backends
            .iter()
            .filter(|b| b.is_available())
            .map(|backend| {
                let backend = Arc::clone(backend);
                let query = query.to_string();
                async move {
                    let name = backend.name().to_string();
                    match timeout(timeout_duration, backend.search(&query, top_k)).await {
                        Ok(Ok(results)) => BackendResults {
                            backend_name: name,
                            results,
                        },
                        Ok(Err(e)) => {
                            warn!(
                                backend = %name,
                                error = %e,
                                "Backend search failed, returning empty results"
                            );
                            BackendResults {
                                backend_name: name,
                                results: Vec::new(),
                            }
                        }
                        Err(_) => {
                            warn!(
                                backend = %name,
                                timeout_ms = self.timeout_ms,
                                "Backend search timed out, returning empty results"
                            );
                            BackendResults {
                                backend_name: name,
                                results: Vec::new(),
                            }
                        }
                    }
                }
            })
            .collect();

        join_all(futures).await
    }
}

impl Default for MultiPoolRetriever {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage_backend::TeamSearchResult;
    use async_trait::async_trait;
    use memorus_core::error::MemoryError;
    use memorus_core::models::bullet::BulletMetadata;

    /// Mock backend for testing.
    struct MockBackend {
        name: String,
        available: bool,
        results: Vec<TeamSearchResult>,
        should_fail: bool,
    }

    impl MockBackend {
        fn new(name: &str) -> Self {
            Self {
                name: name.to_string(),
                available: true,
                results: Vec::new(),
                should_fail: false,
            }
        }

        fn with_results(mut self, results: Vec<TeamSearchResult>) -> Self {
            self.results = results;
            self
        }

        fn unavailable(mut self) -> Self {
            self.available = false;
            self
        }

        fn failing(mut self) -> Self {
            self.should_fail = true;
            self
        }
    }

    #[async_trait]
    impl StorageBackend for MockBackend {
        async fn search(
            &self,
            _query: &str,
            _top_k: usize,
        ) -> Result<Vec<TeamSearchResult>, MemoryError> {
            if self.should_fail {
                return Err(MemoryError::TeamError {
                    message: format!("Backend '{}' failed", self.name),
                });
            }
            Ok(self.results.clone())
        }

        fn name(&self) -> &str {
            &self.name
        }

        fn is_available(&self) -> bool {
            self.available
        }
    }

    /// Helper to create a TeamSearchResult with given content and score.
    fn make_result(content: &str, score: f64) -> TeamSearchResult {
        TeamSearchResult {
            bullet: BulletMetadata::new(content.to_string()),
            score,
        }
    }

    #[tokio::test]
    async fn test_search_all_no_backends() {
        let retriever = MultiPoolRetriever::new();
        let results = retriever.search_all("query", 10).await;
        assert!(results.is_empty());
    }

    #[tokio::test]
    async fn test_search_all_single_backend() {
        let mut retriever = MultiPoolRetriever::new();
        let backend = MockBackend::new("test-backend").with_results(vec![
            make_result("result 1", 0.9),
            make_result("result 2", 0.8),
        ]);
        retriever.add_backend(Arc::new(backend));

        let results = retriever.search_all("query", 10).await;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].backend_name, "test-backend");
        assert_eq!(results[0].results.len(), 2);
        assert_eq!(results[0].results[0].bullet.content, "result 1");
        assert!((results[0].results[0].score - 0.9).abs() < f64::EPSILON);
    }

    #[tokio::test]
    async fn test_search_all_multiple_backends() {
        let mut retriever = MultiPoolRetriever::new();

        let backend_a = MockBackend::new("backend-a").with_results(vec![
            make_result("a-1", 0.95),
        ]);
        let backend_b = MockBackend::new("backend-b").with_results(vec![
            make_result("b-1", 0.7),
            make_result("b-2", 0.6),
        ]);

        retriever.add_backend(Arc::new(backend_a));
        retriever.add_backend(Arc::new(backend_b));

        let results = retriever.search_all("query", 10).await;
        assert_eq!(results.len(), 2);

        // Results are returned in registration order.
        assert_eq!(results[0].backend_name, "backend-a");
        assert_eq!(results[0].results.len(), 1);
        assert_eq!(results[1].backend_name, "backend-b");
        assert_eq!(results[1].results.len(), 2);
    }

    #[tokio::test]
    async fn test_search_all_skips_unavailable() {
        let mut retriever = MultiPoolRetriever::new();

        let backend_ok = MockBackend::new("available").with_results(vec![
            make_result("ok", 0.9),
        ]);
        let backend_down = MockBackend::new("unavailable")
            .with_results(vec![make_result("should-not-appear", 1.0)])
            .unavailable();

        retriever.add_backend(Arc::new(backend_ok));
        retriever.add_backend(Arc::new(backend_down));

        let results = retriever.search_all("query", 10).await;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].backend_name, "available");
    }

    #[tokio::test]
    async fn test_search_all_graceful_failure() {
        let mut retriever = MultiPoolRetriever::new();

        let backend_ok = MockBackend::new("good").with_results(vec![
            make_result("good-result", 0.8),
        ]);
        let backend_fail = MockBackend::new("bad").failing();

        retriever.add_backend(Arc::new(backend_ok));
        retriever.add_backend(Arc::new(backend_fail));

        let results = retriever.search_all("query", 10).await;
        assert_eq!(results.len(), 2);

        // Good backend returns its results.
        assert_eq!(results[0].backend_name, "good");
        assert_eq!(results[0].results.len(), 1);
        assert_eq!(results[0].results[0].bullet.content, "good-result");

        // Failed backend returns empty results (not an error).
        assert_eq!(results[1].backend_name, "bad");
        assert!(results[1].results.is_empty());
    }

    #[tokio::test]
    async fn test_backend_count() {
        let mut retriever = MultiPoolRetriever::new();
        assert_eq!(retriever.backend_count(), 0);

        retriever.add_backend(Arc::new(MockBackend::new("a")));
        assert_eq!(retriever.backend_count(), 1);

        retriever.add_backend(Arc::new(MockBackend::new("b")));
        assert_eq!(retriever.backend_count(), 2);
    }

    #[tokio::test]
    async fn test_with_timeout() {
        let retriever = MultiPoolRetriever::new().with_timeout(100);
        assert_eq!(retriever.timeout_ms, 100);
    }

    #[tokio::test]
    async fn test_default_impl() {
        let retriever = MultiPoolRetriever::default();
        assert_eq!(retriever.backend_count(), 0);
        assert_eq!(retriever.timeout_ms, BACKEND_TIMEOUT_MS);
    }

    #[tokio::test]
    async fn test_search_all_all_unavailable() {
        let mut retriever = MultiPoolRetriever::new();
        retriever.add_backend(Arc::new(MockBackend::new("a").unavailable()));
        retriever.add_backend(Arc::new(MockBackend::new("b").unavailable()));

        let results = retriever.search_all("query", 5).await;
        assert!(results.is_empty());
    }

    #[tokio::test]
    async fn test_search_all_all_fail() {
        let mut retriever = MultiPoolRetriever::new();
        retriever.add_backend(Arc::new(MockBackend::new("fail-a").failing()));
        retriever.add_backend(Arc::new(MockBackend::new("fail-b").failing()));

        let results = retriever.search_all("query", 5).await;
        assert_eq!(results.len(), 2);
        assert!(results[0].results.is_empty());
        assert!(results[1].results.is_empty());
    }
}
