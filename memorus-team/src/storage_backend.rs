//! StorageBackend trait for pluggable team storage backends.
//!
//! Provides a unified async interface for searching team knowledge stores.
//! All team storage backends are read-only from the local perspective.

use async_trait::async_trait;
use memorus_core::error::MemoryError;
use memorus_core::models::bullet::BulletMetadata;

/// Result from a team storage backend search.
#[derive(Debug, Clone)]
pub struct TeamSearchResult {
    /// The bullet metadata.
    pub bullet: BulletMetadata,
    /// Relevance score from this backend (0.0 - 1.0).
    pub score: f64,
}

/// Trait for pluggable team storage backends.
///
/// Implementations provide read-only search over team knowledge stores.
/// Team storage is strictly read-only from the local perspective.
#[async_trait]
pub trait StorageBackend: Send + Sync {
    /// Search for relevant knowledge matching the query.
    async fn search(
        &self,
        query: &str,
        top_k: usize,
    ) -> Result<Vec<TeamSearchResult>, MemoryError>;

    /// Human-readable backend name (for logging/debugging).
    fn name(&self) -> &str;

    /// Whether this backend is currently available.
    fn is_available(&self) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyBackend {
        backend_name: String,
        available: bool,
    }

    #[async_trait]
    impl StorageBackend for DummyBackend {
        async fn search(
            &self,
            _query: &str,
            _top_k: usize,
        ) -> Result<Vec<TeamSearchResult>, MemoryError> {
            Ok(vec![])
        }

        fn name(&self) -> &str {
            &self.backend_name
        }

        fn is_available(&self) -> bool {
            self.available
        }
    }

    #[test]
    fn test_team_search_result_clone() {
        let bullet = BulletMetadata::new("test content".to_string());
        let result = TeamSearchResult {
            bullet,
            score: 0.85,
        };
        let cloned = result.clone();
        assert_eq!(cloned.bullet.content, "test content");
        assert!((cloned.score - 0.85).abs() < f64::EPSILON);
    }

    #[test]
    fn test_team_search_result_debug() {
        let bullet = BulletMetadata::new("debug test".to_string());
        let result = TeamSearchResult {
            bullet,
            score: 0.5,
        };
        let debug_str = format!("{:?}", result);
        assert!(debug_str.contains("TeamSearchResult"));
        assert!(debug_str.contains("debug test"));
    }

    #[tokio::test]
    async fn test_dummy_backend_search() {
        let backend = DummyBackend {
            backend_name: "dummy".to_string(),
            available: true,
        };
        let results = backend.search("query", 10).await.unwrap();
        assert!(results.is_empty());
    }

    #[test]
    fn test_backend_name() {
        let backend = DummyBackend {
            backend_name: "my-backend".to_string(),
            available: true,
        };
        assert_eq!(backend.name(), "my-backend");
    }

    #[test]
    fn test_backend_availability() {
        let available = DummyBackend {
            backend_name: "a".to_string(),
            available: true,
        };
        let unavailable = DummyBackend {
            backend_name: "b".to_string(),
            available: false,
        };
        assert!(available.is_available());
        assert!(!unavailable.is_available());
    }

    #[test]
    fn test_storage_backend_is_object_safe() {
        // Verify StorageBackend can be used as a trait object.
        fn _assert_object_safe(_: &dyn StorageBackend) {}
    }
}
