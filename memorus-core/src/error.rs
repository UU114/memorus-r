//! Unified error types for memorus-core.

use thiserror::Error;

/// Unified error type for all memorus operations.
#[derive(Error, Debug)]
pub enum MemoryError {
    #[error("Storage error: {message}")]
    StorageError {
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
        message: String,
    },

    #[error("LLM error: {message}")]
    LlmError {
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
        message: String,
    },

    #[error("Embedding error: {message}")]
    EmbeddingError {
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
        message: String,
    },

    #[error("Config error: {message}")]
    ConfigError { message: String },

    #[error("Filter error: {message}")]
    FilterError { message: String },

    #[error("Pipeline error: {message}")]
    PipelineError { message: String },

    #[error("Serialization error: {message}")]
    SerializationError {
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
        message: String,
    },

    #[error("Graph error: {message}")]
    GraphError {
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
        message: String,
    },

    #[error("Team error: {message}")]
    TeamError { message: String },

    #[error("IO error: {source}")]
    IoError {
        #[from]
        source: std::io::Error,
    },

    #[error("Not found: {id}")]
    NotFound { id: String },

    #[error("Duplicate content: hash={hash}")]
    DuplicateError { hash: String },
}

/// Convenience type alias for operations that may fail with a MemoryError.
pub type Result<T> = std::result::Result<T, MemoryError>;

impl From<serde_json::Error> for MemoryError {
    fn from(e: serde_json::Error) -> Self {
        MemoryError::SerializationError {
            message: e.to_string(),
            source: Box::new(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_io_error_from() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "file not found");
        let mem_err: MemoryError = io_err.into();
        assert!(matches!(mem_err, MemoryError::IoError { .. }));
        assert!(mem_err.to_string().contains("file not found"));
    }

    #[test]
    fn test_serde_error_from() {
        let serde_err = serde_json::from_str::<serde_json::Value>("invalid json").unwrap_err();
        let mem_err: MemoryError = serde_err.into();
        assert!(matches!(mem_err, MemoryError::SerializationError { .. }));
        assert!(mem_err.to_string().contains("Serialization error"));
    }

    #[test]
    fn test_error_display() {
        let err = MemoryError::ConfigError {
            message: "missing key".to_string(),
        };
        assert_eq!(err.to_string(), "Config error: missing key");

        let err = MemoryError::NotFound {
            id: "abc-123".to_string(),
        };
        assert_eq!(err.to_string(), "Not found: abc-123");

        let err = MemoryError::DuplicateError {
            hash: "deadbeef".to_string(),
        };
        assert_eq!(err.to_string(), "Duplicate content: hash=deadbeef");

        let err = MemoryError::TeamError {
            message: "permission denied".to_string(),
        };
        assert_eq!(err.to_string(), "Team error: permission denied");

        let err = MemoryError::FilterError {
            message: "bad filter".to_string(),
        };
        assert_eq!(err.to_string(), "Filter error: bad filter");

        let err = MemoryError::LlmError {
            source: None,
            message: "timeout".to_string(),
        };
        assert_eq!(err.to_string(), "LLM error: timeout");

        let err = MemoryError::EmbeddingError {
            source: None,
            message: "dim mismatch".to_string(),
        };
        assert_eq!(err.to_string(), "Embedding error: dim mismatch");

        let err = MemoryError::GraphError {
            source: None,
            message: "cycle detected".to_string(),
        };
        assert_eq!(err.to_string(), "Graph error: cycle detected");
    }

    #[test]
    fn test_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<MemoryError>();
        assert_sync::<MemoryError>();
    }

    #[test]
    fn test_config_error() {
        let err = MemoryError::ConfigError {
            message: "invalid port".to_string(),
        };
        assert!(matches!(
            &err,
            MemoryError::ConfigError { message } if message == "invalid port"
        ));
        assert_eq!(err.to_string(), "Config error: invalid port");
    }

    #[test]
    fn test_not_found() {
        let err = MemoryError::NotFound {
            id: "mem-42".to_string(),
        };
        assert!(matches!(
            &err,
            MemoryError::NotFound { id } if id == "mem-42"
        ));
        assert_eq!(err.to_string(), "Not found: mem-42");
    }

    #[test]
    fn test_duplicate_error() {
        let err = MemoryError::DuplicateError {
            hash: "abc123".to_string(),
        };
        assert!(matches!(
            &err,
            MemoryError::DuplicateError { hash } if hash == "abc123"
        ));
        assert_eq!(err.to_string(), "Duplicate content: hash=abc123");
    }
}
