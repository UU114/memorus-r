//! Unified error response for the REST API.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;

/// JSON error payload returned by all error responses.
#[derive(Debug, Serialize)]
pub struct ErrorBody {
    pub error: ErrorDetail,
}

/// Inner detail of an error response.
#[derive(Debug, Serialize)]
pub struct ErrorDetail {
    pub code: u16,
    pub message: String,
}

/// Application-level error that maps to an HTTP status code + JSON body.
#[derive(Debug)]
pub struct AppError {
    pub status: StatusCode,
    pub message: String,
}

impl AppError {
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: msg.into(),
        }
    }

    pub fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: msg.into(),
        }
    }

    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: msg.into(),
        }
    }

    pub fn unauthorized(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            message: msg.into(),
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        // 5xx responses may carry internal detail (including upstream HTTP
        // bodies). Log the real error server-side but return a generic body
        // to the client to avoid leaking internal information.
        let message = if self.status.is_server_error() {
            tracing::error!(status = %self.status, detail = %self.message, "internal server error");
            "internal server error".to_string()
        } else {
            self.message
        };
        let body = ErrorBody {
            error: ErrorDetail {
                code: self.status.as_u16(),
                message,
            },
        };
        (self.status, axum::Json(body)).into_response()
    }
}

impl From<memorus_core::error::MemoryError> for AppError {
    fn from(err: memorus_core::error::MemoryError) -> Self {
        match &err {
            memorus_core::error::MemoryError::NotFound { .. } => {
                AppError::not_found(err.to_string())
            }
            _ => AppError::internal(err.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bad_request() {
        let err = AppError::bad_request("invalid input");
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.message, "invalid input");
    }

    #[test]
    fn test_not_found() {
        let err = AppError::not_found("resource missing");
        assert_eq!(err.status, StatusCode::NOT_FOUND);
        assert_eq!(err.message, "resource missing");
    }

    #[test]
    fn test_internal() {
        let err = AppError::internal("something broke");
        assert_eq!(err.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(err.message, "something broke");
    }

    #[test]
    fn test_unauthorized() {
        let err = AppError::unauthorized("bad token");
        assert_eq!(err.status, StatusCode::UNAUTHORIZED);
        assert_eq!(err.message, "bad token");
    }

    #[test]
    fn test_from_not_found_error() {
        let mem_err = memorus_core::error::MemoryError::NotFound { id: "abc".to_string() };
        let app_err: AppError = mem_err.into();
        assert_eq!(app_err.status, StatusCode::NOT_FOUND);
    }

    #[test]
    fn test_from_config_error() {
        let mem_err = memorus_core::error::MemoryError::ConfigError { message: "bad config".to_string() };
        let app_err: AppError = mem_err.into();
        assert_eq!(app_err.status, StatusCode::INTERNAL_SERVER_ERROR);
    }

    #[test]
    fn test_into_response() {
        let err = AppError::bad_request("test error");
        let response = err.into_response();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
}
