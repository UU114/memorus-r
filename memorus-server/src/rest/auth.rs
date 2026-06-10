//! API Key authentication middleware for the REST API.
//!
//! Supports two header formats:
//! - `Authorization: Bearer <key>`
//! - `X-API-Key: <key>`
//!
//! The `/health` endpoint always bypasses authentication.
//! When `api_key` is `None` (--no-auth mode), all requests pass through.

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::Response;
use subtle::ConstantTimeEq;

use super::error::AppError;
use super::AppState;

/// Constant-time comparison of two API key candidates.
///
/// A length check is performed first (lengths are not secret), then the bytes
/// are compared in constant time to avoid leaking the key via timing
/// side-channels (CWE-208).
fn keys_match(candidate: &str, expected: &str) -> bool {
    let candidate = candidate.as_bytes();
    let expected = expected.as_bytes();
    candidate.len() == expected.len() && candidate.ct_eq(expected).into()
}

/// Axum middleware function for API Key authentication.
pub async fn auth_middleware(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Result<Response, AppError> {
    // /health endpoint always skips auth
    if request.uri().path() == "/health" {
        return Ok(next.run(request).await);
    }

    // --no-auth mode: skip all auth
    let expected = match &state.api_key {
        Some(key) => key,
        None => return Ok(next.run(request).await),
    };

    // Check Authorization: Bearer <key>
    if let Some(auth) = request.headers().get("authorization") {
        if let Ok(val) = auth.to_str() {
            if let Some(token) = val.strip_prefix("Bearer ") {
                if keys_match(token, expected.as_str()) {
                    return Ok(next.run(request).await);
                }
            }
        }
    }

    // Check X-API-Key: <key>
    if let Some(key_header) = request.headers().get("x-api-key") {
        if let Ok(val) = key_header.to_str() {
            if keys_match(val, expected.as_str()) {
                return Ok(next.run(request).await);
            }
        }
    }

    Err(AppError {
        status: StatusCode::UNAUTHORIZED,
        message: "Missing or invalid API key".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rest::AppState;
    use axum::body::Body;
    use axum::http::{Request as HttpRequest, StatusCode};
    use axum::middleware;
    use axum::routing::get;
    use axum::Router;
    use std::sync::Arc;
    use tower::ServiceExt;

    /// Build a test router with auth middleware applied.
    fn test_router(api_key: Option<String>) -> Router {
        let state = AppState {
            memory: Arc::new(None),
            start_time: std::time::Instant::now(),
            api_key,
            cors_origins: None,
        };

        Router::new()
            .route("/api/v1/status", get(|| async { "ok" }))
            .route("/health", get(|| async { "healthy" }))
            .layer(middleware::from_fn_with_state(
                state.clone(),
                auth_middleware,
            ))
            .with_state(state)
    }

    #[tokio::test]
    async fn test_health_bypasses_auth() {
        let app = test_router(Some("secret".to_string()));
        let req = HttpRequest::builder()
            .uri("/health")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_no_auth_mode() {
        let app = test_router(None);
        let req = HttpRequest::builder()
            .uri("/api/v1/status")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_bearer_auth_success() {
        let app = test_router(Some("my-key".to_string()));
        let req = HttpRequest::builder()
            .uri("/api/v1/status")
            .header("authorization", "Bearer my-key")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_x_api_key_auth_success() {
        let app = test_router(Some("my-key".to_string()));
        let req = HttpRequest::builder()
            .uri("/api/v1/status")
            .header("x-api-key", "my-key")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_missing_auth_returns_401() {
        let app = test_router(Some("my-key".to_string()));
        let req = HttpRequest::builder()
            .uri("/api/v1/status")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_wrong_key_returns_401() {
        let app = test_router(Some("correct-key".to_string()));
        let req = HttpRequest::builder()
            .uri("/api/v1/status")
            .header("authorization", "Bearer wrong-key")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_wrong_x_api_key_returns_401() {
        let app = test_router(Some("correct-key".to_string()));
        let req = HttpRequest::builder()
            .uri("/api/v1/status")
            .header("x-api-key", "wrong-key")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }
}
