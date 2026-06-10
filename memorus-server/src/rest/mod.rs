//! REST API module for memorus-server using axum.
//!
//! Provides an HTTP REST API with 10 endpoints mounted under `/api/v1/`.
//! Includes API Key authentication, CORS support, and graceful shutdown.

pub mod auth;
pub mod error;
pub mod handlers;
pub mod models;

/// Re-export of the HTTP header types the CORS allow-list is validated against.
///
/// Exposed so callers (e.g. the CLI's `--cors-origins` parser) validate origins
/// with the exact same [`HeaderValue`] parser the CORS layer uses, keeping the
/// fail-closed check and the layer construction in lockstep.
pub mod http {
    pub use axum::http::HeaderValue;
}

use std::sync::Arc;

use axum::http::HeaderValue;
use axum::middleware;
use axum::routing::{get, post};
use axum::Router;
use memorus_core::memory::AsyncMemory;
use tower_http::cors::{AllowOrigin, CorsLayer};
use tower_http::trace::TraceLayer;

// ---------------------------------------------------------------------------
// AppState
// ---------------------------------------------------------------------------

/// Shared application state passed to all handlers via axum's State extractor.
///
/// The `memory` field holds an `Option<AsyncMemory>` wrapped in `Arc`.
/// Using `Option` allows the auth middleware tests to construct state
/// without initializing a real memory engine.
#[derive(Clone)]
pub struct AppState {
    pub memory: Arc<Option<AsyncMemory>>,
    pub start_time: std::time::Instant,
    pub api_key: Option<String>,
    /// Allowed CORS origins. `None` → permissive (any origin); `Some(list)` →
    /// restrict to exactly those origins.
    pub cors_origins: Option<Vec<String>>,
}

impl AppState {
    /// Get a reference to the inner AsyncMemory, returning 503 if unavailable.
    pub fn memory_ref(&self) -> Result<&AsyncMemory, error::AppError> {
        self.memory.as_ref().as_ref().ok_or_else(|| error::AppError {
            status: axum::http::StatusCode::SERVICE_UNAVAILABLE,
            message: "Memory engine not initialized".to_string(),
        })
    }
}

// ---------------------------------------------------------------------------
// Router construction
// ---------------------------------------------------------------------------

/// Build the axum Router with all routes, middleware, and state.
pub fn create_router(state: AppState) -> Router {
    let api = Router::new()
        .route("/memories", post(handlers::add_memory).get(handlers::list_memories))
        .route(
            "/memories/search",
            get(handlers::search_memories),
        )
        .route(
            "/memories/{id}",
            get(handlers::get_memory)
                .put(handlers::update_memory)
                .delete(handlers::delete_memory),
        )
        .route("/memories/{id}/history", get(handlers::get_history))
        .route("/status", get(handlers::get_status))
        .route("/reset", post(handlers::reset));

    let cors = build_cors_layer(state.cors_origins.as_deref());

    Router::new()
        .nest("/api/v1", api)
        .route("/health", get(handlers::health))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth::auth_middleware,
        ))
        .layer(cors)
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

/// Build the CORS layer from the configured allow-list.
///
/// `None` yields a permissive layer (any origin). `Some(origins)` restricts
/// CORS to exactly those origins. The allow-list is validated up front by the
/// CLI (`parse_cors_origins`, which refuses to start on a malformed entry), so
/// every entry here is expected to parse. Fail-closed: an entry that still
/// fails to parse is dropped (it cannot be honoured), and a non-empty list that
/// produces zero usable origins yields a deny-all layer rather than silently
/// reverting to permissive — a restrictive allow-list must never widen open.
fn build_cors_layer(origins: Option<&[String]>) -> CorsLayer {
    match origins {
        None => CorsLayer::permissive(),
        Some(list) => {
            let parsed: Vec<HeaderValue> = list
                .iter()
                .filter_map(|o| match HeaderValue::from_str(o) {
                    Ok(hv) => Some(hv),
                    Err(e) => {
                        tracing::warn!("Dropping invalid CORS origin {o:?}: {e}");
                        None
                    }
                })
                .collect();

            if parsed.is_empty() {
                // Fail-closed: a configured-but-unusable allow-list denies all
                // cross-origin requests instead of degrading to permissive.
                tracing::warn!(
                    "Configured CORS allow-list produced no usable origins; denying all \
                     cross-origin requests"
                );
                CorsLayer::new().allow_origin(AllowOrigin::list(Vec::<HeaderValue>::new()))
            } else {
                tracing::info!("CORS restricted to {} configured origin(s)", parsed.len());
                CorsLayer::new().allow_origin(AllowOrigin::list(parsed))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Server configuration
// ---------------------------------------------------------------------------

/// Configuration for the REST API server.
pub struct RestServerConfig {
    pub bind_addr: String,
    pub port: u16,
    pub api_key: Option<String>,
    /// Allowed CORS origins. `None` → permissive; `Some(list)` → restricted.
    pub cors_origins: Option<Vec<String>>,
}

/// Start the REST API server with graceful shutdown support.
pub async fn serve(
    memory: AsyncMemory,
    config: RestServerConfig,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let state = AppState {
        memory: Arc::new(Some(memory)),
        start_time: std::time::Instant::now(),
        api_key: config.api_key,
        cors_origins: config.cors_origins,
    };

    let app = create_router(state);
    let addr = format!("{}:{}", config.bind_addr, config.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;

    tracing::info!("REST API server listening on {}", addr);

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    tracing::info!("REST API server shut down gracefully");
    Ok(())
}

/// Wait for SIGINT (Ctrl+C) or SIGTERM to trigger graceful shutdown.
async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("Failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("Failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }

    tracing::info!("Shutdown signal received, starting graceful shutdown...");
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    /// Build a fully functional test router with a real AsyncMemory instance.
    async fn test_app() -> Router {
        let memory = AsyncMemory::default_async().await.unwrap();
        let state = AppState {
            memory: Arc::new(Some(memory)),
            start_time: std::time::Instant::now(),
            api_key: None, // no-auth mode for tests
            cors_origins: None,
        };
        create_router(state)
    }

    /// Helper to parse response body as JSON Value.
    async fn body_json(resp: axum::response::Response) -> serde_json::Value {
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn test_health_endpoint() {
        let app = test_app().await;
        let req = Request::builder()
            .uri("/health")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let json = body_json(resp).await;
        assert_eq!(json["status"], "ok");
        assert!(json["version"].is_string());
    }

    #[tokio::test]
    async fn test_add_memory() {
        let app = test_app().await;
        let req = Request::builder()
            .method("POST")
            .uri("/api/v1/memories")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"content": "Rust ownership ensures memory safety", "user_id": "alice"}"#,
            ))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);

        let json = body_json(resp).await;
        assert!(json["id"].is_string());
        assert!(json["content"].is_string());
        assert!(json["created_at"].is_string());
    }

    #[tokio::test]
    async fn test_add_memory_empty_content_400() {
        let app = test_app().await;
        let req = Request::builder()
            .method("POST")
            .uri("/api/v1/memories")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"content": ""}"#))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        let json = body_json(resp).await;
        assert!(json["error"]["message"].as_str().unwrap().contains("empty"));
    }

    #[tokio::test]
    async fn test_search_missing_query_400() {
        let app = test_app().await;
        let req = Request::builder()
            .uri("/api/v1/memories/search")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_search_memories() {
        let app = test_app().await;

        // First add a memory
        let add_req = Request::builder()
            .method("POST")
            .uri("/api/v1/memories")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"content": "Rust ownership ensures memory safety"}"#,
            ))
            .unwrap();
        app.clone().oneshot(add_req).await.unwrap();

        // Search
        let req = Request::builder()
            .uri("/api/v1/memories/search?query=ownership&limit=5")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let json = body_json(resp).await;
        assert!(json["results"].is_array());
    }

    #[tokio::test]
    async fn test_list_memories() {
        let app = test_app().await;

        // Add a memory first
        let add_req = Request::builder()
            .method("POST")
            .uri("/api/v1/memories")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"content": "test memory"}"#))
            .unwrap();
        app.clone().oneshot(add_req).await.unwrap();

        // List
        let req = Request::builder()
            .uri("/api/v1/memories")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let json = body_json(resp).await;
        assert!(json["memories"].is_array());
        assert!(json["total"].is_number());
    }

    #[tokio::test]
    async fn test_get_memory_not_found_404() {
        let app = test_app().await;
        let req = Request::builder()
            .uri("/api/v1/memories/nonexistent-id")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_delete_memory_not_found_404() {
        let app = test_app().await;
        let req = Request::builder()
            .method("DELETE")
            .uri("/api/v1/memories/nonexistent-id")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_update_memory_not_found_404() {
        let app = test_app().await;
        let req = Request::builder()
            .method("PUT")
            .uri("/api/v1/memories/nonexistent-id")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"content": "updated"}"#))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_status_endpoint() {
        let app = test_app().await;
        let req = Request::builder()
            .uri("/api/v1/status")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let json = body_json(resp).await;
        assert!(json["total_memories"].is_number());
        assert!(json["engine_version"].is_string());
        assert!(json["uptime_seconds"].is_number());
    }

    #[tokio::test]
    async fn test_reset_endpoint() {
        let app = test_app().await;

        // Add a memory
        let add_req = Request::builder()
            .method("POST")
            .uri("/api/v1/memories")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"content": "to be reset"}"#))
            .unwrap();
        app.clone().oneshot(add_req).await.unwrap();

        // Reset
        let req = Request::builder()
            .method("POST")
            .uri("/api/v1/reset")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let json = body_json(resp).await;
        assert_eq!(json["status"], "reset");
    }

    #[tokio::test]
    async fn test_add_get_update_delete_flow() {
        let app = test_app().await;

        // Add
        let add_req = Request::builder()
            .method("POST")
            .uri("/api/v1/memories")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"content": "original content", "user_id": "test-user"}"#,
            ))
            .unwrap();
        let add_resp = app.clone().oneshot(add_req).await.unwrap();
        assert_eq!(add_resp.status(), StatusCode::CREATED);
        let add_json = body_json(add_resp).await;
        let mem_id = add_json["id"].as_str().unwrap().to_string();

        // Get
        let get_req = Request::builder()
            .uri(&format!("/api/v1/memories/{}", mem_id))
            .body(Body::empty())
            .unwrap();
        let get_resp = app.clone().oneshot(get_req).await.unwrap();
        assert_eq!(get_resp.status(), StatusCode::OK);

        // Update
        let update_req = Request::builder()
            .method("PUT")
            .uri(&format!("/api/v1/memories/{}", mem_id))
            .header("content-type", "application/json")
            .body(Body::from(r#"{"content": "updated content"}"#))
            .unwrap();
        let update_resp = app.clone().oneshot(update_req).await.unwrap();
        assert_eq!(update_resp.status(), StatusCode::OK);

        // Delete
        let del_req = Request::builder()
            .method("DELETE")
            .uri(&format!("/api/v1/memories/{}", mem_id))
            .body(Body::empty())
            .unwrap();
        let del_resp = app.clone().oneshot(del_req).await.unwrap();
        assert_eq!(del_resp.status(), StatusCode::NO_CONTENT);

        // Verify deleted
        let get_req2 = Request::builder()
            .uri(&format!("/api/v1/memories/{}", mem_id))
            .body(Body::empty())
            .unwrap();
        let get_resp2 = app.oneshot(get_req2).await.unwrap();
        assert_eq!(get_resp2.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn test_build_cors_layer_none_permissive() {
        // None must yield a layer (permissive); we only assert it constructs.
        let _ = build_cors_layer(None);
    }

    #[test]
    fn test_build_cors_layer_restricted_origins() {
        // Valid origins build a restricted layer without panicking.
        let origins = vec![
            "https://app.example.com".to_string(),
            "http://localhost:3000".to_string(),
        ];
        let _ = build_cors_layer(Some(&origins));
    }

    #[test]
    fn test_build_cors_layer_all_invalid_falls_back() {
        // An all-invalid list must not panic and must still produce a layer.
        let origins = vec!["not a valid header\n".to_string()];
        let _ = build_cors_layer(Some(&origins));
    }

    #[tokio::test]
    async fn test_error_response_format() {
        let app = test_app().await;
        let req = Request::builder()
            .uri("/api/v1/memories/nonexistent-id")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        let json = body_json(resp).await;

        // Verify unified error format: { error: { code, message } }
        assert!(json["error"].is_object());
        assert!(json["error"]["code"].is_number());
        assert!(json["error"]["message"].is_string());
    }
}
