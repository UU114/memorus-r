//! REST API end-to-end integration tests.
//!
//! Uses axum's `tower::ServiceExt::oneshot()` pattern to test all endpoints
//! without starting a real HTTP server. Each test creates a fresh in-memory
//! AsyncMemory instance for isolation.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use memorus_core::memory::AsyncMemory;
use memorus_server::rest::{create_router, AppState};
use serde_json::Value;
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Build a fully functional test router with a real in-memory AsyncMemory.
/// Uses no-auth mode (api_key = None) unless overridden.
async fn test_app() -> axum::Router {
    let memory = AsyncMemory::default_async().await.unwrap();
    let state = AppState {
        memory: Arc::new(Some(memory)),
        start_time: std::time::Instant::now(),
        api_key: None,
        cors_origins: None,
    };
    create_router(state)
}

/// Build a test router with API key authentication enabled.
async fn test_app_with_auth(key: &str) -> axum::Router {
    let memory = AsyncMemory::default_async().await.unwrap();
    let state = AppState {
        memory: Arc::new(Some(memory)),
        start_time: std::time::Instant::now(),
        api_key: Some(key.to_string()),
        cors_origins: None,
    };
    create_router(state)
}

/// Parse response body as JSON Value.
async fn body_json(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

/// Add a memory and return its id.
async fn add_memory_helper(app: &axum::Router, content: &str) -> String {
    let req = Request::builder()
        .method("POST")
        .uri("/api/v1/memories")
        .header("content-type", "application/json")
        .body(Body::from(format!(r#"{{"content": "{}"}}"#, content)))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED);
    let json = body_json(resp).await;
    json["id"].as_str().unwrap().to_string()
}

// ---------------------------------------------------------------------------
// CRUD flow tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_full_crud_flow() {
    let app = test_app().await;

    // Create
    let id = add_memory_helper(&app, "Rust is memory safe").await;
    assert!(!id.is_empty());

    // Read
    let req = Request::builder()
        .uri(&format!("/api/v1/memories/{}", id))
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let json = body_json(resp).await;
    assert!(json["content"].as_str().unwrap().contains("memory safe"));

    // Update
    let req = Request::builder()
        .method("PUT")
        .uri(&format!("/api/v1/memories/{}", id))
        .header("content-type", "application/json")
        .body(Body::from(r#"{"content": "Rust is blazingly fast"}"#))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Delete
    let req = Request::builder()
        .method("DELETE")
        .uri(&format!("/api/v1/memories/{}", id))
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::NO_CONTENT);

    // Verify deleted
    let req = Request::builder()
        .uri(&format!("/api/v1/memories/{}", id))
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_add_and_search() {
    let app = test_app().await;

    // Add memory
    let _id = add_memory_helper(&app, "Tokio is an async runtime for Rust").await;

    // Search
    let req = Request::builder()
        .uri("/api/v1/memories/search?query=async+runtime&limit=5")
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let json = body_json(resp).await;
    assert!(json["results"].is_array());
}

#[tokio::test]
async fn test_add_and_list() {
    let app = test_app().await;

    add_memory_helper(&app, "First memory").await;
    add_memory_helper(&app, "Second memory").await;

    let req = Request::builder()
        .uri("/api/v1/memories")
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let json = body_json(resp).await;
    assert!(json["memories"].is_array());
    assert!(json["total"].as_u64().unwrap() >= 2);
}

// ---------------------------------------------------------------------------
// Authentication tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_bearer_auth_success() {
    let app = test_app_with_auth("test-secret-key").await;

    let req = Request::builder()
        .method("POST")
        .uri("/api/v1/memories")
        .header("content-type", "application/json")
        .header("authorization", "Bearer test-secret-key")
        .body(Body::from(r#"{"content": "auth test"}"#))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED);
}

#[tokio::test]
async fn test_x_api_key_auth_success() {
    let app = test_app_with_auth("test-secret-key").await;

    let req = Request::builder()
        .method("POST")
        .uri("/api/v1/memories")
        .header("content-type", "application/json")
        .header("x-api-key", "test-secret-key")
        .body(Body::from(r#"{"content": "api key test"}"#))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED);
}

#[tokio::test]
async fn test_invalid_api_key_returns_401() {
    let app = test_app_with_auth("correct-key").await;

    let req = Request::builder()
        .method("POST")
        .uri("/api/v1/memories")
        .header("content-type", "application/json")
        .header("authorization", "Bearer wrong-key")
        .body(Body::from(r#"{"content": "should fail"}"#))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_missing_auth_returns_401() {
    let app = test_app_with_auth("my-key").await;

    let req = Request::builder()
        .method("POST")
        .uri("/api/v1/memories")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"content": "no auth header"}"#))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_no_auth_mode_allows_all() {
    let app = test_app().await; // api_key = None

    let req = Request::builder()
        .method("POST")
        .uri("/api/v1/memories")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"content": "no auth mode"}"#))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED);
}

// ---------------------------------------------------------------------------
// Error tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_get_nonexistent_memory_404() {
    let app = test_app().await;

    let req = Request::builder()
        .uri("/api/v1/memories/nonexistent-id-12345")
        .body(Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_empty_content_400() {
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
    assert!(json["error"]["message"]
        .as_str()
        .unwrap()
        .contains("empty"));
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
async fn test_error_response_format() {
    let app = test_app().await;

    let req = Request::builder()
        .uri("/api/v1/memories/nonexistent")
        .body(Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let json = body_json(resp).await;

    // Unified error format: { error: { code, message } }
    assert!(json["error"].is_object());
    assert!(json["error"]["code"].is_number());
    assert!(json["error"]["message"].is_string());
}

// ---------------------------------------------------------------------------
// Endpoint-specific tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_health_no_auth_required() {
    let app = test_app_with_auth("secret").await;

    // /health should bypass auth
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
async fn test_reset_clears_all() {
    let app = test_app().await;

    // Add two memories
    add_memory_helper(&app, "memory one").await;
    add_memory_helper(&app, "memory two").await;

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

    // Verify memories are gone
    let req = Request::builder()
        .uri("/api/v1/memories")
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let json = body_json(resp).await;
    assert_eq!(json["total"].as_u64().unwrap(), 0);
}

#[tokio::test]
async fn test_unicode_chinese_content() {
    let app = test_app().await;

    let req = Request::builder()
        .method("POST")
        .uri("/api/v1/memories")
        .header("content-type", "application/json")
        .body(Body::from(
            r#"{"content": "Rust 的所有权系统确保内存安全"}"#,
        ))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED);

    let json = body_json(resp).await;
    let id = json["id"].as_str().unwrap().to_string();

    // Verify retrieval preserves unicode
    let req = Request::builder()
        .uri(&format!("/api/v1/memories/{}", id))
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let json = body_json(resp).await;
    assert!(json["content"].as_str().unwrap().contains("所有权"));
}

#[tokio::test]
async fn test_search_empty_db_returns_empty() {
    let app = test_app().await;

    let req = Request::builder()
        .uri("/api/v1/memories/search?query=anything&limit=5")
        .body(Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let json = body_json(resp).await;
    assert!(json["results"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn test_cors_headers_present() {
    let app = test_app().await;

    let req = Request::builder()
        .uri("/health")
        .body(Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // CorsLayer::permissive() adds access-control-allow-origin: *
    let headers = resp.headers();
    assert!(
        headers.get("access-control-allow-origin").is_some(),
        "CORS access-control-allow-origin header should be present"
    );
}
