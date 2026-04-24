//! Request and response JSON models for the REST API.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Request models
// ---------------------------------------------------------------------------

/// POST /api/v1/memories request body.
#[derive(Debug, Deserialize)]
pub struct AddMemoryRequest {
    pub content: String,
    pub user_id: Option<String>,
    pub agent_id: Option<String>,
    pub scope: Option<String>,
    pub infer: Option<bool>,
}

/// GET /api/v1/memories/search query parameters.
#[derive(Debug, Deserialize)]
pub struct SearchQuery {
    pub query: Option<String>,
    pub user_id: Option<String>,
    pub limit: Option<usize>,
    pub scope: Option<String>,
    pub threshold: Option<f64>,
}

/// GET /api/v1/memories query parameters.
#[derive(Debug, Deserialize)]
pub struct ListQuery {
    pub user_id: Option<String>,
    pub limit: Option<usize>,
}

/// PUT /api/v1/memories/{id} request body.
#[derive(Debug, Deserialize)]
pub struct UpdateMemoryRequest {
    pub content: String,
}

// ---------------------------------------------------------------------------
// Response models
// ---------------------------------------------------------------------------

/// POST /api/v1/memories response.
#[derive(Debug, Serialize)]
pub struct AddMemoryResponse {
    pub id: String,
    pub content: String,
    pub created_at: String,
}

/// GET /api/v1/memories/search response.
#[derive(Debug, Serialize)]
pub struct SearchResponse {
    pub results: Vec<SearchHit>,
}

/// Single search hit within a SearchResponse.
///
/// STORY-R102 — `verified_status` and `trust_score` are present only when the
/// configured verifier populated them on the upstream [`SearchResult`].
/// Otherwise the fields serialise-skip so the pre-R102 JSON shape is
/// preserved for verifier-off deployments.
#[derive(Debug, Serialize)]
pub struct SearchHit {
    pub id: String,
    pub content: String,
    pub score: f64,
    pub metadata: HashMap<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_status: Option<memorus_core::models::bullet::VerifiedStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trust_score: Option<f32>,
}

/// GET /api/v1/memories response.
#[derive(Debug, Serialize)]
pub struct ListMemoriesResponse {
    pub memories: Vec<Value>,
    pub total: usize,
}

/// GET /api/v1/memories/{id}/history response.
#[derive(Debug, Serialize)]
pub struct HistoryResponse {
    pub history: Vec<Value>,
}

/// GET /api/v1/status response.
#[derive(Debug, Serialize)]
pub struct StatusResponse {
    pub total_memories: usize,
    pub engine_version: String,
    pub uptime_seconds: u64,
}

/// GET /health response.
#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub version: String,
}

/// POST /api/v1/reset response.
#[derive(Debug, Serialize)]
pub struct ResetResponse {
    pub status: String,
}
