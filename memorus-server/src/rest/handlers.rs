//! Request handlers for all REST API endpoints.
//!
//! Each handler extracts the shared AppState, parses request params/body,
//! delegates to AsyncMemory, and returns a JSON response.

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::Json;

use super::error::AppError;
use super::models::*;
use super::AppState;

// ---------------------------------------------------------------------------
// POST /api/v1/memories
// ---------------------------------------------------------------------------

/// Add a new memory.
pub async fn add_memory(
    State(state): State<AppState>,
    Json(body): Json<AddMemoryRequest>,
) -> Result<impl IntoResponse, AppError> {
    if body.content.trim().is_empty() {
        return Err(AppError::bad_request("content must not be empty"));
    }

    let memory = state.memory_ref()?;
    let infer = body.infer.unwrap_or(false);

    let result = memory
        .add(
            &body.content,
            body.user_id.as_deref(),
            body.agent_id.as_deref(),
            None, // run_id
            None, // metadata
            infer,
        )
        .await
        .map_err(AppError::from)?;

    // Return first item or fallback
    let item = result.results.first().ok_or_else(|| {
        AppError::internal("add operation returned no results")
    })?;

    let resp = AddMemoryResponse {
        id: item.id.clone(),
        content: item.memory.clone(),
        created_at: chrono::Utc::now().to_rfc3339(),
    };

    Ok((StatusCode::CREATED, Json(resp)))
}

// ---------------------------------------------------------------------------
// GET /api/v1/memories/search
// ---------------------------------------------------------------------------

/// Search memories by semantic query.
pub async fn search_memories(
    State(state): State<AppState>,
    Query(params): Query<SearchQuery>,
) -> Result<Json<SearchResponse>, AppError> {
    let query = params
        .query
        .as_deref()
        .filter(|q| !q.trim().is_empty())
        .ok_or_else(|| AppError::bad_request("query parameter is required"))?;

    let memory = state.memory_ref()?;
    let limit = params.limit.map(|l| l.min(1000)).unwrap_or(100);

    // Build filter from user_id if provided
    let filter = params.user_id.as_deref().map(|uid| {
        memorus_core::filter::FilterExpression::Comparison {
            field: "user_id".to_string(),
            op: memorus_core::filter::CompareOp::Eq,
            value: serde_json::Value::String(uid.to_string()),
        }
    });

    let results = memory
        .search(query, Some(limit), filter, params.threshold, None)
        .await
        .map_err(AppError::from)?;

    let hits: Vec<SearchHit> = results
        .into_iter()
        .map(|r| SearchHit {
            id: r.id,
            content: r.memory,
            score: r.score,
            metadata: r.metadata,
            // STORY-R102 — forward verifier fields so REST clients get the
            // same trust signal as the Python / MCP paths.
            verified_status: r.verified_status,
            trust_score: r.trust_score,
        })
        .collect();

    Ok(Json(SearchResponse { results: hits }))
}

// ---------------------------------------------------------------------------
// GET /api/v1/memories
// ---------------------------------------------------------------------------

/// List all memories, optionally filtered by user_id.
pub async fn list_memories(
    State(state): State<AppState>,
    Query(params): Query<ListQuery>,
) -> Result<Json<ListMemoriesResponse>, AppError> {
    let memory = state.memory_ref()?;
    let limit = params.limit.map(|l| l.min(1000)).unwrap_or(100);

    let bullets = memory
        .get_all(params.user_id.as_deref(), None, None, Some(limit))
        .await
        .map_err(AppError::from)?;

    let total = bullets.len();
    let memories: Vec<serde_json::Value> = bullets
        .into_iter()
        .map(|b| serde_json::to_value(b).unwrap_or_default())
        .collect();

    Ok(Json(ListMemoriesResponse { memories, total }))
}

// ---------------------------------------------------------------------------
// GET /api/v1/memories/{id}
// ---------------------------------------------------------------------------

/// Get a single memory by ID.
pub async fn get_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, AppError> {
    let memory = state.memory_ref()?;

    let bullet = memory.get(&id).await.map_err(AppError::from)?;
    let json = serde_json::to_value(bullet)
        .map_err(|e| AppError::internal(e.to_string()))?;

    Ok(Json(json))
}

// ---------------------------------------------------------------------------
// DELETE /api/v1/memories/{id}
// ---------------------------------------------------------------------------

/// Delete a single memory by ID. Returns 204 No Content on success.
pub async fn delete_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<impl IntoResponse, AppError> {
    let memory = state.memory_ref()?;

    // Verify the memory exists first
    memory.get(&id).await.map_err(AppError::from)?;
    memory.delete(&id).await.map_err(AppError::from)?;

    Ok(StatusCode::NO_CONTENT)
}

// ---------------------------------------------------------------------------
// PUT /api/v1/memories/{id}
// ---------------------------------------------------------------------------

/// Update a memory's content.
pub async fn update_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(body): Json<UpdateMemoryRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    let memory = state.memory_ref()?;

    let result = memory
        .update(&id, &body.content)
        .await
        .map_err(AppError::from)?;

    let resp = serde_json::json!({
        "id": result.id,
        "memory": result.memory,
        "event": result.event,
    });

    Ok(Json(resp))
}

// ---------------------------------------------------------------------------
// GET /api/v1/memories/{id}/history
// ---------------------------------------------------------------------------

/// Get the change history of a memory.
pub async fn get_history(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<HistoryResponse>, AppError> {
    let memory = state.memory_ref()?;

    let entries = memory.history(&id).await.map_err(AppError::from)?;
    let history: Vec<serde_json::Value> = entries
        .into_iter()
        .map(|e| serde_json::to_value(e).unwrap_or_default())
        .collect();

    Ok(Json(HistoryResponse { history }))
}

// ---------------------------------------------------------------------------
// GET /api/v1/status
// ---------------------------------------------------------------------------

/// Return engine status including total memories, version, and uptime.
pub async fn get_status(
    State(state): State<AppState>,
) -> Result<Json<StatusResponse>, AppError> {
    let memory = state.memory_ref()?;

    let all = memory
        .get_all(None, None, None, None)
        .await
        .map_err(AppError::from)?;

    let uptime = state.start_time.elapsed().as_secs();

    Ok(Json(StatusResponse {
        total_memories: all.len(),
        engine_version: env!("CARGO_PKG_VERSION").to_string(),
        uptime_seconds: uptime,
    }))
}

// ---------------------------------------------------------------------------
// GET /health
// ---------------------------------------------------------------------------

/// Health check endpoint. No authentication required.
pub async fn health() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
    })
}

// ---------------------------------------------------------------------------
// POST /api/v1/reset
// ---------------------------------------------------------------------------

/// Reset the memory engine, clearing all stored memories.
pub async fn reset(
    State(state): State<AppState>,
) -> Result<Json<ResetResponse>, AppError> {
    let memory = state.memory_ref()?;

    memory.reset().await.map_err(AppError::from)?;

    Ok(Json(ResetResponse {
        status: "reset".to_string(),
    }))
}
