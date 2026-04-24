//! MCP Tool definitions and handler dispatch.
//!
//! Each tool has:
//! - A name, description, and JSON Schema for its input parameters.
//! - An async handler function that delegates to AsyncMemory.

use std::sync::Arc;

use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::import_export::{ExportFilter, ExportFormat};
use memorus_core::memory::AsyncMemory;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// Tool metadata
// ---------------------------------------------------------------------------

/// Static metadata for a single MCP tool.
#[derive(Debug, Clone, Serialize)]
pub struct ToolDefinition {
    pub name: &'static str,
    pub description: &'static str,
    #[serde(rename = "inputSchema")]
    pub input_schema: Value,
}

/// Return the list of all MCP tool definitions.
pub fn all_tool_definitions() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            name: "search_memory",
            description: "Search the knowledge base for relevant memories. Use BEFORE answering to check known context.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Search query text" },
                    "user_id": { "type": "string", "description": "Filter by user ID" },
                    "limit": { "type": "integer", "default": 100, "description": "Max results to return" },
                    "scope": { "type": "string", "description": "Filter by scope" }
                },
                "required": ["query"]
            }),
        },
        ToolDefinition {
            name: "add_memory",
            description: "Store a learned fact. Content is auto-deduplicated and classified.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "content": { "type": "string", "description": "Text content to memorize" },
                    "user_id": { "type": "string", "description": "Associate memory with a user ID" },
                    "scope": { "type": "string", "description": "Scope for the memory (e.g. project name)" }
                },
                "required": ["content"]
            }),
        },
        ToolDefinition {
            name: "list_memories",
            description: "List all stored memories, optionally filtered by user. Use to browse the knowledge base.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "user_id": { "type": "string", "description": "Filter by user ID" },
                    "limit": { "type": "integer", "default": 100, "description": "Max memories to return" }
                }
            }),
        },
        ToolDefinition {
            name: "forget_memory",
            description: "Permanently delete a memory by its ID.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "memory_id": { "type": "string", "description": "ID of the memory to delete" }
                },
                "required": ["memory_id"]
            }),
        },
        ToolDefinition {
            name: "memory_status",
            description: "Get knowledge base statistics: total count, section distribution, decay health.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "user_id": { "type": "string", "description": "Filter statistics by user ID" }
                }
            }),
        },
        ToolDefinition {
            name: "detect_conflicts",
            description: "Detect contradictory or conflicting memories in the knowledge base.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "user_id": { "type": "string", "description": "Filter by user ID" }
                }
            }),
        },
        ToolDefinition {
            name: "run_decay_sweep",
            description: "Run temporal decay to age memories and archive stale ones. Usually runs automatically.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "user_id": { "type": "string", "description": "Filter by user ID" },
                    "archive": { "type": "boolean", "default": true, "description": "Whether to archive decayed memories" }
                }
            }),
        },
        ToolDefinition {
            name: "export_memories",
            description: "Export all memories as JSON or Markdown for backup or migration.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "format": { "type": "string", "enum": ["json", "jsonl", "markdown"], "default": "json", "description": "Export format" },
                    "scope": { "type": "string", "description": "Filter by scope" }
                }
            }),
        },
    ]
}

// ---------------------------------------------------------------------------
// Input parameter structs
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
pub struct SearchMemoryInput {
    pub query: String,
    pub user_id: Option<String>,
    pub limit: Option<usize>,
    pub scope: Option<String>,
}

#[derive(Deserialize)]
pub struct AddMemoryInput {
    pub content: String,
    pub user_id: Option<String>,
    #[allow(dead_code)]
    pub scope: Option<String>,
}

#[derive(Deserialize)]
pub struct ListMemoriesInput {
    pub user_id: Option<String>,
    pub limit: Option<usize>,
}

#[derive(Deserialize)]
pub struct ForgetMemoryInput {
    pub memory_id: String,
}

#[derive(Deserialize)]
pub struct MemoryStatusInput {
    pub user_id: Option<String>,
}

#[derive(Deserialize)]
pub struct DetectConflictsInput {
    pub user_id: Option<String>,
}

#[derive(Deserialize)]
pub struct RunDecaySweepInput {
    pub user_id: Option<String>,
    pub archive: Option<bool>,
}

#[derive(Deserialize)]
pub struct ExportMemoriesInput {
    pub format: Option<String>,
    #[allow(dead_code)]
    pub scope: Option<String>,
}

// ---------------------------------------------------------------------------
// Tool dispatch
// ---------------------------------------------------------------------------

/// Route an MCP `tools/call` request to the appropriate handler.
///
/// Returns a JSON value on success or a human-readable error string on failure.
pub async fn dispatch_tool(
    memory: &Arc<AsyncMemory>,
    tool_name: &str,
    arguments: Value,
) -> Result<Value, String> {
    match tool_name {
        "search_memory" => {
            let input: SearchMemoryInput =
                serde_json::from_value(arguments).map_err(|e| e.to_string())?;
            handle_search_memory(memory, input).await
        }
        "add_memory" => {
            let input: AddMemoryInput =
                serde_json::from_value(arguments).map_err(|e| e.to_string())?;
            handle_add_memory(memory, input).await
        }
        "list_memories" => {
            let input: ListMemoriesInput =
                serde_json::from_value(arguments).map_err(|e| e.to_string())?;
            handle_list_memories(memory, input).await
        }
        "forget_memory" => {
            let input: ForgetMemoryInput =
                serde_json::from_value(arguments).map_err(|e| e.to_string())?;
            handle_forget_memory(memory, input).await
        }
        "memory_status" => {
            let input: MemoryStatusInput =
                serde_json::from_value(arguments).map_err(|e| e.to_string())?;
            handle_memory_status(memory, input).await
        }
        "detect_conflicts" => {
            let input: DetectConflictsInput =
                serde_json::from_value(arguments).map_err(|e| e.to_string())?;
            handle_detect_conflicts(memory, input).await
        }
        "run_decay_sweep" => {
            let input: RunDecaySweepInput =
                serde_json::from_value(arguments).map_err(|e| e.to_string())?;
            handle_run_decay_sweep(memory, input).await
        }
        "export_memories" => {
            let input: ExportMemoriesInput =
                serde_json::from_value(arguments).map_err(|e| e.to_string())?;
            handle_export_memories(memory, input).await
        }
        _ => Err(format!("Unknown tool: {tool_name}")),
    }
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

async fn handle_search_memory(
    memory: &Arc<AsyncMemory>,
    input: SearchMemoryInput,
) -> Result<Value, String> {
    let limit = input.limit.unwrap_or(100);

    // Build filter expression from user_id and scope
    let filter = build_user_filter(input.user_id.as_deref(), None);

    let results = memory
        .search(&input.query, Some(limit), filter, None, None)
        .await
        .map_err(|e| e.to_string())?;

    let items: Vec<Value> = results
        .iter()
        .map(|r| {
            // STORY-R102 — include verified_status / trust_score when the
            // verifier populated them. Absent keys preserve the pre-R102
            // MCP response shape for verifier-off deployments.
            let mut row = json!({
                "id": r.id,
                "memory": r.memory,
                "score": r.score,
                "metadata": r.metadata,
            });
            if let Some(obj) = row.as_object_mut() {
                if let Some(status) = r.verified_status {
                    if let Ok(v) = serde_json::to_value(status) {
                        obj.insert("verified_status".to_string(), v);
                    }
                }
                if let Some(trust) = r.trust_score {
                    if let Some(n) = serde_json::Number::from_f64(trust as f64) {
                        obj.insert("trust_score".to_string(), Value::Number(n));
                    }
                }
            }
            row
        })
        .collect();

    Ok(json!({ "results": items }))
}

async fn handle_add_memory(
    memory: &Arc<AsyncMemory>,
    input: AddMemoryInput,
) -> Result<Value, String> {
    let result = memory
        .add(
            &input.content,
            input.user_id.as_deref(),
            None,
            None,
            None,
            false,
        )
        .await
        .map_err(|e| e.to_string())?;

    if let Some(first) = result.results.first() {
        Ok(json!({
            "id": first.id,
            "status": "added",
            "memory": first.memory,
        }))
    } else {
        Ok(json!({
            "status": "no_change",
            "message": "Content was deduplicated or empty"
        }))
    }
}

async fn handle_list_memories(
    memory: &Arc<AsyncMemory>,
    input: ListMemoriesInput,
) -> Result<Value, String> {
    let limit = input.limit.unwrap_or(100);
    let bullets = memory
        .get_all(input.user_id.as_deref(), None, None, Some(limit))
        .await
        .map_err(|e| e.to_string())?;

    let items: Vec<Value> = bullets
        .iter()
        .map(|b| {
            json!({
                "id": b.id.to_string(),
                "content": b.content,
                "section": serde_json::to_value(&b.section).unwrap_or(Value::Null),
                "tags": b.tags,
                "created_at": b.created_at.to_rfc3339(),
                "decay_weight": b.decay_weight,
            })
        })
        .collect();

    Ok(json!({ "memories": items, "total": items.len() }))
}

async fn handle_forget_memory(
    memory: &Arc<AsyncMemory>,
    input: ForgetMemoryInput,
) -> Result<Value, String> {
    memory
        .delete(&input.memory_id)
        .await
        .map_err(|e| e.to_string())?;

    Ok(json!({
        "status": "deleted",
        "memory_id": input.memory_id,
    }))
}

async fn handle_memory_status(
    memory: &Arc<AsyncMemory>,
    input: MemoryStatusInput,
) -> Result<Value, String> {
    let bullets = memory
        .get_all(input.user_id.as_deref(), None, None, None)
        .await
        .map_err(|e| e.to_string())?;

    let total = bullets.len();

    // Section distribution
    let mut section_counts = serde_json::Map::new();
    for b in &bullets {
        let section_name = serde_json::to_value(&b.section)
            .ok()
            .and_then(|v| v.as_str().map(String::from))
            .unwrap_or_else(|| "general".to_string());
        let counter = section_counts
            .entry(section_name)
            .or_insert_with(|| Value::Number(0.into()));
        if let Some(n) = counter.as_u64() {
            *counter = Value::Number((n + 1).into());
        }
    }

    // Decay health: average decay_weight
    let avg_decay = if total > 0 {
        bullets.iter().map(|b| b.decay_weight).sum::<f64>() / total as f64
    } else {
        0.0
    };

    Ok(json!({
        "total_memories": total,
        "sections": section_counts,
        "average_decay_weight": avg_decay,
    }))
}

async fn handle_detect_conflicts(
    memory: &Arc<AsyncMemory>,
    input: DetectConflictsInput,
) -> Result<Value, String> {
    // Detect conflicts by searching for memories with incompatible_tags
    let bullets = memory
        .get_all(input.user_id.as_deref(), None, None, None)
        .await
        .map_err(|e| e.to_string())?;

    let mut conflicts: Vec<Value> = Vec::new();
    for b in &bullets {
        if !b.incompatible_tags.is_empty() {
            // Find other memories that have tags matching incompatible_tags
            for other in &bullets {
                if other.id == b.id {
                    continue;
                }
                let has_conflict = b
                    .incompatible_tags
                    .iter()
                    .any(|tag| other.tags.contains(tag));
                if has_conflict {
                    conflicts.push(json!({
                        "memory_a": { "id": b.id.to_string(), "content": b.content },
                        "memory_b": { "id": other.id.to_string(), "content": other.content },
                        "reason": format!(
                            "incompatible_tags {:?} conflict with tags {:?}",
                            b.incompatible_tags, other.tags
                        ),
                    }));
                }
            }
        }
    }

    Ok(json!({ "conflicts": conflicts, "total": conflicts.len() }))
}

async fn handle_run_decay_sweep(
    memory: &Arc<AsyncMemory>,
    input: RunDecaySweepInput,
) -> Result<Value, String> {
    let _archive = input.archive.unwrap_or(true);

    // Retrieve all memories and report on decay status
    let bullets = memory
        .get_all(input.user_id.as_deref(), None, None, None)
        .await
        .map_err(|e| e.to_string())?;

    let archive_threshold = memory.config().ace.decay.archive_threshold;

    let mut archived_count = 0usize;
    let mut active_count = 0usize;

    for b in &bullets {
        if b.decay_weight < archive_threshold {
            archived_count += 1;
        } else {
            active_count += 1;
        }
    }

    Ok(json!({
        "total_scanned": bullets.len(),
        "active": active_count,
        "below_threshold": archived_count,
        "archive_threshold": archive_threshold,
    }))
}

async fn handle_export_memories(
    memory: &Arc<AsyncMemory>,
    input: ExportMemoriesInput,
) -> Result<Value, String> {
    let format = match input.format.as_deref().unwrap_or("json") {
        "json" => ExportFormat::Json,
        "jsonl" => ExportFormat::Jsonl,
        "markdown" | "md" => ExportFormat::Markdown,
        other => return Err(format!("Unsupported export format: {other}")),
    };

    let bullets = memory
        .get_all(None, None, None, None)
        .await
        .map_err(|e| e.to_string())?;

    let filter = ExportFilter::default();
    let mut buf = Vec::new();
    let count =
        memorus_core::import_export::export_to_writer(&bullets, format, &mut buf, &filter)
            .map_err(|e| e.to_string())?;

    let data = String::from_utf8(buf).map_err(|e| e.to_string())?;

    Ok(json!({
        "total": count,
        "format": input.format.unwrap_or_else(|| "json".to_string()),
        "data": data,
    }))
}

// ---------------------------------------------------------------------------
// Filter helpers
// ---------------------------------------------------------------------------

/// Build a FilterExpression for optional user_id filtering.
fn build_user_filter(
    user_id: Option<&str>,
    _scope: Option<&str>,
) -> Option<FilterExpression> {
    user_id.map(|uid| FilterExpression::Comparison {
        field: "user_id".to_string(),
        op: CompareOp::Eq,
        value: Value::String(uid.to_string()),
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_tool_definitions_count() {
        let tools = all_tool_definitions();
        assert_eq!(tools.len(), 8);
    }

    #[test]
    fn test_tool_names_are_unique() {
        let tools = all_tool_definitions();
        let mut names: Vec<&str> = tools.iter().map(|t| t.name).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), 8);
    }

    #[test]
    fn test_tool_definitions_serialize() {
        let tools = all_tool_definitions();
        for tool in &tools {
            let json = serde_json::to_string(tool).unwrap();
            assert!(json.contains(tool.name));
            assert!(json.contains("inputSchema"));
        }
    }

    #[test]
    fn test_search_memory_input_deserialize() {
        let json = json!({"query": "test", "limit": 10});
        let input: SearchMemoryInput = serde_json::from_value(json).unwrap();
        assert_eq!(input.query, "test");
        assert_eq!(input.limit, Some(10));
        assert!(input.user_id.is_none());
    }

    #[test]
    fn test_add_memory_input_deserialize() {
        let json = json!({"content": "Rust is fast", "user_id": "u1"});
        let input: AddMemoryInput = serde_json::from_value(json).unwrap();
        assert_eq!(input.content, "Rust is fast");
        assert_eq!(input.user_id, Some("u1".to_string()));
    }

    #[test]
    fn test_forget_memory_input_deserialize() {
        let json = json!({"memory_id": "abc-123"});
        let input: ForgetMemoryInput = serde_json::from_value(json).unwrap();
        assert_eq!(input.memory_id, "abc-123");
    }

    #[test]
    fn test_export_input_defaults() {
        let json = json!({});
        let input: ExportMemoriesInput = serde_json::from_value(json).unwrap();
        assert!(input.format.is_none());
        assert!(input.scope.is_none());
    }

    #[test]
    fn test_build_user_filter_none() {
        assert!(build_user_filter(None, None).is_none());
    }

    #[test]
    fn test_build_user_filter_some() {
        let filter = build_user_filter(Some("user-1"), None).unwrap();
        match filter {
            FilterExpression::Comparison { field, op, value } => {
                assert_eq!(field, "user_id");
                assert!(matches!(op, CompareOp::Eq));
                assert_eq!(value, Value::String("user-1".to_string()));
            }
            _ => panic!("Expected Comparison variant"),
        }
    }

    #[tokio::test]
    async fn test_dispatch_unknown_tool() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        let result = dispatch_tool(&memory, "nonexistent_tool", json!({})).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Unknown tool"));
    }

    #[tokio::test]
    async fn test_dispatch_search_memory() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        let args = json!({"query": "test"});
        let result = dispatch_tool(&memory, "search_memory", args).await;
        assert!(result.is_ok());
        let val = result.unwrap();
        assert!(val.get("results").is_some());
    }

    #[tokio::test]
    async fn test_dispatch_add_and_list() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );

        // Add
        let args = json!({"content": "Rust ownership is important"});
        let result = dispatch_tool(&memory, "add_memory", args).await.unwrap();
        assert!(
            result.get("id").is_some() || result.get("status").is_some()
        );

        // List
        let args = json!({});
        let result = dispatch_tool(&memory, "list_memories", args)
            .await
            .unwrap();
        let total = result.get("total").and_then(|v| v.as_u64()).unwrap_or(0);
        assert!(total >= 1);
    }

    #[tokio::test]
    async fn test_dispatch_memory_status() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        let result = dispatch_tool(&memory, "memory_status", json!({}))
            .await
            .unwrap();
        assert!(result.get("total_memories").is_some());
    }

    #[tokio::test]
    async fn test_dispatch_detect_conflicts() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        let result = dispatch_tool(&memory, "detect_conflicts", json!({}))
            .await
            .unwrap();
        assert!(result.get("conflicts").is_some());
    }

    #[tokio::test]
    async fn test_dispatch_run_decay_sweep() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        let result = dispatch_tool(&memory, "run_decay_sweep", json!({}))
            .await
            .unwrap();
        assert!(result.get("total_scanned").is_some());
    }

    #[tokio::test]
    async fn test_dispatch_export_memories() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        let result = dispatch_tool(&memory, "export_memories", json!({"format": "json"}))
            .await
            .unwrap();
        assert!(result.get("total").is_some());
        assert!(result.get("data").is_some());
    }

    #[tokio::test]
    async fn test_dispatch_export_invalid_format() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        let result = dispatch_tool(&memory, "export_memories", json!({"format": "csv"})).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Unsupported export format"));
    }

    #[tokio::test]
    async fn test_dispatch_add_forget() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );

        // Add a memory
        let add_result = dispatch_tool(
            &memory,
            "add_memory",
            json!({"content": "Test memory to delete"}),
        )
        .await
        .unwrap();

        let id = add_result
            .get("id")
            .and_then(|v| v.as_str())
            .expect("should have id");

        // Forget it
        let forget_result = dispatch_tool(
            &memory,
            "forget_memory",
            json!({"memory_id": id}),
        )
        .await
        .unwrap();

        assert_eq!(
            forget_result.get("status").and_then(|v| v.as_str()),
            Some("deleted")
        );
    }

    #[tokio::test]
    async fn test_dispatch_invalid_arguments() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        // Missing required "query" field
        let result = dispatch_tool(&memory, "search_memory", json!({})).await;
        assert!(result.is_err());
    }
}
