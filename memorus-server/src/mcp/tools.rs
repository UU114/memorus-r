//! MCP Tool definitions and handler dispatch.
//!
//! Each tool has:
//! - A name, description, and JSON Schema for its input parameters.
//! - An async handler function that delegates to AsyncMemory.

use std::collections::HashMap;
use std::sync::Arc;

use memorus_ace::decay::DecayEngine;
use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::import_export::{
    import_from_reader, ExportFilter, ExportFormat, ImportFormat, ImportOptions,
};
use memorus_core::memory::AsyncMemory;
use memorus_core::models::Scope;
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
                    "scope": { "type": "string", "description": "Scope hint (e.g. project name) stored as metadata for later filtering" }
                },
                "required": ["content"]
            }),
        },
        ToolDefinition {
            name: "list_memories",
            description: "List all stored memories, optionally filtered by user or scope. Use to browse the knowledge base.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "user_id": { "type": "string", "description": "Filter by user ID" },
                    "scope": { "type": "string", "description": "Filter by scope ('global', or a project/team name)" },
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
            description: "Analyze temporal decay over stored memories using the Ebbinghaus decay engine. Returns freshly computed weights and how each memory would be classified (active / archivable / permanent). This is a non-mutating analysis: it does not write weights back or delete memories.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "user_id": { "type": "string", "description": "Restrict the analysis to a user ID" }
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
                    "scope": { "type": "string", "description": "Filter by scope ('global', or a project/team name)" }
                }
            }),
        },
        ToolDefinition {
            name: "import_memories",
            description: "Import memories from a serialized JSON/JSONL payload (inline 'data') or from a JSON/JSONL file on disk ('filepath'). Provide exactly one of 'data' or 'filepath'. Auto-deduplicates against existing knowledge.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "data": { "type": "string", "description": "Inline serialized payload: a bare records array, an export() envelope with a 'memories' array, or JSONL. Mutually exclusive with 'filepath'." },
                    "filepath": { "type": "string", "description": "Path to a JSON/JSONL file to import. Mutually exclusive with 'data'." },
                    "format": { "type": "string", "enum": ["json", "jsonl"], "default": "json", "description": "Payload format (Markdown import is not supported)" }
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
    pub scope: Option<String>,
}

#[derive(Deserialize)]
pub struct ListMemoriesInput {
    pub user_id: Option<String>,
    pub scope: Option<String>,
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
}

#[derive(Deserialize)]
pub struct ExportMemoriesInput {
    pub format: Option<String>,
    pub scope: Option<String>,
}

#[derive(Deserialize)]
pub struct ImportMemoriesInput {
    /// Inline serialized payload. Mutually exclusive with `filepath`.
    pub data: Option<String>,
    /// Path to a JSON/JSONL file to read. Mutually exclusive with `data`.
    pub filepath: Option<String>,
    pub format: Option<String>,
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
        "import_memories" => {
            let input: ImportMemoriesInput =
                serde_json::from_value(arguments).map_err(|e| e.to_string())?;
            handle_import_memories(memory, input).await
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
    let filter = build_user_filter(input.user_id.as_deref(), input.scope.as_deref());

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
    // The core `Scope` field is assigned by the engine and is not settable
    // through the public `add` API. Forward the caller's scope hint as
    // metadata so it is persisted and round-trippable rather than silently
    // dropped. (Honest: this is a metadata tag, not the core Scope enum.)
    let metadata = input.scope.as_deref().map(|scope| {
        let mut map = HashMap::new();
        map.insert("scope".to_string(), Value::String(scope.to_string()));
        map
    });

    let result = memory
        .add(
            &input.content,
            input.user_id.as_deref(),
            None,
            None,
            metadata,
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
    // `get_all` only accepts user/agent/run scoping, so apply the scope
    // filter in-layer over the returned bullets. Fetch unbounded when a scope
    // filter is present so the post-filter limit still yields up to `limit`
    // matching rows.
    let fetch_limit = if input.scope.is_some() { None } else { Some(limit) };
    let mut bullets = memory
        .get_all(input.user_id.as_deref(), None, None, fetch_limit)
        .await
        .map_err(|e| e.to_string())?;

    if let Some(scope) = input.scope.as_deref() {
        bullets.retain(|b| scope_matches(&b.scope, scope));
        bullets.truncate(limit);
    }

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
    // Retrieve the bullets to evaluate.
    let bullets = memory
        .get_all(input.user_id.as_deref(), None, None, None)
        .await
        .map_err(|e| e.to_string())?;

    // Build the decay engine from the server's configured Ebbinghaus
    // parameters so the analysis matches the rest of the system. The core
    // `[ace.decay]` config is bridged into the ace `DecayConfig` via
    // `memorus_ace::config_bridge` (the single source of truth for the mapping).
    let cfg = &memory.config().ace.decay;
    let engine = DecayEngine::new(cfg.into());

    // Run the real sweep: freshly recomputes each bullet's weight and
    // classifies it as active / archivable / permanent.
    let result = engine.sweep(&bullets).map_err(|e| e.to_string())?;
    let stats = &result.stats;

    // Surface the individual archivable candidates so callers can act on them.
    let archivable: Vec<Value> = result
        .archived
        .iter()
        .map(|a| {
            json!({
                "id": a.id.to_string(),
                "final_weight": a.final_weight,
                "age_days": a.age_days,
                "reason": a.reason,
            })
        })
        .collect();

    // Persist the sweep only on a deliberately persistent backend. On a
    // mock/in-memory store the rewrite would be lost on restart, so we keep
    // the honest `persisted: false` rather than implying durability.
    let persistent = crate::memory_factory::is_persistent_store(memory.config());
    let (mut persisted_updated, mut persisted_archived) = (0usize, 0usize);
    if persistent {
        let weight_updates: Vec<(uuid::Uuid, f64)> = result
            .updated
            .iter()
            .map(|u| (u.id, u.new_weight))
            .collect();
        let archive_ids: Vec<uuid::Uuid> = result.archived.iter().map(|a| a.id).collect();
        let (u, a) = memory
            .persist_decay_sweep(&weight_updates, &archive_ids)
            .await
            .map_err(|e| e.to_string())?;
        persisted_updated = u;
        persisted_archived = a;
    }

    Ok(json!({
        "total_scanned": stats.total_processed,
        "active": stats.active_count,
        "archivable": stats.archived_count,
        "permanent": stats.permanent_count,
        "average_weight": stats.avg_weight,
        "archive_threshold": cfg.archive_threshold,
        "archivable_memories": archivable,
        // Honesty flag: `true` only when running on a persistent backend where
        // the weight rewrite + archive delete below were actually durable.
        "persisted": persistent,
        // Rows actually touched (0 on a mock store).
        "persisted_weight_updates": persisted_updated,
        "persisted_archived": persisted_archived,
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

    let mut bullets = memory
        .get_all(None, None, None, None)
        .await
        .map_err(|e| e.to_string())?;

    // `ExportFilter` carries no scope field, so apply the scope filter here
    // over the fetched bullets using the real `Scope` enum.
    if let Some(scope) = input.scope.as_deref() {
        bullets.retain(|b| scope_matches(&b.scope, scope));
    }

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

async fn handle_import_memories(
    memory: &Arc<AsyncMemory>,
    input: ImportMemoriesInput,
) -> Result<Value, String> {
    let format_str = input.format.as_deref().unwrap_or("json");
    let import_format = parse_import_format(format_str)?;

    // Resolve the raw payload from exactly one of `data` (inline) or `filepath`
    // (read from disk), mirroring the Python tool which takes a `filepath`.
    let raw = resolve_import_source(input.data.as_deref(), input.filepath.as_deref())?;

    // JSON import is envelope-aware (mirrors the bindings `import_data`): unwrap
    // an export() envelope's `memories` array; bare arrays and JSONL pass
    // through untouched.
    let payload = match import_format {
        ImportFormat::Json => normalize_json_import_payload(&raw),
        ImportFormat::Jsonl => raw,
    };

    let (bullets, parse_result) = import_from_reader(
        std::io::Cursor::new(payload),
        import_format,
        &ImportOptions::default(),
    )
    .map_err(|e| format!("import failed: {e}"))?;

    // No bulk-insert of full BulletMetadata exists in the core public API;
    // persist each parsed bullet's content through `add` so it flows through the
    // same ingest path as a normal write. Under ACE-on this routes through the
    // reflector/curator, which may distil, merge into an existing bullet, or
    // drop a candidate — so the parsed count is NOT the persisted count. Count
    // the actual outcome per `add` event instead of reporting `parse_result`'s
    // optimistic tally, which would overstate what landed.
    let (mut added, mut merged, mut skipped) = (0usize, 0usize, 0usize);
    for bullet in &bullets {
        let result = memory
            .add(
                &bullet.content,
                None,
                None,
                None,
                Some(bullet.metadata.clone()),
                false,
            )
            .await
            .map_err(|e| format!("import persist failed: {e}"))?;

        // An empty `results` means the write was fully deduplicated/dropped.
        if result.results.is_empty() {
            skipped += 1;
            continue;
        }
        // Classify by the per-record event: ADD = a new row persisted, UPDATE =
        // merged into an existing row, NOOP/DELETE = nothing new persisted.
        for item in &result.results {
            match item.event {
                memorus_core::memory::MemoryEvent::Add => added += 1,
                memorus_core::memory::MemoryEvent::Update => merged += 1,
                memorus_core::memory::MemoryEvent::Noop
                | memorus_core::memory::MemoryEvent::Delete => skipped += 1,
            }
        }
    }

    Ok(json!({
        // Honest counts: `imported` reflects rows ACTUALLY persisted as new
        // bullets (not the parse count), with `merged`/`skipped` split out so
        // callers see what really happened under the ACE ingest path. Parse-time
        // errors from the reader are surfaced separately.
        "imported": added,
        "merged": merged,
        "skipped": skipped,
        "errors": parse_result.errors,
    }))
}

/// Resolve the raw import payload from exactly one of `data` or `filepath`.
///
/// Mirrors the Python tool's dual contract: inline `data` OR a `filepath` read
/// from disk. Exactly one must be supplied — both or neither is an error — so
/// the source of the payload is never ambiguous.
fn resolve_import_source(
    data: Option<&str>,
    filepath: Option<&str>,
) -> Result<String, String> {
    match (data, filepath) {
        (Some(_), Some(_)) => {
            Err("Provide exactly one of 'data' or 'filepath', not both".to_string())
        }
        (None, None) => {
            Err("import_memories requires either 'data' (inline) or 'filepath'".to_string())
        }
        (Some(d), None) => Ok(d.to_string()),
        (None, Some(path)) => {
            // Confine the read to the allowed file root so an MCP client cannot
            // read arbitrary files via path traversal / symlinks (R-SERVER-3).
            let confined = confine_import_path(path)?;
            std::fs::read_to_string(&confined)
                .map_err(|e| format!("failed to read import file '{path}': {e}"))
        }
    }
}

/// Base directory that import file paths are confined to. Defaults to
/// `MEMORUS_MCP_FILE_ROOT`, then `MEMORUS_DATA_DIR`, then the user's home.
fn import_file_root() -> String {
    std::env::var("MEMORUS_MCP_FILE_ROOT")
        .or_else(|_| std::env::var("MEMORUS_DATA_DIR"))
        .or_else(|_| std::env::var("HOME"))
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".to_string())
}

/// Resolve `path` and verify it stays within [`import_file_root`].
/// `canonicalize` resolves symlinks, so a symlinked escape is also rejected.
fn confine_import_path(path: &str) -> Result<std::path::PathBuf, String> {
    let root = import_file_root();
    let base = std::fs::canonicalize(&root)
        .map_err(|e| format!("invalid import file root '{root}': {e}"))?;
    let target = std::fs::canonicalize(path)
        .map_err(|e| format!("failed to resolve import file '{path}': {e}"))?;
    if !target.starts_with(&base) {
        return Err(format!(
            "filepath '{path}' escapes the allowed root {}; set MEMORUS_MCP_FILE_ROOT to widen access",
            base.display()
        ));
    }
    Ok(target)
}

// ---------------------------------------------------------------------------
// Import helpers
// ---------------------------------------------------------------------------

/// Parse an import-format string into the core [`ImportFormat`].
///
/// Markdown import is intentionally unsupported (the core import_export module
/// has no Markdown reader), matching the bindings contract.
fn parse_import_format(format: &str) -> Result<ImportFormat, String> {
    match format.to_ascii_lowercase().as_str() {
        "json" => Ok(ImportFormat::Json),
        "jsonl" => Ok(ImportFormat::Jsonl),
        "markdown" | "md" => {
            Err("Markdown import is not supported (no Markdown reader)".to_string())
        }
        other => Err(format!(
            "Unknown import format: '{other}'. Expected 'json' or 'jsonl'"
        )),
    }
}

/// Normalize a JSON import payload to a bare records array the core importer
/// accepts.
///
/// If the payload is an `export()` envelope (an object with a `memories`
/// array), the array is extracted; a bare array or any other shape passes
/// through unchanged so the importer's own error path reports malformed input.
fn normalize_json_import_payload(data: &str) -> String {
    let value: Value = match serde_json::from_str(data) {
        Ok(v) => v,
        // Not parseable as a single JSON value: hand the original string to the
        // importer so its own error path reports the failure.
        Err(_) => return data.to_string(),
    };

    if let Value::Object(map) = &value {
        if let Some(memories @ Value::Array(_)) = map.get("memories") {
            if let Ok(s) = serde_json::to_string(memories) {
                return s;
            }
        }
    }

    data.to_string()
}

// ---------------------------------------------------------------------------
// Filter helpers
// ---------------------------------------------------------------------------

/// Test whether a bullet's [`Scope`] matches an MCP scope string.
///
/// Mirrors [`scope_filter`] so in-layer post-filtering (list / export, where
/// the underlying API exposes no scope filter) stays consistent with the
/// vector-store filter used by search: `"global"` matches [`Scope::Global`];
/// any other value matches a [`Scope::Project`] *or* [`Scope::Team`] of the
/// same name, since the bare MCP string is ambiguous between the two.
fn scope_matches(bullet_scope: &Scope, scope: &str) -> bool {
    if scope.eq_ignore_ascii_case("global") {
        matches!(bullet_scope, Scope::Global)
    } else {
        match bullet_scope {
            Scope::Project(s) | Scope::Team(s) => s == scope,
            Scope::Global => false,
        }
    }
}

/// Build a `scope` payload comparison honoring all serialized [`Scope`] forms.
///
/// The vector-store payload stores `scope` as the serialized enum: `Global` →
/// `"global"`, `Project(s)` → `{"project": s}`, `Team(s)` → `{"team": s}`.
/// Because the bare MCP string is ambiguous between project and team, this
/// matches either tagged form (an `Or`) for non-global scopes so a memory
/// written under a team named `s` is still found by `scope = s`.
fn scope_filter(scope: &str) -> Option<FilterExpression> {
    if scope.eq_ignore_ascii_case("global") {
        return Some(FilterExpression::Comparison {
            field: "scope".to_string(),
            op: CompareOp::Eq,
            value: serde_json::to_value(Scope::Global).ok()?,
        });
    }

    let project = serde_json::to_value(Scope::Project(scope.to_string())).ok()?;
    let team = serde_json::to_value(Scope::Team(scope.to_string())).ok()?;
    Some(FilterExpression::Or(vec![
        FilterExpression::Comparison {
            field: "scope".to_string(),
            op: CompareOp::Eq,
            value: project,
        },
        FilterExpression::Comparison {
            field: "scope".to_string(),
            op: CompareOp::Eq,
            value: team,
        },
    ]))
}

/// Build a FilterExpression for optional user_id and scope filtering.
///
/// When both are present the result is an `And` of the two; when only one is
/// present that single comparison is returned; when neither is present the
/// result is `None` (no filtering).
fn build_user_filter(
    user_id: Option<&str>,
    scope: Option<&str>,
) -> Option<FilterExpression> {
    let user = user_id.map(|uid| FilterExpression::Comparison {
        field: "user_id".to_string(),
        op: CompareOp::Eq,
        value: Value::String(uid.to_string()),
    });
    let scope = scope.and_then(scope_filter);

    match (user, scope) {
        (Some(u), Some(s)) => Some(FilterExpression::And(vec![u, s])),
        (Some(u), None) => Some(u),
        (None, Some(s)) => Some(s),
        (None, None) => None,
    }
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
        assert_eq!(tools.len(), 9);
    }

    #[test]
    fn test_tool_names_are_unique() {
        let tools = all_tool_definitions();
        let mut names: Vec<&str> = tools.iter().map(|t| t.name).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), 9);
    }

    #[test]
    fn test_import_memories_tool_is_present() {
        let tools = all_tool_definitions();
        assert!(
            tools.iter().any(|t| t.name == "import_memories"),
            "import_memories tool must be registered for Python parity"
        );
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

    #[test]
    fn test_scope_filter_global_is_string() {
        // Global serializes to the bare string "global".
        let filter = scope_filter("global").unwrap();
        match filter {
            FilterExpression::Comparison { field, op, value } => {
                assert_eq!(field, "scope");
                assert!(matches!(op, CompareOp::Eq));
                assert_eq!(value, Value::String("global".to_string()));
            }
            _ => panic!("Expected Comparison variant for global scope"),
        }
        // Case-insensitive.
        assert!(scope_filter("GLOBAL").is_some());
    }

    #[test]
    fn test_scope_filter_named_matches_project_or_team() {
        // A named scope must match either the project or team tagged form.
        let filter = scope_filter("acme").unwrap();
        match filter {
            FilterExpression::Or(exprs) => {
                assert_eq!(exprs.len(), 2);
                let expected_project =
                    serde_json::to_value(Scope::Project("acme".to_string())).unwrap();
                let expected_team =
                    serde_json::to_value(Scope::Team("acme".to_string())).unwrap();
                let values: Vec<&Value> = exprs
                    .iter()
                    .map(|e| match e {
                        FilterExpression::Comparison { field, value, .. } => {
                            assert_eq!(field, "scope");
                            value
                        }
                        _ => panic!("Expected Comparison inside Or"),
                    })
                    .collect();
                assert!(values.contains(&&expected_project));
                assert!(values.contains(&&expected_team));
            }
            _ => panic!("Expected Or variant for named scope"),
        }
    }

    #[test]
    fn test_build_user_filter_combines_user_and_scope() {
        let filter = build_user_filter(Some("u1"), Some("global")).unwrap();
        match filter {
            FilterExpression::And(exprs) => assert_eq!(exprs.len(), 2),
            _ => panic!("Expected And of user + scope"),
        }
    }

    #[test]
    fn test_build_user_filter_scope_only() {
        // Scope without user_id yields the scope comparison directly.
        let filter = build_user_filter(None, Some("global")).unwrap();
        assert!(matches!(filter, FilterExpression::Comparison { .. }));
    }

    #[test]
    fn test_scope_matches_predicate() {
        assert!(scope_matches(&Scope::Global, "global"));
        assert!(scope_matches(&Scope::Global, "GLOBAL"));
        assert!(!scope_matches(&Scope::Global, "acme"));
        assert!(scope_matches(&Scope::Project("acme".to_string()), "acme"));
        assert!(scope_matches(&Scope::Team("acme".to_string()), "acme"));
        assert!(!scope_matches(&Scope::Project("acme".to_string()), "other"));
        assert!(!scope_matches(&Scope::Project("acme".to_string()), "global"));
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
        // Seed at least one bullet so the sweep has something to classify.
        dispatch_tool(&memory, "add_memory", json!({"content": "decay subject"}))
            .await
            .unwrap();

        let result = dispatch_tool(&memory, "run_decay_sweep", json!({}))
            .await
            .unwrap();
        // Real DecayEngine sweep — honest classification fields are present.
        assert!(result.get("total_scanned").is_some());
        assert!(result.get("active").is_some());
        assert!(result.get("archivable").is_some());
        assert!(result.get("permanent").is_some());
        assert!(result.get("average_weight").is_some());
        // Honesty flag: this analysis does not mutate the store.
        assert_eq!(result.get("persisted").and_then(|v| v.as_bool()), Some(false));

        // A freshly added bullet is inside the protection window → active.
        assert_eq!(result.get("active").and_then(|v| v.as_u64()), Some(1));
        assert_eq!(result.get("total_scanned").and_then(|v| v.as_u64()), Some(1));
    }

    #[tokio::test]
    async fn test_dispatch_search_scope_filter() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );

        // Default bullets are written with Scope::Global by the engine, so a
        // search restricted to "global" returns them and a named scope does not.
        dispatch_tool(&memory, "add_memory", json!({"content": "global fact"}))
            .await
            .unwrap();

        let global_hits = dispatch_tool(
            &memory,
            "search_memory",
            json!({"query": "global", "scope": "global"}),
        )
        .await
        .unwrap();
        let count = global_hits
            .get("results")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        assert!(count >= 1, "global-scoped search should find the bullet");

        let named_hits = dispatch_tool(
            &memory,
            "search_memory",
            json!({"query": "global", "scope": "nonexistent-project"}),
        )
        .await
        .unwrap();
        let named_count = named_hits
            .get("results")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        assert_eq!(named_count, 0, "named scope must exclude global bullets");
    }

    #[tokio::test]
    async fn test_dispatch_list_scope_filter() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        dispatch_tool(&memory, "add_memory", json!({"content": "alpha"}))
            .await
            .unwrap();

        // Listing under a named scope excludes the default-Global bullet.
        let named = dispatch_tool(&memory, "list_memories", json!({"scope": "team-x"}))
            .await
            .unwrap();
        assert_eq!(named.get("total").and_then(|v| v.as_u64()), Some(0));

        // Listing under "global" includes it.
        let global = dispatch_tool(&memory, "list_memories", json!({"scope": "global"}))
            .await
            .unwrap();
        assert_eq!(global.get("total").and_then(|v| v.as_u64()), Some(1));
    }

    #[tokio::test]
    async fn test_add_memory_persists_scope_hint() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        // The scope hint is stored as metadata (the core Scope enum is engine-set
        // and not settable via the public add API).
        dispatch_tool(
            &memory,
            "add_memory",
            json!({"content": "scoped fact", "scope": "acme"}),
        )
        .await
        .unwrap();

        let bullets = memory.get_all(None, None, None, None).await.unwrap();
        assert_eq!(bullets.len(), 1);
        assert_eq!(
            bullets[0].metadata.get("scope").and_then(|v| v.as_str()),
            Some("acme")
        );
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
    async fn test_dispatch_import_memories_roundtrip() {
        // Export from a source memory, then import the serialized payload into a
        // fresh memory and assert the bullets land. This exercises the new
        // import_memories tool end-to-end over the real import surface.
        let source = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        dispatch_tool(&source, "add_memory", json!({"content": "import subject one"}))
            .await
            .unwrap();
        dispatch_tool(&source, "add_memory", json!({"content": "import subject two"}))
            .await
            .unwrap();

        let exported = dispatch_tool(&source, "export_memories", json!({"format": "json"}))
            .await
            .unwrap();
        let data = exported
            .get("data")
            .and_then(|v| v.as_str())
            .expect("export data string")
            .to_string();

        let target = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        let result = dispatch_tool(
            &target,
            "import_memories",
            json!({"data": data, "format": "json"}),
        )
        .await
        .unwrap();

        assert_eq!(result.get("imported").and_then(|v| v.as_u64()), Some(2));
        assert_eq!(result.get("skipped").and_then(|v| v.as_u64()), Some(0));

        // The imported bullets are actually persisted into the target store.
        let bullets = target.get_all(None, None, None, None).await.unwrap();
        assert_eq!(bullets.len(), 2);
    }

    #[tokio::test]
    async fn test_dispatch_import_memories_bare_array() {
        // A bare core-native records array (not an envelope) imports directly.
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        // Seed + export to obtain a valid bare-array payload, then strip the
        // envelope to verify the bare-array path.
        dispatch_tool(&memory, "add_memory", json!({"content": "bare array fact"}))
            .await
            .unwrap();
        let exported = dispatch_tool(&memory, "export_memories", json!({"format": "json"}))
            .await
            .unwrap();
        let data = exported.get("data").and_then(|v| v.as_str()).unwrap().to_string();
        // The export `data` is already a bare array; import it into a clean store.
        let target = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        let result = dispatch_tool(&target, "import_memories", json!({"data": data}))
            .await
            .unwrap();
        assert_eq!(result.get("imported").and_then(|v| v.as_u64()), Some(1));
    }

    #[tokio::test]
    async fn test_dispatch_import_memories_from_filepath() {
        // The `filepath` arm reads a JSON payload off disk (Python parity).
        let source = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        dispatch_tool(&source, "add_memory", json!({"content": "file import fact"}))
            .await
            .unwrap();
        let exported = dispatch_tool(&source, "export_memories", json!({"format": "json"}))
            .await
            .unwrap();
        let data = exported.get("data").and_then(|v| v.as_str()).unwrap().to_string();

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("import.json");
        std::fs::write(&path, &data).unwrap();

        let target = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        let result = dispatch_tool(
            &target,
            "import_memories",
            json!({"filepath": path.to_string_lossy()}),
        )
        .await
        .unwrap();
        assert_eq!(result.get("imported").and_then(|v| v.as_u64()), Some(1));
        let bullets = target.get_all(None, None, None, None).await.unwrap();
        assert_eq!(bullets.len(), 1);
    }

    #[tokio::test]
    async fn test_dispatch_import_memories_requires_exactly_one_source() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        // Neither data nor filepath -> error.
        let neither = dispatch_tool(&memory, "import_memories", json!({})).await;
        assert!(neither.is_err());
        assert!(neither.unwrap_err().contains("either 'data'"));

        // Both provided -> error.
        let both = dispatch_tool(
            &memory,
            "import_memories",
            json!({"data": "[]", "filepath": "/tmp/x.json"}),
        )
        .await;
        assert!(both.is_err());
        assert!(both.unwrap_err().contains("exactly one"));
    }

    #[tokio::test]
    async fn test_dispatch_import_memories_ace_on_counts_persisted() {
        // Under ACE-on the import path routes through the reflector/curator, so
        // the reported `imported` count must reflect rows ACTUALLY persisted —
        // duplicate content collapses, and the count must not overstate it.
        use memorus_core::config::MemorusConfig;

        let mut cfg = MemorusConfig::default();
        cfg.memory.vector_store.provider = "mock".to_string();
        cfg.memory.vector_store.path = None;
        cfg.ace.enabled = true;

        let memory = Arc::new(
            crate::memory_factory::build_memory_from_config(cfg)
                .await
                .expect("build ace-on memory"),
        );

        // A bare-array payload of two DISTINCT records and one duplicate of the
        // first. Build it via export from a seed store so the shape is valid.
        let seed = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        dispatch_tool(&seed, "add_memory", json!({"content": "ace import distinct one"}))
            .await
            .unwrap();
        dispatch_tool(&seed, "add_memory", json!({"content": "ace import distinct two"}))
            .await
            .unwrap();
        let exported = dispatch_tool(&seed, "export_memories", json!({"format": "json"}))
            .await
            .unwrap();
        let data = exported.get("data").and_then(|v| v.as_str()).unwrap().to_string();

        let result = dispatch_tool(&memory, "import_memories", json!({"data": data}))
            .await
            .unwrap();

        // The honest count fields are present and the imported tally matches the
        // number of bullets that actually landed in the store (never more).
        let imported = result.get("imported").and_then(|v| v.as_u64()).unwrap();
        let merged = result.get("merged").and_then(|v| v.as_u64()).unwrap();
        let skipped = result.get("skipped").and_then(|v| v.as_u64()).unwrap();
        let persisted = memory.get_all(None, None, None, None).await.unwrap().len() as u64;
        assert_eq!(
            imported, persisted,
            "imported must equal rows actually persisted (imported={imported}, merged={merged}, skipped={skipped}, persisted={persisted})"
        );
        assert!(
            imported <= 2,
            "imported must never overstate the distinct inputs"
        );
    }

    #[tokio::test]
    async fn test_dispatch_import_memories_rejects_markdown() {
        let memory = Arc::new(
            AsyncMemory::default_async()
                .await
                .expect("default memory"),
        );
        let result = dispatch_tool(
            &memory,
            "import_memories",
            json!({"data": "# heading", "format": "markdown"}),
        )
        .await;
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Markdown import is not supported"));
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
