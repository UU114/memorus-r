//! Rust types <-> serde_json::Value conversions for napi-rs.
//!
//! BulletMetadata, SearchResult, AddResult, HistoryEntry are converted to
//! serde_json::Value objects that napi-rs serializes directly to JS objects.

use serde_json::{json, Value};
use std::collections::HashMap;

use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::memory::{AddResult, HistoryEntry, MemoryEvent, SearchResult};
use memorus_core::models::BulletMetadata;

// ---------------------------------------------------------------------------
// Options parsing
// ---------------------------------------------------------------------------

/// Parsed options from the `add()` JS options object.
pub struct AddOptions {
    pub user_id: Option<String>,
    pub agent_id: Option<String>,
    pub run_id: Option<String>,
    pub metadata: Option<HashMap<String, Value>>,
    pub infer: bool,
}

/// Parse the `options` object passed to `Memory.add()`.
///
/// Supports keys: userId, agentId, runId, metadata, infer.
pub fn parse_add_options(options: Option<Value>) -> AddOptions {
    let Some(opts) = options else {
        return AddOptions {
            user_id: None,
            agent_id: None,
            run_id: None,
            metadata: None,
            infer: false,
        };
    };
    let user_id = opts
        .get("userId")
        .and_then(|v| v.as_str())
        .map(String::from);
    let agent_id = opts
        .get("agentId")
        .and_then(|v| v.as_str())
        .map(String::from);
    let run_id = opts
        .get("runId")
        .and_then(|v| v.as_str())
        .map(String::from);
    let infer = opts
        .get("infer")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let metadata = opts.get("metadata").and_then(|v| {
        serde_json::from_value::<HashMap<String, Value>>(v.clone()).ok()
    });
    AddOptions {
        user_id,
        agent_id,
        run_id,
        metadata,
        infer,
    }
}

/// Parsed options from the `search()` JS options object.
pub struct SearchOptions {
    pub limit: Option<usize>,
    pub threshold: Option<f64>,
    pub filters: Option<FilterExpression>,
}

/// Parse the `options` object passed to `Memory.search()`.
///
/// Supports keys: limit, threshold, filters.
pub fn parse_search_options(options: Option<Value>) -> SearchOptions {
    let Some(opts) = options else {
        return SearchOptions {
            limit: None,
            threshold: None,
            filters: None,
        };
    };
    let limit = opts
        .get("limit")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let threshold = opts.get("threshold").and_then(|v| v.as_f64());
    let filters = opts.get("filters").and_then(parse_filter_expression);
    SearchOptions {
        limit,
        threshold,
        filters,
    }
}

/// Parse a JS FilterExpression value into a Rust FilterExpression.
///
/// Expects serde externally-tagged enum format:
/// - `{ "And": [...] }`
/// - `{ "Or": [...] }`
/// - `{ "Not": { ... } }`
/// - `{ "Comparison": { "field": "...", "op": "...", "value": ... } }`
fn parse_filter_expression(value: &Value) -> Option<FilterExpression> {
    let obj = value.as_object()?;

    if let Some(children) = obj.get("And") {
        let arr = children.as_array()?;
        let exprs: Vec<FilterExpression> = arr.iter().filter_map(parse_filter_expression).collect();
        return Some(FilterExpression::And(exprs));
    }

    if let Some(children) = obj.get("Or") {
        let arr = children.as_array()?;
        let exprs: Vec<FilterExpression> = arr.iter().filter_map(parse_filter_expression).collect();
        return Some(FilterExpression::Or(exprs));
    }

    if let Some(child) = obj.get("Not") {
        let inner = parse_filter_expression(child)?;
        return Some(FilterExpression::Not(Box::new(inner)));
    }

    if let Some(comp) = obj.get("Comparison") {
        let comp_obj = comp.as_object()?;
        let field = comp_obj.get("field")?.as_str()?.to_string();
        // Reject injection-bearing field names at the untrusted boundary (fail-closed).
        if !FilterExpression::is_safe_field_name(&field) {
            return None;
        }
        let op_str = comp_obj.get("op")?.as_str()?;
        let op = parse_compare_op(op_str)?;
        let value = comp_obj.get("value")?.clone();
        return Some(FilterExpression::Comparison { field, op, value });
    }

    None
}

/// Parse a CompareOp string (snake_case) into the Rust enum variant.
fn parse_compare_op(s: &str) -> Option<CompareOp> {
    match s {
        "eq" => Some(CompareOp::Eq),
        "ne" => Some(CompareOp::Ne),
        "gt" => Some(CompareOp::Gt),
        "gte" => Some(CompareOp::Gte),
        "lt" => Some(CompareOp::Lt),
        "lte" => Some(CompareOp::Lte),
        "in" => Some(CompareOp::In),
        "nin" => Some(CompareOp::Nin),
        "contains" => Some(CompareOp::Contains),
        "i_contains" => Some(CompareOp::IContains),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Result conversions
// ---------------------------------------------------------------------------

/// Convert an AddResult to a JS-compatible JSON value.
///
/// Returns `{ results: [{ id, memory, event }] }`.
pub fn add_result_to_js(result: &AddResult) -> Value {
    let items: Vec<Value> = result
        .results
        .iter()
        .map(|item| {
            json!({
                "id": item.id,
                "memory": item.memory,
                "event": memory_event_to_str(&item.event),
            })
        })
        .collect();
    json!({ "results": items })
}

/// Convert a BulletMetadata to a JS-compatible JSON value.
pub fn bullet_to_js(bullet: &BulletMetadata) -> Value {
    json!({
        "id": bullet.id.to_string(),
        "content": bullet.content,
        "hash": bullet.hash,
        "section": serde_json::to_value(&bullet.section).unwrap_or_default(),
        "knowledgeType": serde_json::to_value(&bullet.knowledge_type).unwrap_or_default(),
        "instructivityScore": bullet.instructivity_score,
        "recallCount": bullet.recall_count,
        "lastRecall": bullet.last_recall.map(|dt| dt.to_rfc3339()),
        "decayWeight": bullet.decay_weight,
        "relatedTools": bullet.related_tools,
        "relatedFiles": bullet.related_files,
        "keyEntities": bullet.key_entities,
        "tags": bullet.tags,
        "distilledRule": bullet.distilled_rule,
        "sourceType": serde_json::to_value(&bullet.source_type).unwrap_or_default(),
        "scope": serde_json::to_value(&bullet.scope).unwrap_or_default(),
        "schemaVersion": bullet.schema_version,
        "incompatibleTags": bullet.incompatible_tags,
        "metadata": bullet.metadata,
        "userId": bullet.user_id,
        "agentId": bullet.agent_id,
        "runId": bullet.run_id,
        "createdAt": bullet.created_at.to_rfc3339(),
        "updatedAt": bullet.updated_at.to_rfc3339(),
    })
}

/// Convert a SearchResult to a JS-compatible JSON value.
///
/// STORY-R102 — emits `verifiedStatus` and `trustScore` (camelCase for JS
/// consumers) only when the verifier populated them. Absent keys preserve
/// the pre-R102 shape for verifier-off deployments.
pub fn search_result_to_js(result: &SearchResult) -> Value {
    let mut obj = json!({
        "id": result.id,
        "memory": result.memory,
        "score": result.score,
        "metadata": result.metadata,
    });
    let map = obj.as_object_mut().expect("search_result_to_js object");
    if let Some(status) = result.verified_status {
        if let Ok(v) = serde_json::to_value(status) {
            map.insert("verifiedStatus".to_string(), v);
        }
    }
    if let Some(trust) = result.trust_score {
        if let Some(n) = serde_json::Number::from_f64(trust as f64) {
            map.insert("trustScore".to_string(), Value::Number(n));
        }
    }
    obj
}

/// Convert a HistoryEntry to a JS-compatible JSON value.
pub fn history_entry_to_js(entry: &HistoryEntry) -> Value {
    json!({
        "id": entry.id,
        "memoryId": entry.memory_id,
        "oldMemory": entry.old_memory,
        "newMemory": entry.new_memory,
        "event": memory_event_to_str(&entry.event),
        "createdAt": entry.created_at.to_rfc3339(),
    })
}

/// Convert a MemoryEvent to its string representation.
fn memory_event_to_str(event: &MemoryEvent) -> &'static str {
    match event {
        MemoryEvent::Add => "ADD",
        MemoryEvent::Update => "UPDATE",
        MemoryEvent::Delete => "DELETE",
        MemoryEvent::Noop => "NOOP",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use memorus_core::memory::{AddResult, AddResultItem, HistoryEntry, MemoryEvent, SearchResult};

    #[test]
    fn test_parse_add_options_none() {
        let opts = parse_add_options(None);
        assert!(opts.user_id.is_none());
        assert!(opts.agent_id.is_none());
        assert!(opts.run_id.is_none());
        assert!(opts.metadata.is_none());
        assert!(!opts.infer);
    }

    #[test]
    fn test_parse_add_options_with_values() {
        let val = json!({
            "userId": "user-1",
            "agentId": "agent-1",
            "runId": "run-1",
            "infer": true,
            "metadata": { "key": "value" }
        });
        let opts = parse_add_options(Some(val));
        assert_eq!(opts.user_id.as_deref(), Some("user-1"));
        assert_eq!(opts.agent_id.as_deref(), Some("agent-1"));
        assert_eq!(opts.run_id.as_deref(), Some("run-1"));
        assert!(opts.infer);
        assert!(opts.metadata.is_some());
        assert_eq!(
            opts.metadata.unwrap().get("key").unwrap(),
            &Value::String("value".to_string())
        );
    }

    #[test]
    fn test_parse_search_options_none() {
        let opts = parse_search_options(None);
        assert!(opts.limit.is_none());
        assert!(opts.threshold.is_none());
        assert!(opts.filters.is_none());
    }

    #[test]
    fn test_parse_search_options_with_values() {
        let val = json!({ "limit": 10, "threshold": 0.5 });
        let opts = parse_search_options(Some(val));
        assert_eq!(opts.limit, Some(10));
        assert!((opts.threshold.unwrap() - 0.5).abs() < f64::EPSILON);
        assert!(opts.filters.is_none());
    }

    #[test]
    fn test_parse_search_options_with_filters() {
        let val = json!({
            "limit": 5,
            "filters": {
                "And": [
                    {
                        "Comparison": {
                            "field": "section",
                            "op": "eq",
                            "value": "debugging"
                        }
                    },
                    {
                        "Comparison": {
                            "field": "tags",
                            "op": "contains",
                            "value": "rust"
                        }
                    }
                ]
            }
        });
        let opts = parse_search_options(Some(val));
        assert_eq!(opts.limit, Some(5));
        assert!(opts.filters.is_some());

        let filters = opts.filters.unwrap();
        match filters {
            FilterExpression::And(ref exprs) => assert_eq!(exprs.len(), 2),
            _ => panic!("Expected And expression"),
        }
    }

    #[test]
    fn test_parse_filter_expression_comparison() {
        let val = json!({
            "Comparison": {
                "field": "user_id",
                "op": "eq",
                "value": "user-1"
            }
        });
        let filter = parse_filter_expression(&val).unwrap();
        match filter {
            FilterExpression::Comparison { field, op, value } => {
                assert_eq!(field, "user_id");
                assert_eq!(op, CompareOp::Eq);
                assert_eq!(value, Value::String("user-1".to_string()));
            }
            _ => panic!("Expected Comparison"),
        }
    }

    #[test]
    fn test_parse_filter_expression_not() {
        let val = json!({
            "Not": {
                "Comparison": {
                    "field": "agent_id",
                    "op": "eq",
                    "value": null
                }
            }
        });
        let filter = parse_filter_expression(&val).unwrap();
        match filter {
            FilterExpression::Not(inner) => {
                match *inner {
                    FilterExpression::Comparison { ref field, ref op, ref value } => {
                        assert_eq!(field, "agent_id");
                        assert_eq!(*op, CompareOp::Eq);
                        assert_eq!(*value, Value::Null);
                    }
                    _ => panic!("Expected inner Comparison"),
                }
            }
            _ => panic!("Expected Not"),
        }
    }

    #[test]
    fn test_parse_filter_expression_or() {
        let val = json!({
            "Or": [
                {
                    "Comparison": {
                        "field": "instructivity_score",
                        "op": "gte",
                        "value": 80
                    }
                },
                {
                    "Comparison": {
                        "field": "section",
                        "op": "eq",
                        "value": "commands"
                    }
                }
            ]
        });
        let filter = parse_filter_expression(&val).unwrap();
        match filter {
            FilterExpression::Or(ref exprs) => assert_eq!(exprs.len(), 2),
            _ => panic!("Expected Or expression"),
        }
    }

    #[test]
    fn test_parse_filter_all_ops() {
        let ops = vec![
            ("eq", CompareOp::Eq),
            ("ne", CompareOp::Ne),
            ("gt", CompareOp::Gt),
            ("gte", CompareOp::Gte),
            ("lt", CompareOp::Lt),
            ("lte", CompareOp::Lte),
            ("in", CompareOp::In),
            ("nin", CompareOp::Nin),
            ("contains", CompareOp::Contains),
            ("i_contains", CompareOp::IContains),
        ];
        for (op_str, expected_op) in ops {
            assert_eq!(parse_compare_op(op_str), Some(expected_op));
        }
        assert_eq!(parse_compare_op("unknown"), None);
    }

    #[test]
    fn test_parse_filter_invalid_input() {
        // Null value
        assert!(parse_filter_expression(&Value::Null).is_none());
        // Empty object
        assert!(parse_filter_expression(&json!({})).is_none());
        // Unknown key
        assert!(parse_filter_expression(&json!({"Unknown": []})).is_none());
        // Missing fields in Comparison
        assert!(parse_filter_expression(&json!({"Comparison": {"field": "x"}})).is_none());
    }

    #[test]
    fn test_add_result_to_js() {
        let result = AddResult {
            results: vec![AddResultItem {
                id: "id-1".to_string(),
                memory: "test memory".to_string(),
                event: MemoryEvent::Add,
            }],
        };
        let js = add_result_to_js(&result);
        let items = js["results"].as_array().unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["id"], "id-1");
        assert_eq!(items[0]["event"], "ADD");
    }

    #[test]
    fn test_bullet_to_js() {
        let bullet = BulletMetadata::new("test content".to_string());
        let js = bullet_to_js(&bullet);
        assert_eq!(js["content"], "test content");
        assert!(js["createdAt"].as_str().is_some());
        assert!(js["updatedAt"].as_str().is_some());
        assert!(js["id"].as_str().is_some());
    }

    #[test]
    fn test_search_result_to_js() {
        let result = SearchResult {
            id: "s-1".to_string(),
            memory: "found memory".to_string(),
            score: 0.95,
            metadata: HashMap::new(),
            verified_status: None,
            trust_score: None,
            dropped_stale_count: 0,
        };
        let js = search_result_to_js(&result);
        assert_eq!(js["id"], "s-1");
        assert_eq!(js["memory"], "found memory");
        assert!((js["score"].as_f64().unwrap() - 0.95).abs() < f64::EPSILON);
        // STORY-R102 — default verifier-off result must omit trust fields.
        assert!(js.get("verifiedStatus").is_none());
        assert!(js.get("trustScore").is_none());
    }

    #[test]
    fn test_memory_event_to_str() {
        assert_eq!(memory_event_to_str(&MemoryEvent::Add), "ADD");
        assert_eq!(memory_event_to_str(&MemoryEvent::Update), "UPDATE");
        assert_eq!(memory_event_to_str(&MemoryEvent::Delete), "DELETE");
        assert_eq!(memory_event_to_str(&MemoryEvent::Noop), "NOOP");
    }

    #[test]
    fn test_history_entry_to_js() {
        let entry = HistoryEntry {
            id: "h-1".to_string(),
            memory_id: "m-1".to_string(),
            old_memory: Some("old content".to_string()),
            new_memory: Some("new content".to_string()),
            event: MemoryEvent::Update,
            created_at: Default::default(),
        };
        let js = history_entry_to_js(&entry);
        assert_eq!(js["id"], "h-1");
        assert_eq!(js["memoryId"], "m-1");
        assert_eq!(js["oldMemory"], "old content");
        assert_eq!(js["newMemory"], "new content");
        assert_eq!(js["event"], "UPDATE");
        assert!(js["createdAt"].as_str().is_some());
    }

    #[test]
    fn test_history_entry_to_js_with_none_fields() {
        let entry = HistoryEntry {
            id: "h-2".to_string(),
            memory_id: "m-2".to_string(),
            old_memory: None,
            new_memory: Some("added".to_string()),
            event: MemoryEvent::Add,
            created_at: Default::default(),
        };
        let js = history_entry_to_js(&entry);
        assert!(js["oldMemory"].is_null());
        assert_eq!(js["newMemory"], "added");
        assert_eq!(js["event"], "ADD");
    }

    #[test]
    fn test_parse_add_options_partial_fields() {
        // Only userId provided, rest should be defaults
        let val = json!({ "userId": "u1" });
        let opts = parse_add_options(Some(val));
        assert_eq!(opts.user_id.as_deref(), Some("u1"));
        assert!(opts.agent_id.is_none());
        assert!(opts.run_id.is_none());
        assert!(!opts.infer);
        assert!(opts.metadata.is_none());
    }

    #[test]
    fn test_parse_add_options_wrong_types_ignored() {
        // infer as string instead of bool should default to false
        let val = json!({ "infer": "yes", "userId": 123 });
        let opts = parse_add_options(Some(val));
        assert!(!opts.infer);
        // userId expects string, integer should yield None
        assert!(opts.user_id.is_none());
    }

    #[test]
    fn test_parse_search_options_threshold_only() {
        let val = json!({ "threshold": 0.75 });
        let opts = parse_search_options(Some(val));
        assert!(opts.limit.is_none());
        assert!((opts.threshold.unwrap() - 0.75).abs() < f64::EPSILON);
        assert!(opts.filters.is_none());
    }

    #[test]
    fn test_parse_filter_expression_nested_and_or() {
        let val = json!({
            "And": [
                {
                    "Or": [
                        { "Comparison": { "field": "a", "op": "eq", "value": 1 } },
                        { "Comparison": { "field": "b", "op": "ne", "value": 2 } }
                    ]
                },
                { "Not": { "Comparison": { "field": "c", "op": "gt", "value": 3 } } }
            ]
        });
        let filter = parse_filter_expression(&val).unwrap();
        match filter {
            FilterExpression::And(exprs) => {
                assert_eq!(exprs.len(), 2);
                assert!(matches!(&exprs[0], FilterExpression::Or(_)));
                assert!(matches!(&exprs[1], FilterExpression::Not(_)));
            }
            _ => panic!("Expected And"),
        }
    }

    #[test]
    fn test_add_result_to_js_empty() {
        let result = AddResult { results: vec![] };
        let js = add_result_to_js(&result);
        assert_eq!(js["results"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn test_add_result_to_js_multiple_items() {
        let result = AddResult {
            results: vec![
                AddResultItem {
                    id: "id-1".to_string(),
                    memory: "mem1".to_string(),
                    event: MemoryEvent::Add,
                },
                AddResultItem {
                    id: "id-2".to_string(),
                    memory: "mem2".to_string(),
                    event: MemoryEvent::Update,
                },
                AddResultItem {
                    id: "id-3".to_string(),
                    memory: "mem3".to_string(),
                    event: MemoryEvent::Noop,
                },
            ],
        };
        let js = add_result_to_js(&result);
        let items = js["results"].as_array().unwrap();
        assert_eq!(items.len(), 3);
        assert_eq!(items[0]["event"], "ADD");
        assert_eq!(items[1]["event"], "UPDATE");
        assert_eq!(items[2]["event"], "NOOP");
    }

    #[test]
    fn test_search_result_to_js_with_metadata() {
        let mut metadata = HashMap::new();
        metadata.insert("source".to_string(), Value::String("test".to_string()));
        metadata.insert("count".to_string(), json!(42));
        let result = SearchResult {
            id: "s-2".to_string(),
            memory: "with meta".to_string(),
            score: 0.8,
            metadata,
            verified_status: None,
            trust_score: None,
            dropped_stale_count: 0,
        };
        let js = search_result_to_js(&result);
        assert_eq!(js["metadata"]["source"], "test");
        assert_eq!(js["metadata"]["count"], 42);
    }

    #[test]
    fn test_search_result_to_js_with_trust_fields() {
        use memorus_core::models::bullet::VerifiedStatus;
        let result = SearchResult {
            id: "s-3".to_string(),
            memory: "anchored memory".to_string(),
            score: 0.82,
            metadata: HashMap::new(),
            verified_status: Some(VerifiedStatus::Stale),
            trust_score: Some(0.3),
            dropped_stale_count: 0,
        };
        let js = search_result_to_js(&result);
        assert_eq!(js["verifiedStatus"], "stale");
        assert!((js["trustScore"].as_f64().unwrap() - 0.3).abs() < 1e-6);
    }
}
