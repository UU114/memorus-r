//! Shared SQL utilities for SQL-based VectorStore backends (PGVector, Azure MySQL).
//!
//! Provides FilterExpression-to-SQL translation and table name sanitization.

use memorus_core::error::{MemoryError, Result};
use memorus_core::filter::{CompareOp, FilterExpression};
use serde_json::Value;

/// Validate and sanitize a collection name into a safe SQL table name.
/// Only allows alphanumeric characters and underscores.
/// Returns `Err` if the sanitized name is empty.
pub(crate) fn sanitize_table_name(col: &str) -> Result<String> {
    let sanitized: String = col
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if sanitized.is_empty() {
        return Err(MemoryError::ConfigError {
            message: format!("Invalid collection name: '{col}'"),
        });
    }
    Ok(format!("vec_{sanitized}"))
}

// ---------------------------------------------------------------------------
// PostgreSQL filter translation (uses $1, $2, ... placeholders)
// ---------------------------------------------------------------------------

/// Parameter counter for PostgreSQL positional placeholders ($1, $2, ...).
#[cfg(feature = "pgvector")]
pub(crate) struct PgParamCounter {
    next: usize,
}

#[cfg(feature = "pgvector")]
impl PgParamCounter {
    pub(crate) fn new() -> Self {
        Self { next: 1 }
    }

    pub(crate) fn next_placeholder(&mut self) -> String {
        let p = format!("${}", self.next);
        self.next += 1;
        p
    }
}

/// Translate a FilterExpression into a PostgreSQL WHERE clause.
/// Returns (sql_fragment, bound_values).
/// Uses JSONB operators: `payload->>'field'` for text extraction.
#[cfg(feature = "pgvector")]
pub(crate) fn filter_to_pg_sql(
    filter: &FilterExpression,
    counter: &mut PgParamCounter,
) -> (String, Vec<Value>) {
    match filter {
        FilterExpression::And(exprs) => {
            if exprs.is_empty() {
                return ("1=1".to_string(), vec![]);
            }
            let mut clauses = Vec::new();
            let mut all_params = Vec::new();
            for expr in exprs {
                let (clause, params) = filter_to_pg_sql(expr, counter);
                clauses.push(clause);
                all_params.extend(params);
            }
            (format!("({})", clauses.join(" AND ")), all_params)
        }
        FilterExpression::Or(exprs) => {
            if exprs.is_empty() {
                return ("1=0".to_string(), vec![]);
            }
            let mut clauses = Vec::new();
            let mut all_params = Vec::new();
            for expr in exprs {
                let (clause, params) = filter_to_pg_sql(expr, counter);
                clauses.push(clause);
                all_params.extend(params);
            }
            (format!("({})", clauses.join(" OR ")), all_params)
        }
        FilterExpression::Not(expr) => {
            let (clause, params) = filter_to_pg_sql(expr, counter);
            (format!("NOT ({clause})"), params)
        }
        FilterExpression::Comparison { field, op, value } => {
            // Defense-in-depth against SQL injection: the field name is interpolated
            // into the query string (only op/value are parameterized).
            let safe_field = FilterExpression::sanitize_field_name(field);
            pg_comparison_to_sql(&safe_field, op, value, counter)
        }
    }
}

/// Convert a single comparison to PostgreSQL SQL.
///
/// `safe_field` is the already-sanitized payload key. Scalar comparisons use the
/// text-extraction operator `payload->>'field'`; comparisons whose value is a
/// JSON object/array use the jsonb-extraction operator `payload->'field'` against
/// a `::jsonb`-cast parameter so that structural (whitespace/key-order
/// insensitive) equality is performed. This is required because payload values
/// like `scope` persist as nested JSON objects (e.g. `{"project":"foo"}`) and
/// `->>` would stringify them with PostgreSQL's own spacing, never matching a
/// compact serialized literal.
#[cfg(feature = "pgvector")]
fn pg_comparison_to_sql(
    safe_field: &str,
    op: &CompareOp,
    value: &Value,
    counter: &mut PgParamCounter,
) -> (String, Vec<Value>) {
    let json_text = format!("payload->>'{safe_field}'");
    let json_obj = format!("payload->'{safe_field}'");
    match op {
        CompareOp::Eq => {
            let p = counter.next_placeholder();
            if value_is_json_structure(value) {
                (format!("{json_obj} = {p}::jsonb"), vec![value.clone()])
            } else {
                (format!("{json_text} = {p}"), vec![value.clone()])
            }
        }
        CompareOp::Ne => {
            let p = counter.next_placeholder();
            if value_is_json_structure(value) {
                (format!("{json_obj} IS DISTINCT FROM {p}::jsonb"), vec![value.clone()])
            } else {
                (format!("{json_text} != {p}"), vec![value.clone()])
            }
        }
        CompareOp::Gt => {
            let p = counter.next_placeholder();
            (format!("{json_text} > {p}"), vec![value.clone()])
        }
        CompareOp::Gte => {
            let p = counter.next_placeholder();
            (format!("{json_text} >= {p}"), vec![value.clone()])
        }
        CompareOp::Lt => {
            let p = counter.next_placeholder();
            (format!("{json_text} < {p}"), vec![value.clone()])
        }
        CompareOp::Lte => {
            let p = counter.next_placeholder();
            (format!("{json_text} <= {p}"), vec![value.clone()])
        }
        CompareOp::In => {
            if let Value::Array(arr) = value {
                if arr.is_empty() {
                    return ("1=0".to_string(), vec![]);
                }
                // Each element is matched independently so object-valued elements
                // use the jsonb-extraction path while scalars use text extraction.
                let mut clauses = Vec::with_capacity(arr.len());
                let mut params = Vec::with_capacity(arr.len());
                for elem in arr {
                    let p = counter.next_placeholder();
                    if value_is_json_structure(elem) {
                        clauses.push(format!("{json_obj} = {p}::jsonb"));
                    } else {
                        clauses.push(format!("{json_text} = {p}"));
                    }
                    params.push(elem.clone());
                }
                (format!("({})", clauses.join(" OR ")), params)
            } else {
                ("1=0".to_string(), vec![])
            }
        }
        CompareOp::Nin => {
            if let Value::Array(arr) = value {
                if arr.is_empty() {
                    return ("1=1".to_string(), vec![]);
                }
                let mut clauses = Vec::with_capacity(arr.len());
                let mut params = Vec::with_capacity(arr.len());
                for elem in arr {
                    let p = counter.next_placeholder();
                    if value_is_json_structure(elem) {
                        clauses.push(format!("{json_obj} IS DISTINCT FROM {p}::jsonb"));
                    } else {
                        clauses.push(format!("{json_text} != {p}"));
                    }
                    params.push(elem.clone());
                }
                (format!("({})", clauses.join(" AND ")), params)
            } else {
                ("1=1".to_string(), vec![])
            }
        }
        CompareOp::Contains => {
            if let Value::String(s) = value {
                let p = counter.next_placeholder();
                (
                    format!("{json_text} LIKE {p}"),
                    vec![Value::String(format!("%{s}%"))],
                )
            } else {
                ("1=0".to_string(), vec![])
            }
        }
        CompareOp::IContains => {
            if let Value::String(s) = value {
                let p = counter.next_placeholder();
                (
                    format!("{json_text} ILIKE {p}"),
                    vec![Value::String(format!("%{s}%"))],
                )
            } else {
                ("1=0".to_string(), vec![])
            }
        }
    }
}

/// Returns `true` when a filter value is a JSON object or array — i.e. a value
/// whose textual representation differs between a compact serialized literal and
/// a SQL backend's native JSON formatting, requiring structural comparison.
fn value_is_json_structure(value: &Value) -> bool {
    matches!(value, Value::Object(_) | Value::Array(_))
}

// ---------------------------------------------------------------------------
// MySQL filter translation (uses ? placeholders)
// ---------------------------------------------------------------------------

/// Translate a FilterExpression into a MySQL WHERE clause.
/// Returns (sql_fragment, bound_values).
/// Uses JSON functions: `JSON_UNQUOTE(JSON_EXTRACT(payload, '$.field'))`.
#[cfg(feature = "azure-mysql")]
pub(crate) fn filter_to_mysql_sql(filter: &FilterExpression) -> (String, Vec<Value>) {
    match filter {
        FilterExpression::And(exprs) => {
            if exprs.is_empty() {
                return ("1=1".to_string(), vec![]);
            }
            let mut clauses = Vec::new();
            let mut all_params = Vec::new();
            for expr in exprs {
                let (clause, params) = filter_to_mysql_sql(expr);
                clauses.push(clause);
                all_params.extend(params);
            }
            (format!("({})", clauses.join(" AND ")), all_params)
        }
        FilterExpression::Or(exprs) => {
            if exprs.is_empty() {
                return ("1=0".to_string(), vec![]);
            }
            let mut clauses = Vec::new();
            let mut all_params = Vec::new();
            for expr in exprs {
                let (clause, params) = filter_to_mysql_sql(expr);
                clauses.push(clause);
                all_params.extend(params);
            }
            (format!("({})", clauses.join(" OR ")), all_params)
        }
        FilterExpression::Not(expr) => {
            let (clause, params) = filter_to_mysql_sql(expr);
            (format!("NOT ({clause})"), params)
        }
        FilterExpression::Comparison { field, op, value } => {
            // Defense-in-depth against SQL injection: the field name is interpolated
            // into the query string (only op/value are parameterized).
            let safe_field = FilterExpression::sanitize_field_name(field);
            mysql_comparison_to_sql(&safe_field, op, value)
        }
    }
}

/// Convert a single comparison to MySQL SQL.
///
/// Scalar comparisons unwrap the extracted JSON scalar via `JSON_UNQUOTE` and
/// compare it as text. Comparisons whose value is a JSON object/array instead
/// compare the raw `JSON_EXTRACT` result against `CAST(? AS JSON)`, which yields
/// structural (whitespace/key-order insensitive) JSON equality. Without this the
/// object would be stringified with MySQL's own JSON spacing and never match a
/// compact serialized literal — e.g. a `scope` filter of `{"project":"foo"}`.
#[cfg(feature = "azure-mysql")]
fn mysql_comparison_to_sql(
    safe_field: &str,
    op: &CompareOp,
    value: &Value,
) -> (String, Vec<Value>) {
    let json_text = format!("JSON_UNQUOTE(JSON_EXTRACT(payload, '$.{safe_field}'))");
    let json_raw = format!("JSON_EXTRACT(payload, '$.{safe_field}')");
    match op {
        CompareOp::Eq => {
            if value_is_json_structure(value) {
                (format!("{json_raw} = CAST(? AS JSON)"), vec![value.clone()])
            } else {
                (format!("{json_text} = ?"), vec![value.clone()])
            }
        }
        CompareOp::Ne => {
            if value_is_json_structure(value) {
                (
                    format!("NOT ({json_raw} <=> CAST(? AS JSON))"),
                    vec![value.clone()],
                )
            } else {
                (format!("{json_text} != ?"), vec![value.clone()])
            }
        }
        CompareOp::Gt => (format!("{json_text} > ?"), vec![value.clone()]),
        CompareOp::Gte => (format!("{json_text} >= ?"), vec![value.clone()]),
        CompareOp::Lt => (format!("{json_text} < ?"), vec![value.clone()]),
        CompareOp::Lte => (format!("{json_text} <= ?"), vec![value.clone()]),
        CompareOp::In => {
            if let Value::Array(arr) = value {
                if arr.is_empty() {
                    return ("1=0".to_string(), vec![]);
                }
                // Match each element independently so object-valued elements use
                // the structural JSON path while scalars use text comparison.
                let mut clauses = Vec::with_capacity(arr.len());
                for elem in arr {
                    if value_is_json_structure(elem) {
                        clauses.push(format!("{json_raw} = CAST(? AS JSON)"));
                    } else {
                        clauses.push(format!("{json_text} = ?"));
                    }
                }
                (format!("({})", clauses.join(" OR ")), arr.clone())
            } else {
                ("1=0".to_string(), vec![])
            }
        }
        CompareOp::Nin => {
            if let Value::Array(arr) = value {
                if arr.is_empty() {
                    return ("1=1".to_string(), vec![]);
                }
                let mut clauses = Vec::with_capacity(arr.len());
                for elem in arr {
                    if value_is_json_structure(elem) {
                        clauses.push(format!("NOT ({json_raw} <=> CAST(? AS JSON))"));
                    } else {
                        clauses.push(format!("{json_text} != ?"));
                    }
                }
                (format!("({})", clauses.join(" AND ")), arr.clone())
            } else {
                ("1=1".to_string(), vec![])
            }
        }
        CompareOp::Contains => {
            if let Value::String(s) = value {
                (
                    format!("{json_text} LIKE ?"),
                    vec![Value::String(format!("%{s}%"))],
                )
            } else {
                ("1=0".to_string(), vec![])
            }
        }
        CompareOp::IContains => {
            if let Value::String(s) = value {
                (
                    format!("LOWER({json_text}) LIKE LOWER(?)"),
                    vec![Value::String(format!("%{s}%"))],
                )
            } else {
                ("1=0".to_string(), vec![])
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shared helpers (used by Azure MySQL; PGVector uses native pgvector types)
// ---------------------------------------------------------------------------

/// Serialize f32 vector to little-endian bytes.
#[cfg(feature = "azure-mysql")]
pub(crate) fn vector_to_blob(vec: &[f32]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

/// Deserialize little-endian bytes to f32 vector.
#[cfg(feature = "azure-mysql")]
pub(crate) fn blob_to_vector(blob: &[u8]) -> Vec<f32> {
    blob.chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Compute cosine similarity between two f32 vectors.
#[cfg(feature = "azure-mysql")]
pub(crate) fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let x = *x as f64;
        let y = *y as f64;
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        dot / denom
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use memorus_core::filter::{CompareOp, FilterExpression};

    #[test]
    fn test_sanitize_table_name() {
        assert_eq!(sanitize_table_name("test").unwrap(), "vec_test");
        assert_eq!(
            sanitize_table_name("my-collection").unwrap(),
            "vec_my_collection"
        );
        assert_eq!(
            sanitize_table_name("hello world!").unwrap(),
            "vec_hello_world_"
        );
        assert!(sanitize_table_name("").is_err());
    }

    #[test]
    fn test_pg_filter_eq() {
        let mut counter = PgParamCounter::new();
        let filter = FilterExpression::Comparison {
            field: "user_id".to_string(),
            op: CompareOp::Eq,
            value: Value::String("u1".to_string()),
        };
        let (sql, params) = filter_to_pg_sql(&filter, &mut counter);
        assert_eq!(sql, "payload->>'user_id' = $1");
        assert_eq!(params, vec![Value::String("u1".to_string())]);
    }

    #[cfg(feature = "pgvector")]
    #[test]
    fn test_pg_filter_rejects_field_injection() {
        let mut counter = PgParamCounter::new();
        let filter = FilterExpression::Comparison {
            field: "user_id') OR '1'='1".to_string(),
            op: CompareOp::Eq,
            value: Value::String("x".to_string()),
        };
        let (sql, _) = filter_to_pg_sql(&filter, &mut counter);
        // The injected quote/paren must not survive into the SQL string.
        assert!(!sql.contains("OR '1'='1"));
        assert!(!sql.contains("')"));
    }

    // Object-valued Eq must extract the field as jsonb (`->`) and compare
    // against a `::jsonb`-cast parameter, otherwise a scope payload object like
    // `{"project":"foo"}` is never matched (text `->>` stringifies with the
    // server's own spacing). Regression guard for scoped-search degradation.
    #[cfg(feature = "pgvector")]
    #[test]
    fn test_pg_filter_object_eq_uses_jsonb() {
        let mut counter = PgParamCounter::new();
        let scope_obj = serde_json::json!({ "project": "foo" });
        let filter = FilterExpression::Comparison {
            field: "scope".to_string(),
            op: CompareOp::Eq,
            value: scope_obj.clone(),
        };
        let (sql, params) = filter_to_pg_sql(&filter, &mut counter);
        assert_eq!(sql, "payload->'scope' = $1::jsonb");
        assert_eq!(params, vec![scope_obj]);
        // Scalar Eq must remain on the text path.
        let mut counter = PgParamCounter::new();
        let scalar = FilterExpression::Comparison {
            field: "scope".to_string(),
            op: CompareOp::Eq,
            value: Value::String("global".to_string()),
        };
        let (sql, _) = filter_to_pg_sql(&scalar, &mut counter);
        assert_eq!(sql, "payload->>'scope' = $1");
    }

    // The scope union (project ∪ global) is emitted as an OR of an object Eq and
    // a string Eq: the object arm must take the jsonb path, the string arm the
    // text path, with correctly ordered placeholders/params.
    #[cfg(feature = "pgvector")]
    #[test]
    fn test_pg_filter_scope_union_or() {
        let mut counter = PgParamCounter::new();
        let scope_obj = serde_json::json!({ "project": "foo" });
        let filter = FilterExpression::Or(vec![
            FilterExpression::Comparison {
                field: "scope".to_string(),
                op: CompareOp::Eq,
                value: scope_obj.clone(),
            },
            FilterExpression::Comparison {
                field: "scope".to_string(),
                op: CompareOp::Eq,
                value: Value::String("global".to_string()),
            },
        ]);
        let (sql, params) = filter_to_pg_sql(&filter, &mut counter);
        assert_eq!(
            sql,
            "(payload->'scope' = $1::jsonb OR payload->>'scope' = $2)"
        );
        assert_eq!(
            params,
            vec![scope_obj, Value::String("global".to_string())]
        );
    }

    // Object-valued In matches each element with the appropriate path.
    #[cfg(feature = "pgvector")]
    #[test]
    fn test_pg_filter_object_in() {
        let mut counter = PgParamCounter::new();
        let a = serde_json::json!({ "project": "foo" });
        let b = serde_json::json!({ "team": "bar" });
        let filter = FilterExpression::Comparison {
            field: "scope".to_string(),
            op: CompareOp::In,
            value: Value::Array(vec![a.clone(), b.clone()]),
        };
        let (sql, params) = filter_to_pg_sql(&filter, &mut counter);
        assert_eq!(
            sql,
            "(payload->'scope' = $1::jsonb OR payload->'scope' = $2::jsonb)"
        );
        assert_eq!(params, vec![a, b]);
    }

    #[test]
    fn test_pg_filter_and() {
        let mut counter = PgParamCounter::new();
        let filter = FilterExpression::And(vec![
            FilterExpression::Comparison {
                field: "a".to_string(),
                op: CompareOp::Eq,
                value: Value::Number(1.into()),
            },
            FilterExpression::Comparison {
                field: "b".to_string(),
                op: CompareOp::Gt,
                value: Value::Number(2.into()),
            },
        ]);
        let (sql, params) = filter_to_pg_sql(&filter, &mut counter);
        assert_eq!(sql, "(payload->>'a' = $1 AND payload->>'b' > $2)");
        assert_eq!(
            params,
            vec![Value::Number(1.into()), Value::Number(2.into())]
        );
    }

    #[test]
    fn test_pg_filter_icontains() {
        let mut counter = PgParamCounter::new();
        let filter = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::IContains,
            value: Value::String("hello".to_string()),
        };
        let (sql, params) = filter_to_pg_sql(&filter, &mut counter);
        assert_eq!(sql, "payload->>'name' ILIKE $1");
        assert_eq!(params, vec![Value::String("%hello%".to_string())]);
    }

    #[test]
    fn test_mysql_filter_eq() {
        let filter = FilterExpression::Comparison {
            field: "user_id".to_string(),
            op: CompareOp::Eq,
            value: Value::String("u1".to_string()),
        };
        let (sql, params) = filter_to_mysql_sql(&filter);
        assert_eq!(
            sql,
            "JSON_UNQUOTE(JSON_EXTRACT(payload, '$.user_id')) = ?"
        );
        assert_eq!(params, vec![Value::String("u1".to_string())]);
    }

    #[test]
    fn test_mysql_filter_icontains() {
        let filter = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::IContains,
            value: Value::String("hello".to_string()),
        };
        let (sql, params) = filter_to_mysql_sql(&filter);
        assert!(sql.contains("LOWER("));
        assert!(sql.contains("LIKE LOWER(?)"));
        assert_eq!(params, vec![Value::String("%hello%".to_string())]);
    }

    #[test]
    fn test_mysql_filter_not() {
        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::Eq,
            value: Value::String("deleted".to_string()),
        }));
        let (sql, params) = filter_to_mysql_sql(&filter);
        assert!(sql.starts_with("NOT ("));
        assert_eq!(params.len(), 1);
    }

    // Object-valued Eq must compare the raw JSON_EXTRACT against CAST(? AS JSON)
    // for structural equality; scalar Eq keeps the JSON_UNQUOTE text path.
    #[cfg(feature = "azure-mysql")]
    #[test]
    fn test_mysql_filter_object_eq_uses_json_cast() {
        let scope_obj = serde_json::json!({ "project": "foo" });
        let filter = FilterExpression::Comparison {
            field: "scope".to_string(),
            op: CompareOp::Eq,
            value: scope_obj.clone(),
        };
        let (sql, params) = filter_to_mysql_sql(&filter);
        assert_eq!(
            sql,
            "JSON_EXTRACT(payload, '$.scope') = CAST(? AS JSON)"
        );
        assert_eq!(params, vec![scope_obj]);
        // Scalar Eq stays on the text path.
        let scalar = FilterExpression::Comparison {
            field: "scope".to_string(),
            op: CompareOp::Eq,
            value: Value::String("global".to_string()),
        };
        let (sql, _) = filter_to_mysql_sql(&scalar);
        assert_eq!(sql, "JSON_UNQUOTE(JSON_EXTRACT(payload, '$.scope')) = ?");
    }

    // Scope union (object Eq OR string Eq) yields one structural arm and one
    // text arm, params in order.
    #[cfg(feature = "azure-mysql")]
    #[test]
    fn test_mysql_filter_scope_union_or() {
        let scope_obj = serde_json::json!({ "project": "foo" });
        let filter = FilterExpression::Or(vec![
            FilterExpression::Comparison {
                field: "scope".to_string(),
                op: CompareOp::Eq,
                value: scope_obj.clone(),
            },
            FilterExpression::Comparison {
                field: "scope".to_string(),
                op: CompareOp::Eq,
                value: Value::String("global".to_string()),
            },
        ]);
        let (sql, params) = filter_to_mysql_sql(&filter);
        assert_eq!(
            sql,
            "(JSON_EXTRACT(payload, '$.scope') = CAST(? AS JSON) OR \
             JSON_UNQUOTE(JSON_EXTRACT(payload, '$.scope')) = ?)"
        );
        assert_eq!(
            params,
            vec![scope_obj, Value::String("global".to_string())]
        );
    }

    #[cfg(feature = "azure-mysql")]
    #[test]
    fn test_mysql_filter_object_in() {
        let a = serde_json::json!({ "project": "foo" });
        let b = serde_json::json!({ "team": "bar" });
        let filter = FilterExpression::Comparison {
            field: "scope".to_string(),
            op: CompareOp::In,
            value: Value::Array(vec![a.clone(), b.clone()]),
        };
        let (sql, params) = filter_to_mysql_sql(&filter);
        assert_eq!(
            sql,
            "(JSON_EXTRACT(payload, '$.scope') = CAST(? AS JSON) OR \
             JSON_EXTRACT(payload, '$.scope') = CAST(? AS JSON))"
        );
        assert_eq!(params, vec![a, b]);
    }

    #[test]
    fn test_vector_blob_roundtrip() {
        let vec = vec![1.0f32, 2.5, -3.0, 0.0];
        let blob = vector_to_blob(&vec);
        let result = blob_to_vector(&blob);
        assert_eq!(vec, result);
    }

    #[test]
    fn test_cosine_similarity_identical() {
        let a = vec![1.0f32, 0.0, 0.0];
        let sim = cosine_similarity(&a, &a);
        assert!((sim - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = vec![1.0f32, 0.0, 0.0];
        let b = vec![0.0f32, 1.0, 0.0];
        let sim = cosine_similarity(&a, &b);
        assert!(sim.abs() < 1e-6);
    }
}
