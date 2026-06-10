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
            let json_path = format!("payload->>'{safe_field}'");
            pg_comparison_to_sql(&json_path, op, value, counter)
        }
    }
}

/// Convert a single comparison to PostgreSQL SQL.
#[cfg(feature = "pgvector")]
fn pg_comparison_to_sql(
    json_path: &str,
    op: &CompareOp,
    value: &Value,
    counter: &mut PgParamCounter,
) -> (String, Vec<Value>) {
    match op {
        CompareOp::Eq => {
            let p = counter.next_placeholder();
            (format!("{json_path} = {p}"), vec![value.clone()])
        }
        CompareOp::Ne => {
            let p = counter.next_placeholder();
            (format!("{json_path} != {p}"), vec![value.clone()])
        }
        CompareOp::Gt => {
            let p = counter.next_placeholder();
            (format!("{json_path} > {p}"), vec![value.clone()])
        }
        CompareOp::Gte => {
            let p = counter.next_placeholder();
            (format!("{json_path} >= {p}"), vec![value.clone()])
        }
        CompareOp::Lt => {
            let p = counter.next_placeholder();
            (format!("{json_path} < {p}"), vec![value.clone()])
        }
        CompareOp::Lte => {
            let p = counter.next_placeholder();
            (format!("{json_path} <= {p}"), vec![value.clone()])
        }
        CompareOp::In => {
            if let Value::Array(arr) = value {
                if arr.is_empty() {
                    return ("1=0".to_string(), vec![]);
                }
                let placeholders: Vec<String> =
                    arr.iter().map(|_| counter.next_placeholder()).collect();
                (
                    format!("{json_path} IN ({})", placeholders.join(", ")),
                    arr.clone(),
                )
            } else {
                ("1=0".to_string(), vec![])
            }
        }
        CompareOp::Nin => {
            if let Value::Array(arr) = value {
                if arr.is_empty() {
                    return ("1=1".to_string(), vec![]);
                }
                let placeholders: Vec<String> =
                    arr.iter().map(|_| counter.next_placeholder()).collect();
                (
                    format!("{json_path} NOT IN ({})", placeholders.join(", ")),
                    arr.clone(),
                )
            } else {
                ("1=1".to_string(), vec![])
            }
        }
        CompareOp::Contains => {
            if let Value::String(s) = value {
                let p = counter.next_placeholder();
                (
                    format!("{json_path} LIKE {p}"),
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
                    format!("{json_path} ILIKE {p}"),
                    vec![Value::String(format!("%{s}%"))],
                )
            } else {
                ("1=0".to_string(), vec![])
            }
        }
    }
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
            let json_path = format!("JSON_UNQUOTE(JSON_EXTRACT(payload, '$.{safe_field}'))");
            mysql_comparison_to_sql(&json_path, op, value)
        }
    }
}

/// Convert a single comparison to MySQL SQL.
#[cfg(feature = "azure-mysql")]
fn mysql_comparison_to_sql(
    json_path: &str,
    op: &CompareOp,
    value: &Value,
) -> (String, Vec<Value>) {
    match op {
        CompareOp::Eq => (format!("{json_path} = ?"), vec![value.clone()]),
        CompareOp::Ne => (format!("{json_path} != ?"), vec![value.clone()]),
        CompareOp::Gt => (format!("{json_path} > ?"), vec![value.clone()]),
        CompareOp::Gte => (format!("{json_path} >= ?"), vec![value.clone()]),
        CompareOp::Lt => (format!("{json_path} < ?"), vec![value.clone()]),
        CompareOp::Lte => (format!("{json_path} <= ?"), vec![value.clone()]),
        CompareOp::In => {
            if let Value::Array(arr) = value {
                if arr.is_empty() {
                    return ("1=0".to_string(), vec![]);
                }
                let placeholders: Vec<&str> = arr.iter().map(|_| "?").collect();
                (
                    format!("{json_path} IN ({})", placeholders.join(", ")),
                    arr.clone(),
                )
            } else {
                ("1=0".to_string(), vec![])
            }
        }
        CompareOp::Nin => {
            if let Value::Array(arr) = value {
                if arr.is_empty() {
                    return ("1=1".to_string(), vec![]);
                }
                let placeholders: Vec<&str> = arr.iter().map(|_| "?").collect();
                (
                    format!("{json_path} NOT IN ({})", placeholders.join(", ")),
                    arr.clone(),
                )
            } else {
                ("1=1".to_string(), vec![])
            }
        }
        CompareOp::Contains => {
            if let Value::String(s) = value {
                (
                    format!("{json_path} LIKE ?"),
                    vec![Value::String(format!("%{s}%"))],
                )
            } else {
                ("1=0".to_string(), vec![])
            }
        }
        CompareOp::IContains => {
            if let Value::String(s) = value {
                (
                    format!("LOWER({json_path}) LIKE LOWER(?)"),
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
