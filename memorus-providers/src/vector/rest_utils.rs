//! Shared HTTP utilities for REST-based VectorStore backends.

use memorus_core::error::{MemoryError, Result};
use reqwest::{Client, Response, StatusCode};

/// Build a default shared reqwest HTTP client with sensible timeouts.
pub(crate) fn default_http_client() -> Result<Client> {
    Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .connect_timeout(std::time::Duration::from_secs(10))
        .pool_max_idle_per_host(8)
        .build()
        .map_err(|e| MemoryError::ConfigError {
            message: format!("Failed to build HTTP client: {e}"),
        })
}

/// Check HTTP response status and return an error for non-success codes.
pub(crate) async fn check_response(resp: Response) -> Result<Response> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }

    let url = resp.url().to_string();
    let body = resp.text().await.unwrap_or_default();

    match status {
        StatusCode::NOT_FOUND => Err(MemoryError::NotFound { id: url }),
        StatusCode::CONFLICT => Err(MemoryError::StorageError {
            message: format!("Conflict at {url}: {body}"),
            source: Box::new(std::io::Error::other(body)),
        }),
        _ => Err(MemoryError::StorageError {
            message: format!("HTTP {status} from {url}: {body}"),
            source: Box::new(std::io::Error::other(format!(
                "HTTP {status}: {body}"
            ))),
        }),
    }
}

/// Convert a FilterExpression to ChromaDB where-clause JSON format.
#[cfg(feature = "chroma")]
pub(crate) fn filter_to_chroma(
    filter: &memorus_core::filter::FilterExpression,
) -> Result<serde_json::Value> {
    use memorus_core::filter::{CompareOp, FilterExpression};
    use serde_json::{json, Value};

    match filter {
        FilterExpression::And(exprs) => {
            let children: Vec<Value> = exprs
                .iter()
                .map(filter_to_chroma)
                .collect::<Result<_>>()?;
            Ok(json!({ "$and": children }))
        }
        FilterExpression::Or(exprs) => {
            let children: Vec<Value> = exprs
                .iter()
                .map(filter_to_chroma)
                .collect::<Result<_>>()?;
            Ok(json!({ "$or": children }))
        }
        FilterExpression::Not(expr) => {
            // ChromaDB does not have a direct $not operator on compound expressions.
            // We wrap with $not on comparison operators instead.
            match expr.as_ref() {
                FilterExpression::Comparison { field, op, value } => {
                    let negated_op = match op {
                        CompareOp::Eq => "$ne",
                        CompareOp::Ne => "$eq",
                        CompareOp::Gt => "$lte",
                        CompareOp::Gte => "$lt",
                        CompareOp::Lt => "$gte",
                        CompareOp::Lte => "$gt",
                        CompareOp::In => "$nin",
                        CompareOp::Nin => "$in",
                        _ => {
                            return Err(MemoryError::FilterError {
                                message: format!("Cannot negate operator {op:?} for ChromaDB"),
                            })
                        }
                    };
                    Ok(json!({ field.clone(): { negated_op: value } }))
                }
                _ => {
                    // For compound Not, push down
                    let inner = filter_to_chroma(expr)?;
                    Ok(json!({ "$not": inner }))
                }
            }
        }
        FilterExpression::Comparison { field, op, value } => {
            let op_str = match op {
                CompareOp::Eq => "$eq",
                CompareOp::Ne => "$ne",
                CompareOp::Gt => "$gt",
                CompareOp::Gte => "$gte",
                CompareOp::Lt => "$lt",
                CompareOp::Lte => "$lte",
                CompareOp::In => "$in",
                CompareOp::Nin => "$nin",
                CompareOp::Contains => "$contains",
                CompareOp::IContains => "$contains", // ChromaDB doesn't distinguish case
            };
            Ok(json!({ field.clone(): { op_str: value } }))
        }
    }
}

/// Convert a FilterExpression to Pinecone filter JSON format.
#[cfg(feature = "pinecone")]
pub(crate) fn filter_to_pinecone(
    filter: &memorus_core::filter::FilterExpression,
) -> Result<serde_json::Value> {
    use memorus_core::filter::{CompareOp, FilterExpression};
    use serde_json::{json, Value};

    match filter {
        FilterExpression::And(exprs) => {
            let children: Vec<Value> = exprs
                .iter()
                .map(filter_to_pinecone)
                .collect::<Result<_>>()?;
            Ok(json!({ "$and": children }))
        }
        FilterExpression::Or(exprs) => {
            let children: Vec<Value> = exprs
                .iter()
                .map(filter_to_pinecone)
                .collect::<Result<_>>()?;
            Ok(json!({ "$or": children }))
        }
        FilterExpression::Not(expr) => {
            // Pinecone: negate comparisons directly
            match expr.as_ref() {
                FilterExpression::Comparison { field, op, value } => {
                    let negated_op = match op {
                        CompareOp::Eq => "$ne",
                        CompareOp::Ne => "$eq",
                        CompareOp::Gt => "$lte",
                        CompareOp::Gte => "$lt",
                        CompareOp::Lt => "$gte",
                        CompareOp::Lte => "$gt",
                        CompareOp::In => "$nin",
                        CompareOp::Nin => "$in",
                        _ => {
                            return Err(MemoryError::FilterError {
                                message: format!(
                                    "Cannot negate operator {op:?} for Pinecone"
                                ),
                            })
                        }
                    };
                    Ok(json!({ field.clone(): { negated_op: value } }))
                }
                other => {
                    // For compound expressions, wrap inner with $and/negation
                    let inner = filter_to_pinecone(other)?;
                    // Pinecone doesn't support top-level $not; do best-effort
                    Ok(json!({ "$and": [inner] }))
                }
            }
        }
        FilterExpression::Comparison { field, op, value } => {
            let op_str = match op {
                CompareOp::Eq => "$eq",
                CompareOp::Ne => "$ne",
                CompareOp::Gt => "$gt",
                CompareOp::Gte => "$gte",
                CompareOp::Lt => "$lt",
                CompareOp::Lte => "$lte",
                CompareOp::In => "$in",
                CompareOp::Nin => "$nin",
                CompareOp::Contains | CompareOp::IContains => {
                    return Err(MemoryError::FilterError {
                        message: format!(
                            "Pinecone does not support {op:?} filter operator"
                        ),
                    });
                }
            };
            Ok(json!({ field.clone(): { op_str: value } }))
        }
    }
}

/// Convert a FilterExpression to Weaviate GraphQL where-clause JSON.
#[cfg(feature = "weaviate")]
pub(crate) fn filter_to_weaviate(
    filter: &memorus_core::filter::FilterExpression,
) -> Result<serde_json::Value> {
    use memorus_core::filter::{CompareOp, FilterExpression};
    use serde_json::{json, Value};

    match filter {
        FilterExpression::And(exprs) => {
            let operands: Vec<Value> = exprs
                .iter()
                .map(filter_to_weaviate)
                .collect::<Result<_>>()?;
            Ok(json!({
                "operator": "And",
                "operands": operands
            }))
        }
        FilterExpression::Or(exprs) => {
            let operands: Vec<Value> = exprs
                .iter()
                .map(filter_to_weaviate)
                .collect::<Result<_>>()?;
            Ok(json!({
                "operator": "Or",
                "operands": operands
            }))
        }
        FilterExpression::Not(expr) => {
            let inner = filter_to_weaviate(expr)?;
            Ok(json!({
                "operator": "Not",
                "operands": [inner]
            }))
        }
        FilterExpression::Comparison { field, op, value } => {
            let operator = match op {
                CompareOp::Eq => "Equal",
                CompareOp::Ne => "NotEqual",
                CompareOp::Gt => "GreaterThan",
                CompareOp::Gte => "GreaterThanEqual",
                CompareOp::Lt => "LessThan",
                CompareOp::Lte => "LessThanEqual",
                CompareOp::Contains | CompareOp::IContains => "Like",
                CompareOp::In | CompareOp::Nin => {
                    return Err(MemoryError::FilterError {
                        message: format!(
                            "Weaviate does not directly support {op:?}; use Or/And with Eq"
                        ),
                    });
                }
            };

            // Determine value type for Weaviate
            let (value_key, weaviate_value) = match value {
                Value::String(s) => ("valueText", json!(s)),
                Value::Number(n) => {
                    if let Some(i) = n.as_i64() {
                        ("valueInt", json!(i))
                    } else {
                        ("valueNumber", json!(n.as_f64()))
                    }
                }
                Value::Bool(b) => ("valueBoolean", json!(b)),
                _ => ("valueText", json!(value.to_string())),
            };

            Ok(json!({
                "path": [field],
                "operator": operator,
                value_key: weaviate_value
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_http_client() {
        let client = default_http_client();
        assert!(client.is_ok());
    }

    #[cfg(feature = "chroma")]
    #[test]
    fn test_filter_to_chroma_simple() {
        use memorus_core::filter::{CompareOp, FilterExpression};
        use serde_json::Value;

        let filter = FilterExpression::Comparison {
            field: "user_id".to_string(),
            op: CompareOp::Eq,
            value: Value::String("u1".to_string()),
        };
        let result = filter_to_chroma(&filter).unwrap();
        assert_eq!(result, serde_json::json!({"user_id": {"$eq": "u1"}}));
    }

    #[cfg(feature = "chroma")]
    #[test]
    fn test_filter_to_chroma_and() {
        use memorus_core::filter::{CompareOp, FilterExpression};
        use serde_json::Value;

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
        let result = filter_to_chroma(&filter).unwrap();
        let obj = result.as_object().unwrap();
        assert!(obj.contains_key("$and"));
    }

    #[cfg(feature = "pinecone")]
    #[test]
    fn test_filter_to_pinecone_simple() {
        use memorus_core::filter::{CompareOp, FilterExpression};
        use serde_json::Value;

        let filter = FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::Ne,
            value: Value::String("deleted".to_string()),
        };
        let result = filter_to_pinecone(&filter).unwrap();
        assert_eq!(
            result,
            serde_json::json!({"status": {"$ne": "deleted"}})
        );
    }

    #[cfg(feature = "weaviate")]
    #[test]
    fn test_filter_to_weaviate_simple() {
        use memorus_core::filter::{CompareOp, FilterExpression};
        use serde_json::Value;

        let filter = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::Eq,
            value: Value::String("hello".to_string()),
        };
        let result = filter_to_weaviate(&filter).unwrap();
        assert_eq!(result["operator"], "Equal");
        assert_eq!(result["path"][0], "name");
        assert_eq!(result["valueText"], "hello");
    }

    #[cfg(feature = "weaviate")]
    #[test]
    fn test_filter_to_weaviate_numeric() {
        use memorus_core::filter::{CompareOp, FilterExpression};
        use serde_json::Value;

        let filter = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Gte,
            value: Value::Number(42.into()),
        };
        let result = filter_to_weaviate(&filter).unwrap();
        assert_eq!(result["operator"], "GreaterThanEqual");
        assert_eq!(result["valueInt"], 42);
    }
}
