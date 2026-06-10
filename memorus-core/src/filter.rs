//! FilterExpression: advanced filtering system for in-memory and backend-translated queries.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::models::{BulletMetadata, Scope};

// --- FilterExpression enum ---

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum FilterExpression {
    And(Vec<FilterExpression>),
    Or(Vec<FilterExpression>),
    Not(Box<FilterExpression>),
    Comparison {
        field: String,
        op: CompareOp,
        value: Value,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum CompareOp {
    Eq,
    Ne,
    Gt,
    Gte,
    Lt,
    Lte,
    In,
    Nin,
    Contains,
    IContains,
}

// --- FilterTranslator trait ---

/// Trait for translating FilterExpression to backend-specific query format.
/// Each VectorStore backend implements this.
pub trait FilterTranslator {
    type Output;
    fn translate(&self, filter: &FilterExpression) -> crate::error::Result<Self::Output>;
}

// --- evaluate & helpers ---

impl FilterExpression {
    /// Evaluate the filter expression against a BulletMetadata in memory.
    pub fn evaluate(&self, bullet: &BulletMetadata) -> bool {
        match self {
            Self::And(exprs) => exprs.iter().all(|e| e.evaluate(bullet)),
            Self::Or(exprs) => exprs.iter().any(|e| e.evaluate(bullet)),
            Self::Not(expr) => !expr.evaluate(bullet),
            Self::Comparison { field, op, value } => {
                let field_value = Self::extract_field(bullet, field);
                Self::compare(&field_value, op, value)
            }
        }
    }

    fn extract_field(bullet: &BulletMetadata, field: &str) -> Value {
        match field {
            "id" => Value::String(bullet.id.to_string()),
            "content" => Value::String(bullet.content.clone()),
            "hash" => Value::String(bullet.hash.clone()),
            "section" => serde_json::to_value(&bullet.section).unwrap_or_default(),
            "knowledge_type" => serde_json::to_value(&bullet.knowledge_type).unwrap_or_default(),
            "instructivity_score" => Value::Number(bullet.instructivity_score.into()),
            "recall_count" => Value::Number(bullet.recall_count.into()),
            "decay_weight" => serde_json::to_value(bullet.decay_weight).unwrap_or_default(),
            "tags" => serde_json::to_value(&bullet.tags).unwrap_or_default(),
            "related_tools" => serde_json::to_value(&bullet.related_tools).unwrap_or_default(),
            "related_files" => serde_json::to_value(&bullet.related_files).unwrap_or_default(),
            "key_entities" => serde_json::to_value(&bullet.key_entities).unwrap_or_default(),
            "source_type" => serde_json::to_value(&bullet.source_type).unwrap_or_default(),
            "scope" => serde_json::to_value(&bullet.scope).unwrap_or_default(),
            "schema_version" => Value::Number(bullet.schema_version.into()),
            "user_id" => bullet
                .user_id
                .as_ref()
                .map(|s| Value::String(s.clone()))
                .unwrap_or(Value::Null),
            "agent_id" => bullet
                .agent_id
                .as_ref()
                .map(|s| Value::String(s.clone()))
                .unwrap_or(Value::Null),
            "run_id" => bullet
                .run_id
                .as_ref()
                .map(|s| Value::String(s.clone()))
                .unwrap_or(Value::Null),
            "distilled_rule" => bullet
                .distilled_rule
                .as_ref()
                .map(|s| Value::String(s.clone()))
                .unwrap_or(Value::Null),
            f if f.starts_with("metadata.") => {
                let key = &f["metadata.".len()..];
                bullet.metadata.get(key).cloned().unwrap_or(Value::Null)
            }
            _ => Value::Null,
        }
    }

    fn compare(field_value: &Value, op: &CompareOp, target: &Value) -> bool {
        match op {
            CompareOp::Eq => field_value == target,
            CompareOp::Ne => field_value != target,
            CompareOp::Gt => Self::compare_ord(field_value, target, |a, b| a > b, |a, b| a > b),
            CompareOp::Gte => {
                Self::compare_ord(field_value, target, |a, b| a >= b, |a, b| a >= b)
            }
            CompareOp::Lt => Self::compare_ord(field_value, target, |a, b| a < b, |a, b| a < b),
            CompareOp::Lte => {
                Self::compare_ord(field_value, target, |a, b| a <= b, |a, b| a <= b)
            }
            CompareOp::In => {
                // target should be an array, check if field_value is in it
                if let Value::Array(arr) = target {
                    arr.contains(field_value)
                } else {
                    false
                }
            }
            CompareOp::Nin => {
                if let Value::Array(arr) = target {
                    !arr.contains(field_value)
                } else {
                    true
                }
            }
            CompareOp::Contains => {
                // If field_value is array, check if target is in the array
                // If field_value is string, check if it contains target string
                match (field_value, target) {
                    (Value::Array(arr), _) => arr.contains(target),
                    (Value::String(s), Value::String(t)) => s.contains(t.as_str()),
                    _ => false,
                }
            }
            CompareOp::IContains => match (field_value, target) {
                (Value::Array(arr), Value::String(t)) => {
                    let t_lower = t.to_lowercase();
                    arr.iter().any(|v| {
                        if let Value::String(s) = v {
                            s.to_lowercase() == t_lower
                        } else {
                            false
                        }
                    })
                }
                (Value::String(s), Value::String(t)) => {
                    s.to_lowercase().contains(&t.to_lowercase())
                }
                _ => false,
            },
        }
    }

    fn compare_ord(
        a: &Value,
        b: &Value,
        f64_cmp: impl Fn(f64, f64) -> bool,
        str_cmp: impl Fn(&str, &str) -> bool,
    ) -> bool {
        match (a, b) {
            (Value::Number(a), Value::Number(b)) => match (a.as_f64(), b.as_f64()) {
                (Some(a), Some(b)) => f64_cmp(a, b),
                _ => false,
            },
            (Value::String(a), Value::String(b)) => str_cmp(a.as_str(), b.as_str()),
            _ => false,
        }
    }

    /// Wildcard glob matching (supports * and ?)
    pub fn wildcard_match(pattern: &str, text: &str) -> bool {
        let pattern_chars: Vec<char> = pattern.chars().collect();
        let text_chars: Vec<char> = text.chars().collect();
        Self::wildcard_match_impl(&pattern_chars, &text_chars, 0, 0)
    }

    fn wildcard_match_impl(pattern: &[char], text: &[char], pi: usize, ti: usize) -> bool {
        if pi == pattern.len() {
            return ti == text.len();
        }
        if pattern[pi] == '*' {
            // Try matching zero or more characters
            for i in ti..=text.len() {
                if Self::wildcard_match_impl(pattern, text, pi + 1, i) {
                    return true;
                }
            }
            return false;
        }
        if ti == text.len() {
            return false;
        }
        if pattern[pi] == '?' || pattern[pi] == text[ti] {
            return Self::wildcard_match_impl(pattern, text, pi + 1, ti + 1);
        }
        false
    }

    /// Validate that a field name is safe to interpolate into a SQL JSON path
    /// (`json_extract(payload, '$.<field>')` and the PgVector/MySQL equivalents).
    ///
    /// SQL-based vector backends interpolate the field name directly into the
    /// query string — only the operator and value are parameterized — so an
    /// unrestricted, caller-supplied field name is a SQL-injection sink. Allow
    /// only ASCII alphanumerics, `_`, and `.` (the latter for `metadata.<key>`).
    pub fn is_safe_field_name(field: &str) -> bool {
        !field.is_empty()
            && field
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
    }

    /// Coerce a field name to the safe character set, replacing every disallowed
    /// character with `_`. This is the defense-in-depth fallback applied at the
    /// SQL interpolation sinks; untrusted entry points (the language bindings)
    /// reject invalid names up front via [`FilterExpression::is_safe_field_name`].
    pub fn sanitize_field_name(field: &str) -> String {
        field
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '.' {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    }
}

// --- Scope union filter (P0-1) ---

/// Build a [`FilterExpression`] matching bullets in `scope`, where non-Global
/// scopes also match the Global pool (union semantics).
///
/// Locked decision: project search = project ∪ global; team search = team ∪
/// global (mirrors the ace `generator::scope::should_include` rule and the
/// Python generator scope filter). `Scope` is externally tagged +
/// `rename_all = "lowercase"`, so the on-wire payload values are `"global"` /
/// `{"project":"name"}` / `{"team":"name"}` — exactly what `bullet_to_payload`
/// writes, so object-valued `Eq` compares correctly in-memory and per backend.
pub fn scope_union_filter(scope: &Scope) -> FilterExpression {
    let eq = |v: Value| FilterExpression::Comparison {
        field: "scope".into(),
        op: CompareOp::Eq,
        value: v,
    };
    let global = eq(Value::String("global".into()));
    match scope {
        Scope::Global => global,
        other => FilterExpression::Or(vec![
            eq(serde_json::to_value(other).expect("scope serializes")),
            global,
        ]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{BulletMetadata, Scope};

    fn make_test_bullet() -> BulletMetadata {
        let mut b = BulletMetadata::new("test content".to_string());
        b.section = crate::models::Section::Debugging;
        b.instructivity_score = 85;
        b.tags = vec!["rust".to_string(), "testing".to_string()];
        b.related_tools = vec!["cargo".to_string()];
        b.user_id = Some("user1".to_string());
        b.metadata.insert(
            "custom_key".to_string(),
            Value::String("custom_value".to_string()),
        );
        b
    }

    #[test]
    fn test_eq_comparison() {
        let bullet = make_test_bullet();

        // String equality
        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::Eq,
            value: Value::String("test content".to_string()),
        };
        assert!(filter.evaluate(&bullet));

        // Wrong content
        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::Eq,
            value: Value::String("other content".to_string()),
        };
        assert!(!filter.evaluate(&bullet));

        // Numeric equality
        let filter = FilterExpression::Comparison {
            field: "instructivity_score".to_string(),
            op: CompareOp::Eq,
            value: Value::Number(85.into()),
        };
        assert!(filter.evaluate(&bullet));

        // Section enum equality
        let filter = FilterExpression::Comparison {
            field: "section".to_string(),
            op: CompareOp::Eq,
            value: Value::String("debugging".to_string()),
        };
        assert!(filter.evaluate(&bullet));

        // user_id equality
        let filter = FilterExpression::Comparison {
            field: "user_id".to_string(),
            op: CompareOp::Eq,
            value: Value::String("user1".to_string()),
        };
        assert!(filter.evaluate(&bullet));

        // null field equality
        let filter = FilterExpression::Comparison {
            field: "agent_id".to_string(),
            op: CompareOp::Eq,
            value: Value::Null,
        };
        assert!(filter.evaluate(&bullet));
    }

    #[test]
    fn test_ne_comparison() {
        let bullet = make_test_bullet();

        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::Ne,
            value: Value::String("other content".to_string()),
        };
        assert!(filter.evaluate(&bullet));

        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::Ne,
            value: Value::String("test content".to_string()),
        };
        assert!(!filter.evaluate(&bullet));

        let filter = FilterExpression::Comparison {
            field: "instructivity_score".to_string(),
            op: CompareOp::Ne,
            value: Value::Number(50.into()),
        };
        assert!(filter.evaluate(&bullet));
    }

    #[test]
    fn test_gt_gte_lt_lte() {
        let bullet = make_test_bullet();

        // Gt
        let filter = FilterExpression::Comparison {
            field: "instructivity_score".to_string(),
            op: CompareOp::Gt,
            value: Value::Number(80.into()),
        };
        assert!(filter.evaluate(&bullet));

        let filter = FilterExpression::Comparison {
            field: "instructivity_score".to_string(),
            op: CompareOp::Gt,
            value: Value::Number(85.into()),
        };
        assert!(!filter.evaluate(&bullet));

        // Gte
        let filter = FilterExpression::Comparison {
            field: "instructivity_score".to_string(),
            op: CompareOp::Gte,
            value: Value::Number(85.into()),
        };
        assert!(filter.evaluate(&bullet));

        let filter = FilterExpression::Comparison {
            field: "instructivity_score".to_string(),
            op: CompareOp::Gte,
            value: Value::Number(86.into()),
        };
        assert!(!filter.evaluate(&bullet));

        // Lt
        let filter = FilterExpression::Comparison {
            field: "instructivity_score".to_string(),
            op: CompareOp::Lt,
            value: Value::Number(90.into()),
        };
        assert!(filter.evaluate(&bullet));

        let filter = FilterExpression::Comparison {
            field: "instructivity_score".to_string(),
            op: CompareOp::Lt,
            value: Value::Number(85.into()),
        };
        assert!(!filter.evaluate(&bullet));

        // Lte
        let filter = FilterExpression::Comparison {
            field: "instructivity_score".to_string(),
            op: CompareOp::Lte,
            value: Value::Number(85.into()),
        };
        assert!(filter.evaluate(&bullet));

        let filter = FilterExpression::Comparison {
            field: "instructivity_score".to_string(),
            op: CompareOp::Lte,
            value: Value::Number(84.into()),
        };
        assert!(!filter.evaluate(&bullet));

        // String comparison
        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::Gt,
            value: Value::String("aaa".to_string()),
        };
        assert!(filter.evaluate(&bullet)); // "test content" > "aaa"

        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::Lt,
            value: Value::String("zzz".to_string()),
        };
        assert!(filter.evaluate(&bullet)); // "test content" < "zzz"
    }

    #[test]
    fn test_in_nin() {
        let bullet = make_test_bullet();

        // In: section is "debugging", check if in list
        let filter = FilterExpression::Comparison {
            field: "section".to_string(),
            op: CompareOp::In,
            value: Value::Array(vec![
                Value::String("debugging".to_string()),
                Value::String("commands".to_string()),
            ]),
        };
        assert!(filter.evaluate(&bullet));

        let filter = FilterExpression::Comparison {
            field: "section".to_string(),
            op: CompareOp::In,
            value: Value::Array(vec![
                Value::String("commands".to_string()),
                Value::String("architecture".to_string()),
            ]),
        };
        assert!(!filter.evaluate(&bullet));

        // Nin: section not in list
        let filter = FilterExpression::Comparison {
            field: "section".to_string(),
            op: CompareOp::Nin,
            value: Value::Array(vec![
                Value::String("commands".to_string()),
                Value::String("architecture".to_string()),
            ]),
        };
        assert!(filter.evaluate(&bullet));

        let filter = FilterExpression::Comparison {
            field: "section".to_string(),
            op: CompareOp::Nin,
            value: Value::Array(vec![
                Value::String("debugging".to_string()),
                Value::String("commands".to_string()),
            ]),
        };
        assert!(!filter.evaluate(&bullet));

        // In with non-array target returns false
        let filter = FilterExpression::Comparison {
            field: "section".to_string(),
            op: CompareOp::In,
            value: Value::String("debugging".to_string()),
        };
        assert!(!filter.evaluate(&bullet));

        // Nin with non-array target returns true
        let filter = FilterExpression::Comparison {
            field: "section".to_string(),
            op: CompareOp::Nin,
            value: Value::String("debugging".to_string()),
        };
        assert!(filter.evaluate(&bullet));
    }

    #[test]
    fn test_contains_string() {
        let bullet = make_test_bullet();

        // String contains substring
        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::Contains,
            value: Value::String("test".to_string()),
        };
        assert!(filter.evaluate(&bullet));

        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::Contains,
            value: Value::String("missing".to_string()),
        };
        assert!(!filter.evaluate(&bullet));
    }

    #[test]
    fn test_contains_array() {
        let bullet = make_test_bullet();

        // Array contains element
        let filter = FilterExpression::Comparison {
            field: "tags".to_string(),
            op: CompareOp::Contains,
            value: Value::String("rust".to_string()),
        };
        assert!(filter.evaluate(&bullet));

        let filter = FilterExpression::Comparison {
            field: "tags".to_string(),
            op: CompareOp::Contains,
            value: Value::String("python".to_string()),
        };
        assert!(!filter.evaluate(&bullet));

        // related_tools contains "cargo"
        let filter = FilterExpression::Comparison {
            field: "related_tools".to_string(),
            op: CompareOp::Contains,
            value: Value::String("cargo".to_string()),
        };
        assert!(filter.evaluate(&bullet));
    }

    #[test]
    fn test_icontains() {
        let bullet = make_test_bullet();

        // Case-insensitive string contains
        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::IContains,
            value: Value::String("TEST".to_string()),
        };
        assert!(filter.evaluate(&bullet));

        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::IContains,
            value: Value::String("Content".to_string()),
        };
        assert!(filter.evaluate(&bullet));

        let filter = FilterExpression::Comparison {
            field: "content".to_string(),
            op: CompareOp::IContains,
            value: Value::String("MISSING".to_string()),
        };
        assert!(!filter.evaluate(&bullet));

        // Case-insensitive array contains
        let filter = FilterExpression::Comparison {
            field: "tags".to_string(),
            op: CompareOp::IContains,
            value: Value::String("RUST".to_string()),
        };
        assert!(filter.evaluate(&bullet));

        let filter = FilterExpression::Comparison {
            field: "tags".to_string(),
            op: CompareOp::IContains,
            value: Value::String("Testing".to_string()),
        };
        assert!(filter.evaluate(&bullet));

        let filter = FilterExpression::Comparison {
            field: "tags".to_string(),
            op: CompareOp::IContains,
            value: Value::String("PYTHON".to_string()),
        };
        assert!(!filter.evaluate(&bullet));
    }

    #[test]
    fn test_and_expression() {
        let bullet = make_test_bullet();

        // Both conditions true
        let filter = FilterExpression::And(vec![
            FilterExpression::Comparison {
                field: "instructivity_score".to_string(),
                op: CompareOp::Gte,
                value: Value::Number(80.into()),
            },
            FilterExpression::Comparison {
                field: "section".to_string(),
                op: CompareOp::Eq,
                value: Value::String("debugging".to_string()),
            },
        ]);
        assert!(filter.evaluate(&bullet));

        // One condition false
        let filter = FilterExpression::And(vec![
            FilterExpression::Comparison {
                field: "instructivity_score".to_string(),
                op: CompareOp::Gte,
                value: Value::Number(90.into()),
            },
            FilterExpression::Comparison {
                field: "section".to_string(),
                op: CompareOp::Eq,
                value: Value::String("debugging".to_string()),
            },
        ]);
        assert!(!filter.evaluate(&bullet));
    }

    #[test]
    fn test_or_expression() {
        let bullet = make_test_bullet();

        // One condition true
        let filter = FilterExpression::Or(vec![
            FilterExpression::Comparison {
                field: "instructivity_score".to_string(),
                op: CompareOp::Gte,
                value: Value::Number(90.into()),
            },
            FilterExpression::Comparison {
                field: "section".to_string(),
                op: CompareOp::Eq,
                value: Value::String("debugging".to_string()),
            },
        ]);
        assert!(filter.evaluate(&bullet));

        // Both false
        let filter = FilterExpression::Or(vec![
            FilterExpression::Comparison {
                field: "instructivity_score".to_string(),
                op: CompareOp::Gte,
                value: Value::Number(90.into()),
            },
            FilterExpression::Comparison {
                field: "section".to_string(),
                op: CompareOp::Eq,
                value: Value::String("commands".to_string()),
            },
        ]);
        assert!(!filter.evaluate(&bullet));
    }

    #[test]
    fn test_not_expression() {
        let bullet = make_test_bullet();

        // Not(true) => false
        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "section".to_string(),
            op: CompareOp::Eq,
            value: Value::String("debugging".to_string()),
        }));
        assert!(!filter.evaluate(&bullet));

        // Not(false) => true
        let filter = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "section".to_string(),
            op: CompareOp::Eq,
            value: Value::String("commands".to_string()),
        }));
        assert!(filter.evaluate(&bullet));
    }

    #[test]
    fn test_nested_combination() {
        let bullet = make_test_bullet();

        // 3-level nesting: And(Or(score>=80, section==commands), Not(user_id==user2))
        let filter = FilterExpression::And(vec![
            FilterExpression::Or(vec![
                FilterExpression::Comparison {
                    field: "instructivity_score".to_string(),
                    op: CompareOp::Gte,
                    value: Value::Number(80.into()),
                },
                FilterExpression::Comparison {
                    field: "section".to_string(),
                    op: CompareOp::Eq,
                    value: Value::String("commands".to_string()),
                },
            ]),
            FilterExpression::Not(Box::new(FilterExpression::Comparison {
                field: "user_id".to_string(),
                op: CompareOp::Eq,
                value: Value::String("user2".to_string()),
            })),
        ]);
        assert!(filter.evaluate(&bullet));

        // Make the Not clause fail: user_id IS "user1"
        let filter = FilterExpression::And(vec![
            FilterExpression::Or(vec![
                FilterExpression::Comparison {
                    field: "instructivity_score".to_string(),
                    op: CompareOp::Gte,
                    value: Value::Number(80.into()),
                },
                FilterExpression::Comparison {
                    field: "section".to_string(),
                    op: CompareOp::Eq,
                    value: Value::String("commands".to_string()),
                },
            ]),
            FilterExpression::Not(Box::new(FilterExpression::Comparison {
                field: "user_id".to_string(),
                op: CompareOp::Eq,
                value: Value::String("user1".to_string()),
            })),
        ]);
        assert!(!filter.evaluate(&bullet));
    }

    #[test]
    fn test_metadata_field() {
        let bullet = make_test_bullet();

        // Access metadata.custom_key
        let filter = FilterExpression::Comparison {
            field: "metadata.custom_key".to_string(),
            op: CompareOp::Eq,
            value: Value::String("custom_value".to_string()),
        };
        assert!(filter.evaluate(&bullet));

        // Non-existent metadata key returns Null
        let filter = FilterExpression::Comparison {
            field: "metadata.nonexistent".to_string(),
            op: CompareOp::Eq,
            value: Value::Null,
        };
        assert!(filter.evaluate(&bullet));

        // Wrong value
        let filter = FilterExpression::Comparison {
            field: "metadata.custom_key".to_string(),
            op: CompareOp::Eq,
            value: Value::String("wrong_value".to_string()),
        };
        assert!(!filter.evaluate(&bullet));
    }

    #[test]
    fn test_is_safe_field_name() {
        // Legitimate field names pass
        assert!(FilterExpression::is_safe_field_name("user_id"));
        assert!(FilterExpression::is_safe_field_name("metadata.custom_key"));
        assert!(FilterExpression::is_safe_field_name("schema_version"));
        // Empty and injection attempts are rejected
        assert!(!FilterExpression::is_safe_field_name(""));
        assert!(!FilterExpression::is_safe_field_name("user_id') OR '1'='1"));
        assert!(!FilterExpression::is_safe_field_name("a'; DROP TABLE x;--"));
        assert!(!FilterExpression::is_safe_field_name("field name"));
    }

    #[test]
    fn test_sanitize_field_name_neutralizes_injection() {
        let clean = FilterExpression::sanitize_field_name("user_id') OR 1=1 --");
        // Characters that would break out of the '$.<field>' literal are gone
        assert!(!clean.contains('\''));
        assert!(!clean.contains(' '));
        assert!(!clean.contains('='));
        // Legitimate names pass through unchanged
        assert_eq!(
            FilterExpression::sanitize_field_name("metadata.k"),
            "metadata.k"
        );
    }

    #[test]
    fn test_wildcard_match() {
        assert!(FilterExpression::wildcard_match("*.rs", "main.rs"));
        assert!(FilterExpression::wildcard_match("test_*", "test_foo"));
        assert!(!FilterExpression::wildcard_match("*.rs", "main.py"));
        assert!(FilterExpression::wildcard_match("a?c", "abc"));
        assert!(!FilterExpression::wildcard_match("a?c", "abbc"));

        // Additional edge cases
        assert!(FilterExpression::wildcard_match("*", "anything"));
        assert!(FilterExpression::wildcard_match("*", ""));
        assert!(FilterExpression::wildcard_match("", ""));
        assert!(!FilterExpression::wildcard_match("", "a"));
        assert!(FilterExpression::wildcard_match("a*b*c", "aXbYc"));
        assert!(FilterExpression::wildcard_match("a*b*c", "abc"));
        assert!(!FilterExpression::wildcard_match("a*b*c", "aXbY"));
        assert!(FilterExpression::wildcard_match("?", "x"));
        assert!(!FilterExpression::wildcard_match("?", ""));
        assert!(FilterExpression::wildcard_match("he??o", "hello"));
    }

    #[test]
    fn test_serde_roundtrip() {
        // Simple comparison
        let filter = FilterExpression::Comparison {
            field: "section".to_string(),
            op: CompareOp::Eq,
            value: Value::String("debugging".to_string()),
        };
        let json = serde_json::to_string(&filter).expect("serialize");
        let deserialized: FilterExpression =
            serde_json::from_str(&json).expect("deserialize");
        assert_eq!(filter, deserialized);

        // Nested expression
        let complex = FilterExpression::And(vec![
            FilterExpression::Or(vec![
                FilterExpression::Comparison {
                    field: "score".to_string(),
                    op: CompareOp::Gte,
                    value: Value::Number(50.into()),
                },
                FilterExpression::Comparison {
                    field: "tags".to_string(),
                    op: CompareOp::Contains,
                    value: Value::String("rust".to_string()),
                },
            ]),
            FilterExpression::Not(Box::new(FilterExpression::Comparison {
                field: "user_id".to_string(),
                op: CompareOp::Eq,
                value: Value::Null,
            })),
        ]);
        let json = serde_json::to_string(&complex).expect("serialize complex");
        let deserialized: FilterExpression =
            serde_json::from_str(&json).expect("deserialize complex");
        assert_eq!(complex, deserialized);

        // All CompareOp variants round-trip correctly
        for op in [
            CompareOp::Eq,
            CompareOp::Ne,
            CompareOp::Gt,
            CompareOp::Gte,
            CompareOp::Lt,
            CompareOp::Lte,
            CompareOp::In,
            CompareOp::Nin,
            CompareOp::Contains,
            CompareOp::IContains,
        ] {
            let f = FilterExpression::Comparison {
                field: "x".to_string(),
                op: op.clone(),
                value: Value::Number(1.into()),
            };
            let json = serde_json::to_string(&f).unwrap();
            let back: FilterExpression = serde_json::from_str(&json).unwrap();
            assert_eq!(f, back);
        }
    }

    #[test]
    fn test_empty_and() {
        let bullet = make_test_bullet();
        // And([]) should return true (vacuous truth)
        let filter = FilterExpression::And(vec![]);
        assert!(filter.evaluate(&bullet));
    }

    #[test]
    fn test_empty_or() {
        let bullet = make_test_bullet();
        // Or([]) should return false
        let filter = FilterExpression::Or(vec![]);
        assert!(!filter.evaluate(&bullet));
    }

    #[test]
    fn test_unknown_field() {
        let bullet = make_test_bullet();
        // Unknown field returns Null, so Eq Null should be true
        let filter = FilterExpression::Comparison {
            field: "nonexistent_field".to_string(),
            op: CompareOp::Eq,
            value: Value::Null,
        };
        assert!(filter.evaluate(&bullet));

        // And Ne with Null should be false
        let filter = FilterExpression::Comparison {
            field: "nonexistent_field".to_string(),
            op: CompareOp::Ne,
            value: Value::Null,
        };
        assert!(!filter.evaluate(&bullet));
    }

    // --- scope_union_filter (P0-1) ---

    fn scoped_bullet(scope: Scope) -> BulletMetadata {
        let mut b = BulletMetadata::new("scope test".to_string());
        b.scope = scope;
        b
    }

    #[test]
    fn test_object_valued_eq_evaluates() {
        // The scope field serializes as an object for Project/Team; Eq must
        // compare Value::Object equality correctly for the union filter to work.
        let bullet = scoped_bullet(Scope::Project("p".to_string()));
        let filter = FilterExpression::Comparison {
            field: "scope".to_string(),
            op: CompareOp::Eq,
            value: serde_json::json!({ "project": "p" }),
        };
        assert!(filter.evaluate(&bullet));

        let wrong = FilterExpression::Comparison {
            field: "scope".to_string(),
            op: CompareOp::Eq,
            value: serde_json::json!({ "project": "q" }),
        };
        assert!(!wrong.evaluate(&bullet));
    }

    #[test]
    fn test_scope_union_filter_project_matches_project_and_global() {
        let filter = scope_union_filter(&Scope::Project("p".to_string()));
        assert!(filter.evaluate(&scoped_bullet(Scope::Project("p".to_string()))));
        assert!(filter.evaluate(&scoped_bullet(Scope::Global)));
        assert!(!filter.evaluate(&scoped_bullet(Scope::Project("q".to_string()))));
        assert!(!filter.evaluate(&scoped_bullet(Scope::Team("t".to_string()))));
    }

    #[test]
    fn test_scope_union_filter_team_matches_team_and_global() {
        let filter = scope_union_filter(&Scope::Team("t".to_string()));
        assert!(filter.evaluate(&scoped_bullet(Scope::Team("t".to_string()))));
        assert!(filter.evaluate(&scoped_bullet(Scope::Global)));
        assert!(!filter.evaluate(&scoped_bullet(Scope::Team("other".to_string()))));
        assert!(!filter.evaluate(&scoped_bullet(Scope::Project("p".to_string()))));
    }

    #[test]
    fn test_scope_union_filter_global_matches_only_global() {
        let filter = scope_union_filter(&Scope::Global);
        // Global produces a single Eq, not an Or.
        assert!(matches!(filter, FilterExpression::Comparison { .. }));
        assert!(filter.evaluate(&scoped_bullet(Scope::Global)));
        assert!(!filter.evaluate(&scoped_bullet(Scope::Project("p".to_string()))));
        assert!(!filter.evaluate(&scoped_bullet(Scope::Team("t".to_string()))));
    }
}
