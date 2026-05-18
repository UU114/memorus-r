//! YAML frontmatter parser/serializer for vault markdown files.
//!
//! Format (Obsidian / Jekyll convention):
//! ```text
//! ---
//! key: value
//! ---
//! body text
//! ```

use serde_yaml::{Mapping, Value};

/// Parsed frontmatter document: a YAML map plus the body string.
#[derive(Debug, Default, Clone)]
pub struct FrontmatterDoc {
    pub meta: Mapping,
    pub body: String,
}

/// Parse a string with optional YAML frontmatter.
pub fn parse(text: &str) -> FrontmatterDoc {
    if !text.starts_with("---") {
        return FrontmatterDoc {
            meta: Mapping::new(),
            body: text.to_string(),
        };
    }
    let lines: Vec<&str> = text.split('\n').collect();
    let mut end_idx: Option<usize> = None;
    for (i, line) in lines.iter().enumerate().skip(1) {
        if line.trim() == "---" {
            end_idx = Some(i);
            break;
        }
    }
    let Some(end) = end_idx else {
        return FrontmatterDoc {
            meta: Mapping::new(),
            body: text.to_string(),
        };
    };
    let fm_text = lines[1..end].join("\n");
    let body = lines
        .get(end + 1..)
        .map(|s| s.join("\n"))
        .unwrap_or_default()
        .trim_start_matches('\n')
        .to_string();
    let meta = serde_yaml::from_str::<Value>(&fm_text)
        .ok()
        .and_then(|v| match v {
            Value::Mapping(m) => Some(m),
            _ => None,
        })
        .unwrap_or_default();
    FrontmatterDoc { meta, body }
}

/// Serialize a meta map + body back into a frontmatter document.
pub fn dump(meta: &Mapping, body: &str) -> String {
    let fm_text = serde_yaml::to_string(meta).unwrap_or_default();
    let fm_trim = fm_text.trim_end();
    format!("---\n{fm_trim}\n---\n{body}\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_roundtrip() {
        let mut meta = Mapping::new();
        meta.insert("type".into(), "team".into());
        meta.insert("tags".into(), Value::Sequence(vec!["ci".into(), "docker".into()]));
        let body = "Pin docker base image digest in CI.";
        let text = dump(&meta, body);
        let doc = parse(&text);
        assert_eq!(doc.meta.get(&Value::from("type")), Some(&Value::from("team")));
        assert!(doc.body.contains("Pin docker"));
    }

    #[test]
    fn parse_no_frontmatter() {
        let doc = parse("just a body, no fm");
        assert!(doc.meta.is_empty());
        assert_eq!(doc.body, "just a body, no fm");
    }

    #[test]
    fn parse_unterminated_frontmatter_is_treated_as_body() {
        let doc = parse("---\nkey: value\nno closing fence");
        assert!(doc.meta.is_empty());
        assert!(doc.body.contains("no closing fence"));
    }
}
