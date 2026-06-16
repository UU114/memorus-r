//! `memorus-r learn` subcommand — add new knowledge to the memory system.

use std::collections::HashMap;

use memorus_core::config::MemorusConfig;

use crate::memory_factory::build_memory_from_config;
use crate::output;

/// Run the learn command to ingest a new piece of knowledge.
pub async fn run(
    config: &MemorusConfig,
    content: &str,
    tags: Option<&str>,
    user_id: Option<&str>,
) -> anyhow::Result<()> {
    println!("{}", output::format_header("Learn New Knowledge"));
    output::print_separator();

    println!("  Content:   {content}");

    let mut metadata: HashMap<String, serde_json::Value> = HashMap::new();
    if let Some(tags) = tags {
        let tag_list: Vec<String> = tags
            .split(',')
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect();
        if !tag_list.is_empty() {
            let formatted: Vec<String> = tag_list.iter().map(|t| output::format_tag(t)).collect();
            println!("  Tags:      {}", formatted.join(" "));
            metadata.insert("tags".to_string(), serde_json::json!(tag_list));
        }
    }

    if let Some(uid) = user_id {
        println!("  User ID:   {uid}");
    }

    output::print_separator();

    let memory = build_memory_from_config(config.clone())
        .await
        .map_err(|e| anyhow::anyhow!("failed to open memory store: {e}"))?;

    let meta = if metadata.is_empty() { None } else { Some(metadata) };
    let result = memory
        .add(content, user_id, None, None, meta, false)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    if result.results.is_empty() {
        output::print_warning("No new memory was created (deduplicated or filtered).");
    } else {
        for item in &result.results {
            output::print_success(&format!("Stored memory {}", output::format_id(&item.id)));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sqlite_config(path: &str) -> MemorusConfig {
        let mut c = MemorusConfig::default();
        c.memory.vector_store.provider = "sqlite".to_string();
        c.memory.vector_store.path = Some(path.to_string());
        c
    }

    /// Regression for R-CLI-2: `learn` must actually persist to the configured
    /// store, not just print. A fresh engine over the same on-disk db must see
    /// the bullet.
    #[tokio::test]
    async fn learn_persists_to_store() {
        let tmp = tempfile::tempdir().unwrap();
        let db = tmp.path().join("learn.db");
        let cfg = sqlite_config(db.to_str().unwrap());

        run(&cfg, "remember to run the parity gate", None, None)
            .await
            .expect("learn");

        let memory = build_memory_from_config(cfg).await.expect("reopen");
        let bullets = memory.get_all(None, None, None, None).await.expect("get_all");
        assert_eq!(bullets.len(), 1, "learn must persist exactly one bullet");
        assert!(bullets[0].content.contains("parity gate"));
    }
}
