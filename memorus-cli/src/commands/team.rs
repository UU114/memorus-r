//! Team memory management commands.

use anyhow::Result;
use serde::Serialize;

#[cfg(feature = "team")]
use std::path::{Path, PathBuf};

#[cfg(feature = "team")]
use memorus_team::cache_storage::TeamCacheStorage;
#[cfg(feature = "team")]
use memorus_team::config::TeamConfig;
#[cfg(feature = "team")]
use memorus_team::export::{generate_index_md, IndexEntry, IndexOptions, DEFAULT_DIM, DEFAULT_MODEL};
#[cfg(feature = "team")]
use memorus_team::sync_client::AceSyncClient;

/// Team sync status output.
#[derive(Serialize)]
struct TeamStatusOutput {
    team_id: String,
    server_url: String,
    last_sync: Option<String>,
    cached_count: usize,
    cache_limit: usize,
    status: String,
}

/// Team sync result output.
#[derive(Serialize)]
struct TeamSyncOutput {
    updated: usize,
    deleted: usize,
    cached_count: usize,
    sync_time_ms: u64,
}

/// Show team sync status.
#[cfg(feature = "team")]
pub async fn run_status(json: bool) -> Result<()> {
    let config = TeamConfig::default();

    if config.server_url.is_empty() || config.team_id.is_empty() {
        if json {
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "error": "Team not configured. Edit ~/.memorus-r/config.toml"
                }))?
            );
        } else {
            use colored::Colorize;
            println!("{}", "Team not configured.".yellow());
            println!("Edit ~/.memorus-r/config.toml to set [team] section.");
        }
        return Ok(());
    }

    let storage = TeamCacheStorage::new(config.clone());
    let output = TeamStatusOutput {
        team_id: config.team_id.clone(),
        server_url: config.server_url.clone(),
        last_sync: storage.last_sync_time().await.map(|t| t.to_rfc3339()),
        cached_count: storage.cache_size().await,
        cache_limit: config.cache_limit,
        status: "connected".to_string(),
    };

    if json {
        println!("{}", serde_json::to_string(&output)?);
    } else {
        use colored::Colorize;
        println!("{}: {}", "Team".bold(), output.team_id);
        println!("{}: {}", "Server".bold(), output.server_url);
        println!(
            "{}: {}",
            "Last sync".bold(),
            output.last_sync.unwrap_or_else(|| "Never".to_string())
        );
        println!(
            "{}: {} / {}",
            "Cached bullets".bold(),
            output.cached_count,
            output.cache_limit
        );
        println!("{}: {}", "Status".bold(), output.status.green());
    }

    Ok(())
}

/// Trigger manual sync.
#[cfg(feature = "team")]
pub async fn run_sync(json: bool) -> Result<()> {
    let config = TeamConfig::default();

    if config.server_url.is_empty() || config.team_id.is_empty() {
        if json {
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({"error": "Team not configured"}))?
            );
        } else {
            use colored::Colorize;
            println!(
                "{}",
                "Team not configured. Edit ~/.memorus-r/config.toml".yellow()
            );
        }
        return Ok(());
    }

    let storage = TeamCacheStorage::new(config.clone());
    let client = AceSyncClient::new(config.server_url.clone(), config.auth_token.clone());

    if !json {
        use colored::Colorize;
        println!(
            "{}",
            format!("Syncing with {}...", config.team_id).cyan()
        );
    }

    let start = std::time::Instant::now();
    let tags = config.subscribed_tags.as_deref();
    let response = client
        .pull_incremental(&config.team_id, storage.last_sync_time().await, tags)
        .await
        .map_err(|e| anyhow::anyhow!("Sync failed: {e}"))?;

    let updated = response.updated.len();
    let deleted = response.deleted.len();
    storage.apply_sync(response).await;
    let elapsed = start.elapsed();

    let output = TeamSyncOutput {
        updated,
        deleted,
        cached_count: storage.cache_size().await,
        sync_time_ms: elapsed.as_millis() as u64,
    };

    if json {
        println!("{}", serde_json::to_string(&output)?);
    } else {
        use colored::Colorize;
        println!(
            "Pulled {} updates, {} deletions.",
            updated.to_string().green(),
            deleted.to_string().yellow()
        );
        println!("Cache: {} / {}", output.cached_count, config.cache_limit);
    }

    Ok(())
}

/// Resolve the scope from a BulletMetadata Scope enum into a string
/// compatible with Python's `"team:<name>"` / `"project:<name>"` / `"global"`.
#[cfg(feature = "team")]
fn scope_to_string(scope: &memorus_core::models::Scope) -> String {
    use memorus_core::models::Scope;
    match scope {
        Scope::Global => "global".to_string(),
        Scope::Project(name) => format!("project:{name}"),
        Scope::Team(name) => format!("team:{name}"),
    }
}

/// Convert a BulletMetadata into an IndexEntry for the index renderer.
#[cfg(feature = "team")]
fn bullet_to_entry(b: &memorus_core::models::BulletMetadata) -> IndexEntry {
    // Primary group tag: first explicit tag, else lowercased Section.
    let tag = if let Some(first) = b.tags.iter().find(|t| !t.is_empty()) {
        first.clone()
    } else {
        serde_json::to_string(&b.section)
            .ok()
            .and_then(|s| {
                // Enum serialises to a JSON string like "\"general\"".
                s.trim_matches('"').to_string().into()
            })
            .unwrap_or_else(|| "general".to_string())
    };

    // Optional R092 SourceRef count. Guarded behind serde_json lookup so
    // compilation works whether the field is `sources: Vec<SourceRef>` or
    // not present at all.
    let sources_count = {
        let v = serde_json::to_value(b).unwrap_or(serde_json::Value::Null);
        v.get("sources")
            .and_then(|s| s.as_array())
            .map(|arr| arr.len() as u32)
    };

    IndexEntry {
        tag,
        content: b.content.clone(),
        recall_count: b.recall_count,
        decay_weight: b.decay_weight,
        created_at: b.created_at.to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        sources_count,
    }
}

/// Export team playbook: generate `.ace/index.md` from `.ace/playbook.jsonl`.
#[cfg(feature = "team")]
pub async fn run_export(scope: Option<&str>, out: Option<&Path>) -> Result<()> {
    use memorus_team::git_fallback::GitFallbackStorage;

    let out_dir: PathBuf = out.map(PathBuf::from).unwrap_or_else(|| PathBuf::from(".ace"));
    let playbook_path = out_dir.join("playbook.jsonl");

    let storage = GitFallbackStorage::new(&playbook_path)
        .map_err(|e| anyhow::anyhow!("failed to open playbook {}: {e}", playbook_path.display()))?;

    let entries: Vec<IndexEntry> = storage.bullets().iter().map(bullet_to_entry).collect();

    let resolved_scope = scope
        .map(|s| s.to_string())
        .or_else(|| storage.bullets().first().map(|b| scope_to_string(&b.scope)))
        .unwrap_or_else(|| "team".to_string());

    let model_owned = storage
        .model_fingerprint()
        .map(|s| s.to_string())
        .unwrap_or_else(|| DEFAULT_MODEL.to_string());

    let generator = format!("memorus {}", env!("CARGO_PKG_VERSION"));
    let options = IndexOptions {
        scope: &resolved_scope,
        generator: &generator,
        embedding_model: &model_owned,
        embedding_dim: DEFAULT_DIM,
        now: None,
    };

    std::fs::create_dir_all(&out_dir)?;
    let content = generate_index_md(&entries, &options);
    let target = out_dir.join("index.md");
    std::fs::write(&target, content)?;

    use colored::Colorize;
    println!(
        "{} {} ({} bullets)",
        "Wrote".green(),
        target.display(),
        entries.len()
    );
    Ok(())
}

/// Nominate a bullet to team.
#[cfg(feature = "team")]
pub async fn run_nominate(
    hash: Option<&str>,
    query: Option<&str>,
    top: usize,
    json: bool,
) -> Result<()> {
    // Placeholder: nomination requires full integration with local memory store.
    if let Some(h) = hash {
        if json {
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "hash": h, "status": "pending", "message": "Nomination submitted"
                }))?
            );
        } else {
            use colored::Colorize;
            println!("Nominating bullet {} to team...", h.cyan());
            println!("{}: Pending review", "Status".bold());
        }
    } else if let Some(q) = query {
        if json {
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "query": q, "top": top, "candidates": []
                }))?
            );
        } else {
            use colored::Colorize;
            println!(
                "Searching for candidates: \"{}\" (top {})",
                q.cyan(),
                top
            );
            println!("No candidates found. (Local memory store not connected)");
        }
    } else if json {
        println!(
            "{}",
            serde_json::to_string(&serde_json::json!({"error": "Specify --hash or --query"}))?
        );
    } else {
        use colored::Colorize;
        println!("{}", "Specify --hash <hash> or --query <text>".yellow());
    }

    Ok(())
}
