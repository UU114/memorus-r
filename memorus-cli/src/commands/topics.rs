//! `memorus-r topics` subcommand — inspect and drive the TopicPage
//! aggregation layer (STORY-R097).

use anyhow::Context;
use clap::Subcommand;

use memorus_ace::topic::cluster::{BulletNode, NoEdges, TopicClusterer};
use memorus_ace::topic::engine::TopicEngine;
use memorus_ace::topic::store::{SqliteTopicStore, render_markdown};
use memorus_ace::topic::summarize::FallbackSummarizer;
use memorus_core::config::{MemorusConfig, TopicsConfig};

use crate::output;

/// Subcommands for the topics group.
#[derive(Subcommand, Debug)]
pub enum TopicsCommand {
    /// List every persisted TopicPage with bullet counts.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Print the markdown body of the named topic page.
    Show {
        /// Kebab-case slug of the page.
        slug: String,
    },
    /// Force-run a TopicEngine pass against the current corpus.
    ///
    /// The CLI path runs against an empty bullet list by default because the
    /// CLI has no storage adapter; the daemon performs real regenerations.
    /// `--force` still guarantees an empty successful pass.
    Regen {
        #[arg(long)]
        force: bool,
        #[arg(long)]
        json: bool,
    },
}

pub async fn run(cmd: &TopicsCommand) -> anyhow::Result<()> {
    match cmd {
        TopicsCommand::List { json } => list(*json).await,
        TopicsCommand::Show { slug } => show(slug).await,
        TopicsCommand::Regen { force, json } => regen(*force, *json).await,
    }
}

fn load_store() -> anyhow::Result<(SqliteTopicStore, TopicsConfig)> {
    let cfg = MemorusConfig::default().ace.topics;
    let store = SqliteTopicStore::new(&cfg.sqlite_path, &cfg.pages_dir)
        .context("open topic sqlite store")?;
    Ok((store, cfg))
}

async fn list(as_json: bool) -> anyhow::Result<()> {
    let (store, _cfg) = load_store()?;
    let pages = store.list_all().context("list topic pages")?;

    if as_json {
        let payload: Vec<serde_json::Value> = pages
            .iter()
            .map(|p| {
                serde_json::json!({
                    "id": p.id,
                    "slug": p.slug,
                    "title": p.title,
                    "bullet_count": p.bullet_ids.len(),
                    "source_hash": p.source_hash,
                    "model_hash": p.model_hash,
                    "updated_at": p.updated_at.to_rfc3339(),
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!("{}", output::format_header("Topic pages"));
    output::print_separator();
    if pages.is_empty() {
        println!("No topic pages yet. Run `memorus-r topics regen` to build them.");
        return Ok(());
    }
    for p in pages {
        println!(
            "  {:<40} {:>3} bullets  {}",
            p.slug,
            p.bullet_ids.len(),
            p.title,
        );
    }
    Ok(())
}

async fn show(slug: &str) -> anyhow::Result<()> {
    let (store, _cfg) = load_store()?;
    let page = store
        .get_by_slug(slug)
        .context("query topic page")?
        .ok_or_else(|| anyhow::anyhow!("No topic page found for slug '{slug}'"))?;

    let md_path = store.md_path(&page.slug);
    if md_path.exists() {
        let body = std::fs::read_to_string(&md_path)
            .with_context(|| format!("read MD file {}", md_path.display()))?;
        print!("{body}");
    } else {
        let rendered = render_markdown(&page, &std::collections::HashMap::new(), &[]);
        print!("{rendered}");
    }
    Ok(())
}

async fn regen(force: bool, as_json: bool) -> anyhow::Result<()> {
    let (store, mut cfg) = load_store()?;
    // `--force` implies enabling — mirrors the Python CLI.
    if force {
        cfg.enabled = true;
    }

    // Empty bullet list — the CLI has no storage adapter. The daemon owns
    // the real list; this path exists so scripts can dry-run the wiring
    // and so `--force` cannot fail when the engine is opt-in.
    let bullets: Vec<BulletNode> = Vec::new();

    let clusterer = TopicClusterer::<NoEdges>::embedding_only(
        cfg.min_cluster_size,
        cfg.similarity_edge_threshold,
    );
    let engine = TopicEngine::new(cfg.clone(), clusterer, FallbackSummarizer, &store);
    let report = engine.run(&bullets, force).context("run topic engine")?;

    let payload = serde_json::json!({
        "clusters_found": report.clusters_found,
        "pages_created": report.pages_created,
        "pages_updated": report.pages_updated,
        "pages_unchanged": report.pages_unchanged,
        "orphan_candidates": report.orphan_candidates,
        "llm_calls": report.llm_calls,
        "fallback_calls": report.fallback_calls,
        "duration_seconds": report.duration_seconds,
    });

    if as_json {
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        println!(
            "TopicEngine: {} cluster(s) -> {} new, {} updated, {} unchanged \
             (llm={} fallback={}, {:.3}s)",
            report.clusters_found,
            report.pages_created,
            report.pages_updated,
            report.pages_unchanged,
            report.llm_calls,
            report.fallback_calls,
            report.duration_seconds,
        );
    }
    Ok(())
}
