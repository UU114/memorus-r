//! `memorus-r purpose` subcommand (STORY-R098).
//!
//! Provides `show`, `init`, and `check` for the pool-level
//! `.ace/purpose.md` intent declaration.

use std::fs;

use anyhow::{Context, Result};
use clap::Subcommand;
use serde_json::json;

use memorus_core::purpose::{
    apply_purpose, load_pool_purpose, load_purpose_file, purpose_template,
    resolve_purpose_paths, tokenize, tokens_contain, PoolPurpose,
};

/// Scopes understood by `purpose show` / `purpose init`.
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub enum PurposeScope {
    Project,
    Global,
    Effective,
}

/// Subcommands for `memorus-r purpose`.
#[derive(Debug, Subcommand)]
pub enum PurposeCommand {
    /// Print the current purpose (project-local, global, or effective merge).
    Show {
        /// Which purpose to display. Defaults to the merged effective purpose.
        #[arg(long, value_enum, default_value_t = PurposeScope::Effective)]
        scope: PurposeScope,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Generate a template `.ace/purpose.md` at the chosen location.
    Init {
        /// Target location for the new purpose.md.
        #[arg(long, value_enum, default_value_t = PurposeScope::Project)]
        scope: PurposeScope,
        /// Overwrite existing file if present.
        #[arg(long)]
        force: bool,
        /// Override the value written to the YAML `scope:` field.
        #[arg(long)]
        name: Option<String>,
    },
    /// Show how the current purpose would score a given bullet.
    ///
    /// Bullet-store integration is not wired through the CLI yet — this
    /// command accepts explicit `--content` so operators can preview
    /// purpose behavior without needing a live store handle.
    Check {
        /// Bullet ID (displayed in output for reference).
        bullet_id: String,
        /// The bullet content to evaluate.
        #[arg(long)]
        content: String,
        /// Base score to evaluate against (defaults to 50.0).
        #[arg(long, default_value_t = 50.0)]
        base_score: f64,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
}

/// Dispatch a parsed `purpose` subcommand.
pub async fn run(cmd: &PurposeCommand) -> Result<()> {
    match cmd {
        PurposeCommand::Show { scope, json } => run_show(*scope, *json),
        PurposeCommand::Init { scope, force, name } => run_init(*scope, *force, name.as_deref()),
        PurposeCommand::Check {
            bullet_id,
            content,
            base_score,
            json,
        } => run_check(bullet_id, content, *base_score, *json),
    }
}

fn run_show(scope: PurposeScope, as_json: bool) -> Result<()> {
    let (project_path, global_path) = resolve_purpose_paths(None, None);
    let p = match scope {
        PurposeScope::Project => load_purpose_file(&project_path),
        PurposeScope::Global => load_purpose_file(&global_path),
        PurposeScope::Effective => {
            let effective = load_pool_purpose(None, None);
            if effective.is_empty() {
                None
            } else {
                Some(effective)
            }
        }
    };

    match p {
        None => {
            if as_json {
                println!("{}", json!({"scope": format!("{:?}", scope), "empty": true}));
            } else {
                println!("No purpose defined for scope={:?}.", scope);
                println!("Project path: {}", project_path.display());
                println!("Global path:  {}", global_path.display());
            }
        }
        Some(p) => {
            if as_json {
                let out = json!({
                    "scope": p.scope,
                    "keywords": p.keywords,
                    "excluded_topics": p.excluded_topics,
                    "intent_body": p.intent_body,
                    "source_path": p.source_path.as_ref().map(|x| x.display().to_string()),
                    "nominate_threshold": p.nominate_threshold,
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!(
                    "Scope:              {}",
                    if p.scope.is_empty() { "(unset)".to_string() } else { p.scope.clone() }
                );
                println!(
                    "Source:             {}",
                    p.source_path
                        .as_ref()
                        .map(|x| x.display().to_string())
                        .unwrap_or_else(|| "(synthesized)".to_string())
                );
                println!(
                    "Keywords:           {}",
                    if p.keywords.is_empty() { "(none)".to_string() } else { p.keywords.join(", ") }
                );
                println!(
                    "Excluded topics:    {}",
                    if p.excluded_topics.is_empty() {
                        "(none)".to_string()
                    } else {
                        p.excluded_topics.join(", ")
                    }
                );
                println!("Nominate threshold: {:.2}", p.nominate_threshold);
                println!();
                println!("Intent body:");
                println!(
                    "{}",
                    if p.intent_body.is_empty() { "(empty)" } else { &p.intent_body }
                );
            }
        }
    }
    Ok(())
}

fn run_init(scope: PurposeScope, force: bool, name: Option<&str>) -> Result<()> {
    let (project_path, global_path) = resolve_purpose_paths(None, None);
    let target = match scope {
        PurposeScope::Project | PurposeScope::Effective => project_path,
        PurposeScope::Global => global_path,
    };

    if target.exists() && !force {
        anyhow::bail!(
            "{} already exists. Use --force to overwrite.",
            target.display()
        );
    }

    let scope_name = match name {
        Some(n) => n.to_string(),
        None => match scope {
            PurposeScope::Project | PurposeScope::Effective => "project".to_string(),
            PurposeScope::Global => "global".to_string(),
        },
    };

    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }

    fs::write(&target, purpose_template(&scope_name))
        .with_context(|| format!("failed to write {}", target.display()))?;

    println!("Wrote purpose template to {}", target.display());
    Ok(())
}

fn run_check(
    bullet_id: &str,
    content: &str,
    base_score: f64,
    as_json: bool,
) -> Result<()> {
    let purpose = load_pool_purpose(None, None);
    let adjusted = apply_purpose(base_score, content, Some(&purpose));

    let content_tokens = tokenize(content);
    let keyword_hits: Vec<String> = purpose
        .keywords
        .iter()
        .filter(|kw| tokens_contain(&[(*kw).clone()], &content_tokens))
        .cloned()
        .collect();
    let exclusion_hits: Vec<String> = purpose
        .excluded_topics
        .iter()
        .filter(|ex| tokens_contain(&[(*ex).clone()], &content_tokens))
        .cloned()
        .collect();

    if as_json {
        let out = json!({
            "bullet_id": bullet_id,
            "base_score": base_score,
            "adjusted_score": adjusted,
            "keyword_hits": keyword_hits,
            "exclusion_hits": exclusion_hits,
            "purpose_empty": purpose.is_empty(),
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        println!("Bullet: {}", bullet_id);
        println!(
            "Purpose source:  {}",
            purpose
                .source_path
                .as_ref()
                .map(|x| x.display().to_string())
                .unwrap_or_else(|| "(none)".to_string())
        );
        println!("Base score:      {:.2}", base_score);
        println!("Adjusted score:  {:.2}", adjusted);
        println!(
            "Keyword hits:    {}",
            if keyword_hits.is_empty() { "(none)".to_string() } else { keyword_hits.join(", ") }
        );
        println!(
            "Exclusion hits:  {}",
            if exclusion_hits.is_empty() { "(none)".to_string() } else { exclusion_hits.join(", ") }
        );
    }
    let _ = PoolPurpose::default(); // quiet unused import in some cfgs
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Debug, Parser)]
    struct CliHarness {
        #[command(subcommand)]
        cmd: PurposeCommand,
    }

    #[test]
    fn parse_show_default_scope_effective() {
        let h = CliHarness::parse_from(["harness", "show"]);
        match h.cmd {
            PurposeCommand::Show { scope, json } => {
                assert!(matches!(scope, PurposeScope::Effective));
                assert!(!json);
            }
            _ => panic!("expected Show"),
        }
    }

    #[test]
    fn parse_show_project_json() {
        let h = CliHarness::parse_from(["harness", "show", "--scope", "project", "--json"]);
        match h.cmd {
            PurposeCommand::Show { scope, json } => {
                assert!(matches!(scope, PurposeScope::Project));
                assert!(json);
            }
            _ => panic!("expected Show"),
        }
    }

    #[test]
    fn parse_init_global_force_name() {
        let h = CliHarness::parse_from([
            "harness",
            "init",
            "--scope",
            "global",
            "--force",
            "--name",
            "team:backend",
        ]);
        match h.cmd {
            PurposeCommand::Init { scope, force, name } => {
                assert!(matches!(scope, PurposeScope::Global));
                assert!(force);
                assert_eq!(name.as_deref(), Some("team:backend"));
            }
            _ => panic!("expected Init"),
        }
    }

    #[test]
    fn parse_check_required_args() {
        let h = CliHarness::parse_from([
            "harness",
            "check",
            "bullet-123",
            "--content",
            "Rust async runtime",
            "--base-score",
            "75",
        ]);
        match h.cmd {
            PurposeCommand::Check {
                bullet_id,
                content,
                base_score,
                json,
            } => {
                assert_eq!(bullet_id, "bullet-123");
                assert_eq!(content, "Rust async runtime");
                assert!((base_score - 75.0).abs() < f64::EPSILON);
                assert!(!json);
            }
            _ => panic!("expected Check"),
        }
    }
}
