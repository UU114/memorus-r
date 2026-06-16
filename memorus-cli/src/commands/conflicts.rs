//! `memorus-r conflicts` subcommand — display conflicting memory entries.
//!
//! STORY-R105 added the `--type` filter that restricts the report to a single
//! wire-form `ConflictType` (e.g. `anchor_mismatch`). The filter matches on
//! the snake_case wire form emitted by `ConflictType::as_wire_str()` so it is
//! identical to the Python side's `conflicts --type` flag.

use memorus_ace::curator::conflict::{detect_bullet_conflicts, ConflictInfo};
use memorus_core::config::MemorusConfig;
use memorus_core::memory::AsyncMemory;

use crate::output;

/// Run the conflicts command. When `type_filter` is `Some`, only conflicts
/// whose wire form matches the filter are emitted.
pub async fn run(type_filter: Option<&str>, as_json: bool) -> anyhow::Result<()> {
    if !as_json {
        println!("{}", output::format_header("Conflict Report"));
        output::print_separator();
    }

    let conflicts = match collect_conflicts().await {
        Ok(list) => list,
        Err(e) => {
            tracing::warn!("conflicts: collect failed: {e:#}");
            Vec::new()
        }
    };

    let filtered: Vec<ConflictInfo> = match type_filter {
        Some(want) => {
            let want = want.trim().to_ascii_lowercase();
            conflicts
                .into_iter()
                .filter(|c| c.conflict_type.as_wire_str() == want)
                .collect()
        }
        None => conflicts,
    };

    if as_json {
        let payload: Vec<serde_json::Value> = filtered
            .iter()
            .map(|c| {
                serde_json::json!({
                    "candidate_content": c.candidate_content,
                    "existing_id": c.existing_id.to_string(),
                    "existing_content": c.existing_content,
                    "similarity": c.similarity,
                    "conflict_type": c.conflict_type.as_wire_str(),
                    "reason": c.reason,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    if filtered.is_empty() {
        match type_filter {
            Some(t) => println!("No conflicts of type '{t}' detected."),
            None => println!("No conflicts detected."),
        }
        return Ok(());
    }

    println!(
        "Detected {} potential conflict{}:",
        filtered.len(),
        if filtered.len() == 1 { "" } else { "s" }
    );
    for (i, c) in filtered.iter().enumerate() {
        println!(
            "  [{}] {:.2}  type={}  reason={}",
            i + 1,
            c.similarity,
            c.conflict_type.as_wire_str(),
            c.reason
        );
        println!("      candidate: {}", truncate(&c.candidate_content, 60));
        println!(
            "      existing ({}): {}",
            short_id(&c.existing_id.to_string()),
            truncate(&c.existing_content, 60)
        );
    }
    Ok(())
}

/// Walk the active memory store pairwise and collect any detected conflicts.
async fn collect_conflicts() -> anyhow::Result<Vec<ConflictInfo>> {
    let memory = AsyncMemory::new(MemorusConfig::default()).await?;
    let bullets = memory.get_all(None, None, None, None).await?;

    let mut conflicts: Vec<ConflictInfo> = Vec::new();
    for i in 0..bullets.len() {
        for j in (i + 1)..bullets.len() {
            // STORY-R105: similarity is provided by the caller; here we use a
            // neutral 0.5 placeholder. Real ranking lives in the consolidate
            // pipeline — the CLI surfaces the existence of conflicts only.
            let pair = detect_bullet_conflicts(&bullets[i], &bullets[j], 0.5);
            conflicts.extend(pair);
        }
    }
    Ok(conflicts)
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

fn short_id(id: &str) -> &str {
    if id.len() >= 8 { &id[..8] } else { id }
}

#[cfg(test)]
mod tests {
    use memorus_ace::curator::conflict::{ConflictInfo, ConflictType};
    use uuid::Uuid;

    fn sample_conflicts() -> Vec<ConflictInfo> {
        vec![
            ConflictInfo {
                candidate_content: "alpha".into(),
                candidate_id: Some(Uuid::new_v4()),
                existing_id: Uuid::new_v4(),
                existing_content: "beta".into(),
                similarity: 0.7,
                conflict_type: ConflictType::AnchorMismatch,
                reason: "anchor_mismatch".into(),
            },
            ConflictInfo {
                candidate_content: "gamma".into(),
                candidate_id: Some(Uuid::new_v4()),
                existing_id: Uuid::new_v4(),
                existing_content: "delta".into(),
                similarity: 0.6,
                conflict_type: ConflictType::Negation,
                reason: "Negation mismatch (1 vs 0 negation words)".into(),
            },
        ]
    }

    /// Mirror the filter logic used in `run()` so we can validate it in a
    /// pure unit test (no async runtime / storage required).
    fn apply_filter<'a>(
        conflicts: &'a [ConflictInfo],
        filter: Option<&str>,
    ) -> Vec<&'a ConflictInfo> {
        match filter {
            Some(want) => {
                let want = want.trim().to_ascii_lowercase();
                conflicts
                    .iter()
                    .filter(|c| c.conflict_type.as_wire_str() == want)
                    .collect()
            }
            None => conflicts.iter().collect(),
        }
    }

    #[test]
    fn type_filter_matches_anchor_mismatch_only() {
        let conflicts = sample_conflicts();
        let filtered = apply_filter(&conflicts, Some("anchor_mismatch"));
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].conflict_type, ConflictType::AnchorMismatch);
    }

    #[test]
    fn type_filter_none_returns_all() {
        let conflicts = sample_conflicts();
        let filtered = apply_filter(&conflicts, None);
        assert_eq!(filtered.len(), 2);
    }

    #[test]
    fn type_filter_unknown_type_returns_empty() {
        let conflicts = sample_conflicts();
        let filtered = apply_filter(&conflicts, Some("never_existed"));
        assert!(filtered.is_empty());
    }
}
