//! End-to-end smoke: populate TeamCacheStorage with bullets, run the
//! VaultExporter, and assert the resulting markdown layout.

use chrono::Utc;
use memorus_core::models::bullet::BulletMetadata;
use memorus_obsidian::VaultExporter;
use memorus_team::cache_storage::TeamCacheStorage;
use memorus_team::config::TeamConfig;
use memorus_team::sync_client::SyncResponse;
use memorus_team::types::{Enforcement, GovernanceTier, TeamBullet};
use tempfile::TempDir;

fn make_bullet(content: &str, tags: &[&str]) -> TeamBullet {
    let mut base = BulletMetadata::new(content.to_string());
    base.instructivity_score = 80;
    base.tags = tags.iter().map(|s| s.to_string()).collect();
    TeamBullet::from_bullet(
        base,
        "alice".to_string(),
        Enforcement::Suggested,
        GovernanceTier::L1Auto,
    )
}

#[tokio::test]
async fn export_creates_one_md_per_bullet() {
    let vault = TempDir::new().unwrap();
    let cache = TeamCacheStorage::new(TeamConfig {
        team_id: "smoke".to_string(),
        ..TeamConfig::default()
    });

    let bullets = vec![
        make_bullet("Pin docker base image digests in CI.", &["ci", "docker"]),
        make_bullet("Run debug builds for tests; release skips overflow checks.", &["rust", "testing"]),
    ];
    cache
        .apply_sync(SyncResponse {
            updated: bullets,
            deleted: vec![],
            server_time: Utc::now(),
            tombstones: vec![],
            checksum: None,
        })
        .await;

    let exporter = VaultExporter::new(vault.path()).with_team_cache(&cache);
    let summary = exporter.export().await.unwrap();
    assert_eq!(summary.team_written, 2);

    let team_dir = vault.path().join("memorus").join("team");
    let entries: Vec<_> = std::fs::read_dir(&team_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .collect();
    assert_eq!(entries.len(), 2, "expected 2 .md files, got {entries:?}");

    let first = std::fs::read_to_string(&entries[0]).unwrap();
    assert!(first.starts_with("---\n"), "frontmatter fence missing");
    assert!(first.contains("kind: team"), "kind field missing");
    assert!(first.contains("AUTO-GENERATED"), "banner missing");
    // content lands in body, not frontmatter
    let after_fm = first.split("---\n").nth(2).unwrap_or_default();
    assert!(
        after_fm.contains("Pin docker") || after_fm.contains("Run debug"),
        "body missing content; got: {after_fm}"
    );
}
