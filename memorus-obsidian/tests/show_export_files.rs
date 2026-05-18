//! Dump exported markdown to a stable on-disk vault so a human can inspect
//! what an Obsidian user would actually see. Not a real test — passes
//! unconditionally; runs only when invoked by name.

use chrono::Utc;
use memorus_core::models::bullet::BulletMetadata;
use memorus_obsidian::VaultExporter;
use memorus_team::cache_storage::TeamCacheStorage;
use memorus_team::config::TeamConfig;
use memorus_team::sync_client::SyncResponse;
use memorus_team::types::{Enforcement, GovernanceTier, TeamBullet};

fn make_bullet(content: &str, tags: &[&str], score: u8) -> TeamBullet {
    let mut base = BulletMetadata::new(content.to_string());
    base.instructivity_score = score;
    base.tags = tags.iter().map(|s| s.to_string()).collect();
    TeamBullet::from_bullet(
        base,
        "alice".to_string(),
        Enforcement::Recommended,
        GovernanceTier::L2Review,
    )
}

#[tokio::test]
async fn write_demo_vault_for_human_inspection() {
    let vault = std::env::temp_dir().join("obs-test-vault-export");
    let _ = std::fs::remove_dir_all(&vault);
    std::fs::create_dir_all(&vault).unwrap();

    let cache = TeamCacheStorage::new(TeamConfig {
        team_id: "demo".to_string(),
        ..TeamConfig::default()
    });
    let bullets = vec![
        make_bullet("Pin docker base image digests in CI.", &["ci", "docker"], 82),
        make_bullet(
            "Run debug builds for tests; release builds skip overflow checks.",
            &["rust", "testing"],
            76,
        ),
        make_bullet(
            "Use feature flags for any risky migration; remove after one release cycle.",
            &["migration", "feature-flags"],
            88,
        ),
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

    let exporter = VaultExporter::new(&vault).with_team_cache(&cache);
    let summary = exporter.export().await.unwrap();
    println!("VAULT: {}", vault.display());
    println!("written={}", summary.team_written);
}
