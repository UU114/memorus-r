//! Shadow Merge: multi-source retrieval result merging with layer-based scoring.
//!
//! Merges local and team search results using configurable boost factors,
//! deduplication by content hash, incompatible_tags conflict resolution,
//! and mandatory enforcement injection.

use std::collections::HashSet;

use memorus_core::models::bullet::BulletMetadata;

use crate::multi_pool::BackendResults;
use crate::storage_backend::{MandatorySource, TeamSearchResult};
use crate::types::Enforcement;

/// Configuration for Shadow Merge scoring.
#[derive(Debug, Clone)]
pub struct ShadowMergeConfig {
    /// Boost factor for local results (default: 1.5).
    pub local_boost: f64,
    /// Boost factor for team results (default: 1.0).
    pub team_boost: f64,
}

impl Default for ShadowMergeConfig {
    fn default() -> Self {
        Self {
            local_boost: 1.5,
            team_boost: 1.0,
        }
    }
}

/// A single result after shadow merge, with source tracking.
#[derive(Debug, Clone)]
pub struct MergedResult {
    /// The original bullet metadata.
    pub bullet: BulletMetadata,
    /// Computed effective score after layer boost and decay.
    pub effective_score: f64,
    /// Source backend name ("local", "git-fallback", "team-cache", etc.).
    pub source: String,
    /// Whether this is a mandatory team bullet.
    pub is_mandatory: bool,
}

/// Merge local and team search results with layer-based scoring.
///
/// Algorithm:
/// 1. Process local results with local_boost (1.5)
/// 2. Process team results with team_boost (1.0)
/// 3. Check for mandatory enforcement (injected at top)
/// 4. Deduplicate by content hash (keep highest score)
/// 5. Check incompatible_tags conflicts (local wins)
/// 6. Sort by effective_score descending
/// 7. Prepend mandatory items
///
/// Performance target: < 1ms for 100 items.
pub fn shadow_merge(
    local_results: &[TeamSearchResult],
    team_results: &[BackendResults],
    config: &ShadowMergeConfig,
) -> Vec<MergedResult> {
    let mut merged: Vec<MergedResult> = Vec::new();
    let mut mandatory: Vec<MergedResult> = Vec::new();
    let mut seen_hashes: HashSet<String> = HashSet::new();
    // Track local tags for conflict detection
    let mut local_tags: HashSet<String> = HashSet::new();

    // 1. Process local results
    for r in local_results {
        if seen_hashes.insert(r.bullet.hash.clone()) {
            // Collect local tags for later conflict checking
            for tag in &r.bullet.tags {
                local_tags.insert(tag.clone());
            }

            let effective_score = r.score * r.bullet.decay_weight * config.local_boost;
            merged.push(MergedResult {
                bullet: r.bullet.clone(),
                effective_score,
                source: "local".to_string(),
                is_mandatory: false,
            });
        }
    }

    // 2. Process team results
    for backend in team_results {
        for r in &backend.results {
            // Skip duplicates
            if !seen_hashes.insert(r.bullet.hash.clone()) {
                continue;
            }

            // Check incompatible_tags conflict with local
            if has_tag_conflict(&r.bullet, &local_tags) {
                continue; // Local wins, skip conflicting team bullet
            }

            // TRUST GATE: honor a bullet as Mandatory ONLY when its TYPED
            // enforcement is Mandatory AND its provenance is trusted
            // (LocalAuthored or HMAC-Verified). Never re-derive from the
            // freeform metadata map. An untrusted (Synced/External) Mandatory
            // bullet is DEMOTED to advisory — not dropped — so it sinks by score.
            let honored_mandatory =
                r.enforcement == Enforcement::Mandatory && is_trusted_source(r.source);

            if honored_mandatory {
                mandatory.push(MergedResult {
                    bullet: r.bullet.clone(),
                    effective_score: f64::MAX,
                    source: backend.backend_name.clone(),
                    is_mandatory: true,
                });
            } else {
                if r.enforcement == Enforcement::Mandatory {
                    tracing::warn!(
                        hash = %r.bullet.hash,
                        source = ?r.source,
                        backend = %backend.backend_name,
                        "demoting untrusted mandatory team bullet to advisory"
                    );
                }
                let effective_score = r.score * r.bullet.decay_weight * config.team_boost;
                merged.push(MergedResult {
                    bullet: r.bullet.clone(),
                    effective_score,
                    source: backend.backend_name.clone(),
                    is_mandatory: false,
                });
            }
        }
    }

    // 3. Sort non-mandatory by effective_score descending
    merged.sort_by(|a, b| {
        b.effective_score
            .partial_cmp(&a.effective_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // 4. Sort mandatory items by hash for deterministic ordering
    mandatory.sort_by(|a, b| a.bullet.hash.cmp(&b.bullet.hash));

    // 5. Prepend mandatory items
    mandatory.extend(merged);
    mandatory
}

/// Check if a team bullet conflicts with local tags via incompatible_tags.
fn has_tag_conflict(team_bullet: &BulletMetadata, local_tags: &HashSet<String>) -> bool {
    for tag in &team_bullet.incompatible_tags {
        if local_tags.contains(tag) {
            return true;
        }
    }
    false
}

/// Whether a provenance is trusted to carry honored Mandatory enforcement.
///
/// `LocalAuthored` (authored locally, never transited the network) and
/// `Verified` (HMAC-verified) are trusted. `Synced` and `External` are NOT:
/// their Mandatory enforcement is demoted to advisory until a per-bullet HMAC
/// upgrades them to `Verified` (transport milestone). This is fail-closed: the
/// `trust_git_fallback` opt-in is intentionally inert until per-bullet
/// signature verification is wired, so a bare config flag can never blanket-
/// promote unsigned git/synced content.
fn is_trusted_source(source: MandatorySource) -> bool {
    matches!(
        source,
        MandatorySource::LocalAuthored | MandatorySource::Verified
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use memorus_core::models::bullet::BulletMetadata;

    /// Helper: create a TeamSearchResult with content, score, and default decay_weight=1.0.
    fn make_result(content: &str, score: f64) -> TeamSearchResult {
        TeamSearchResult::new(BulletMetadata::new(content.to_string()), score)
    }

    /// Helper: create a TeamSearchResult with explicit hash (for dedup tests).
    fn make_result_with_hash(content: &str, hash: &str, score: f64) -> TeamSearchResult {
        let mut bullet = BulletMetadata::new(content.to_string());
        bullet.hash = hash.to_string();
        TeamSearchResult::new(bullet, score)
    }

    /// Helper: create a TeamSearchResult with tags.
    fn make_result_with_tags(content: &str, score: f64, tags: Vec<&str>) -> TeamSearchResult {
        let mut bullet = BulletMetadata::new(content.to_string());
        bullet.tags = tags.into_iter().map(|s| s.to_string()).collect();
        TeamSearchResult::new(bullet, score)
    }

    /// Helper: create a TeamSearchResult with incompatible_tags.
    fn make_result_with_incompatible(
        content: &str,
        score: f64,
        incompatible: Vec<&str>,
    ) -> TeamSearchResult {
        let mut bullet = BulletMetadata::new(content.to_string());
        bullet.incompatible_tags = incompatible.into_iter().map(|s| s.to_string()).collect();
        TeamSearchResult::new(bullet, score)
    }

    /// Helper: create a trusted (locally authored) mandatory TeamSearchResult.
    fn make_mandatory_result(content: &str, score: f64) -> TeamSearchResult {
        TeamSearchResult::with_provenance(
            BulletMetadata::new(content.to_string()),
            score,
            Enforcement::Mandatory,
            MandatorySource::LocalAuthored,
        )
    }

    /// Helper: create an UNTRUSTED mandatory result with a given provenance
    /// (Synced/External) — used to assert demotion.
    fn make_untrusted_mandatory(
        content: &str,
        score: f64,
        source: MandatorySource,
    ) -> TeamSearchResult {
        TeamSearchResult::with_provenance(
            BulletMetadata::new(content.to_string()),
            score,
            Enforcement::Mandatory,
            source,
        )
    }

    /// Helper: create a TeamSearchResult with custom decay_weight.
    fn make_result_with_decay(content: &str, score: f64, decay: f64) -> TeamSearchResult {
        let mut bullet = BulletMetadata::new(content.to_string());
        bullet.decay_weight = decay;
        TeamSearchResult::new(bullet, score)
    }

    // --- Test 1: Pure local results (no team) ---
    #[test]
    fn test_local_only_applies_local_boost() {
        let config = ShadowMergeConfig::default();
        let local = vec![
            make_result("local item A", 0.9),
            make_result("local item B", 0.7),
        ];

        let results = shadow_merge(&local, &[], &config);

        assert_eq!(results.len(), 2);
        // A: 0.9 * 1.0 (decay) * 1.5 (local_boost) = 1.35
        assert!((results[0].effective_score - 1.35).abs() < 1e-9);
        assert_eq!(results[0].source, "local");
        assert!(!results[0].is_mandatory);
        // B: 0.7 * 1.0 * 1.5 = 1.05
        assert!((results[1].effective_score - 1.05).abs() < 1e-9);
        assert_eq!(results[1].source, "local");
    }

    // --- Test 2: Local + Team merge sort (boost comparison) ---
    #[test]
    fn test_local_and_team_merge_with_boosts() {
        let config = ShadowMergeConfig::default();
        let local = vec![make_result("local high", 0.8)];
        let team = vec![BackendResults {
            backend_name: "team-cache".to_string(),
            results: vec![make_result("team high", 0.95)],
        }];

        let results = shadow_merge(&local, &team, &config);

        assert_eq!(results.len(), 2);
        // local: 0.8 * 1.0 * 1.5 = 1.2
        // team:  0.95 * 1.0 * 1.0 = 0.95
        // local should rank higher due to boost
        assert_eq!(results[0].source, "local");
        assert!((results[0].effective_score - 1.2).abs() < 1e-9);
        assert_eq!(results[1].source, "team-cache");
        assert!((results[1].effective_score - 0.95).abs() < 1e-9);
    }

    // --- Test 3: Mandatory bullet injected at top ---
    #[test]
    fn test_mandatory_bullet_injected_at_top() {
        let config = ShadowMergeConfig::default();
        let local = vec![make_result("local best", 1.0)];
        let team = vec![BackendResults {
            backend_name: "team-server".to_string(),
            results: vec![
                make_result("team normal", 0.5),
                make_mandatory_result("team mandatory", 0.3),
            ],
        }];

        let results = shadow_merge(&local, &team, &config);

        assert_eq!(results.len(), 3);
        // First result must be mandatory
        assert!(results[0].is_mandatory);
        assert_eq!(results[0].bullet.content, "team mandatory");
        assert_eq!(results[0].effective_score, f64::MAX);
        // Remaining sorted by score
        assert_eq!(results[1].source, "local");
        assert_eq!(results[2].source, "team-server");
    }

    // --- Test 4: Content hash dedup (local wins) ---
    #[test]
    fn test_dedup_by_hash_local_wins() {
        let config = ShadowMergeConfig::default();
        let local = vec![make_result_with_hash("content A", "hash-dup", 0.8)];
        let team = vec![BackendResults {
            backend_name: "team".to_string(),
            results: vec![make_result_with_hash("content A dup", "hash-dup", 0.99)],
        }];

        let results = shadow_merge(&local, &team, &config);

        // Only local copy retained
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].source, "local");
        assert_eq!(results[0].bullet.content, "content A");
    }

    // --- Test 5: incompatible_tags conflict excludes team bullet ---
    #[test]
    fn test_incompatible_tags_conflict_excludes_team() {
        let config = ShadowMergeConfig::default();
        let local = vec![make_result_with_tags("local with rust tag", 0.9, vec!["rust"])];
        let team = vec![BackendResults {
            backend_name: "team".to_string(),
            results: vec![
                make_result_with_incompatible("team conflicts", 0.95, vec!["rust"]),
                make_result("team no conflict", 0.6),
            ],
        }];

        let results = shadow_merge(&local, &team, &config);

        // "team conflicts" should be excluded; "team no conflict" kept
        assert_eq!(results.len(), 2);
        let contents: Vec<&str> = results.iter().map(|r| r.bullet.content.as_str()).collect();
        assert!(contents.contains(&"local with rust tag"));
        assert!(contents.contains(&"team no conflict"));
        assert!(!contents.contains(&"team conflicts"));
    }

    // --- Test 6: Empty input returns empty ---
    #[test]
    fn test_empty_input_returns_empty() {
        let config = ShadowMergeConfig::default();
        let results = shadow_merge(&[], &[], &config);
        assert!(results.is_empty());
    }

    // --- Test 7: Empty team results equivalent to pure local ---
    #[test]
    fn test_empty_team_equals_local_only() {
        let config = ShadowMergeConfig::default();
        let local = vec![make_result("only local", 0.5)];
        let team: Vec<BackendResults> = vec![];

        let results = shadow_merge(&local, &team, &config);

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].source, "local");
        assert!((results[0].effective_score - 0.75).abs() < 1e-9);
    }

    // --- Test 8: Multiple team backends merge correctly ---
    #[test]
    fn test_multiple_team_backends() {
        let config = ShadowMergeConfig::default();
        let local: Vec<TeamSearchResult> = vec![];
        let team = vec![
            BackendResults {
                backend_name: "git-fallback".to_string(),
                results: vec![make_result("from git", 0.8)],
            },
            BackendResults {
                backend_name: "team-cache".to_string(),
                results: vec![make_result("from cache", 0.6)],
            },
        ];

        let results = shadow_merge(&local, &team, &config);

        assert_eq!(results.len(), 2);
        // 0.8 > 0.6, git-fallback first
        assert_eq!(results[0].source, "git-fallback");
        assert!((results[0].effective_score - 0.8).abs() < 1e-9);
        assert_eq!(results[1].source, "team-cache");
        assert!((results[1].effective_score - 0.6).abs() < 1e-9);
    }

    // --- Test 9: decay_weight affects sorting ---
    #[test]
    fn test_decay_weight_affects_sorting() {
        let config = ShadowMergeConfig::default();
        // Same raw score, different decay
        let local = vec![
            make_result_with_decay("fresh item", 0.8, 1.0),
            make_result_with_decay("stale item", 0.8, 0.5),
        ];

        let results = shadow_merge(&local, &[], &config);

        assert_eq!(results.len(), 2);
        // fresh: 0.8 * 1.0 * 1.5 = 1.2
        // stale: 0.8 * 0.5 * 1.5 = 0.6
        assert_eq!(results[0].bullet.content, "fresh item");
        assert!((results[0].effective_score - 1.2).abs() < 1e-9);
        assert_eq!(results[1].bullet.content, "stale item");
        assert!((results[1].effective_score - 0.6).abs() < 1e-9);
    }

    // --- Test 10: Custom config parameters ---
    #[test]
    fn test_custom_config() {
        let config = ShadowMergeConfig {
            local_boost: 1.0,
            team_boost: 2.0,
        };
        let local = vec![make_result("local", 0.5)];
        let team = vec![BackendResults {
            backend_name: "team".to_string(),
            results: vec![make_result("team", 0.5)],
        }];

        let results = shadow_merge(&local, &team, &config);

        assert_eq!(results.len(), 2);
        // team: 0.5 * 1.0 * 2.0 = 1.0
        // local: 0.5 * 1.0 * 1.0 = 0.5
        // team should rank first with higher boost
        assert_eq!(results[0].source, "team");
        assert!((results[0].effective_score - 1.0).abs() < 1e-9);
        assert_eq!(results[1].source, "local");
        assert!((results[1].effective_score - 0.5).abs() < 1e-9);
    }

    // --- Test 11: Default config values ---
    #[test]
    fn test_default_config() {
        let config = ShadowMergeConfig::default();
        assert!((config.local_boost - 1.5).abs() < f64::EPSILON);
        assert!((config.team_boost - 1.0).abs() < f64::EPSILON);
    }

    // --- Test 13: External mandatory bullet is DEMOTED, not injected ---
    #[test]
    fn test_external_mandatory_demoted_to_advisory() {
        let config = ShadowMergeConfig::default();
        let local: Vec<TeamSearchResult> = vec![make_result("local advisory", 0.95)];
        let team = vec![BackendResults {
            backend_name: "git-fallback".to_string(),
            results: vec![make_untrusted_mandatory(
                "malicious git mandatory",
                0.3,
                MandatorySource::External,
            )],
        }];

        let results = shadow_merge(&local, &team, &config);

        // The git-fallback "Mandatory" line must NOT reach position 0 and must
        // be demoted to advisory (scored, not f64::MAX).
        assert_eq!(results.len(), 2);
        assert!(!results[0].is_mandatory);
        assert_eq!(results[0].source, "local");
        let git = results
            .iter()
            .find(|r| r.bullet.content == "malicious git mandatory")
            .unwrap();
        assert!(!git.is_mandatory);
        // demoted score = raw * decay * team_boost = 0.3 * 1.0 * 1.0
        assert!((git.effective_score - 0.3).abs() < 1e-9);
    }

    // --- Test 14: Synced mandatory bullet is DEMOTED in no-key mode ---
    #[test]
    fn test_synced_mandatory_demoted_without_key() {
        let config = ShadowMergeConfig::default();
        let team = vec![BackendResults {
            backend_name: "team-cache".to_string(),
            results: vec![make_untrusted_mandatory(
                "unverified synced mandatory",
                0.5,
                MandatorySource::Synced,
            )],
        }];

        let results = shadow_merge(&[], &team, &config);

        assert_eq!(results.len(), 1);
        assert!(!results[0].is_mandatory);
        assert!((results[0].effective_score - 0.5).abs() < 1e-9);
    }

    // --- Test 12: Mandatory items from multiple backends ---
    #[test]
    fn test_multiple_mandatory_items() {
        let config = ShadowMergeConfig::default();
        let local: Vec<TeamSearchResult> = vec![];
        let team = vec![
            BackendResults {
                backend_name: "backend-a".to_string(),
                results: vec![make_mandatory_result("mandatory A", 0.5)],
            },
            BackendResults {
                backend_name: "backend-b".to_string(),
                results: vec![make_mandatory_result("mandatory B", 0.3)],
            },
        ];

        let results = shadow_merge(&local, &team, &config);

        assert_eq!(results.len(), 2);
        assert!(results[0].is_mandatory);
        assert!(results[1].is_mandatory);
        assert_eq!(results[0].effective_score, f64::MAX);
        assert_eq!(results[1].effective_score, f64::MAX);
    }
}
