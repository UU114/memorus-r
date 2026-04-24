//! TopicEngine — runs the TopicPage pipeline after consolidate.
//!
//! Mirrors `memorus/core/engines/topic/engine.py`. The pipeline is:
//! load active bullets → cluster → for each cluster decide skip / regen
//! / new → summarise via [`Summarizer`] → persist in
//! [`SqliteTopicStore`].

use std::collections::HashSet;
use std::time::Instant;

use anyhow::Result;
use memorus_core::config::TopicsConfig;
use tracing::warn;

use super::cluster::{BulletNode, Cluster, EdgeAdjacency, TopicClusterer};
use super::store::{
    SqliteTopicStore, TopicPage, compute_drift_fraction, compute_source_hash,
    generate_topic_id, slugify,
};
use super::summarize::{FallbackSummarizer, Summarizer};

/// Outcome of one [`TopicEngine::run`] pass.
#[derive(Debug, Default, Clone)]
pub struct TopicRunReport {
    pub clusters_found: usize,
    pub pages_created: usize,
    pub pages_updated: usize,
    pub pages_unchanged: usize,
    pub orphan_candidates: Vec<String>,
    pub llm_calls: usize,
    pub fallback_calls: usize,
    pub duration_seconds: f64,
}

/// Thin TopicEngine façade — generic over the summariser + edge source.
pub struct TopicEngine<'a, S: Summarizer, E: EdgeAdjacency + ?Sized> {
    config: TopicsConfig,
    clusterer: TopicClusterer<'a, E>,
    summarizer: S,
    store: &'a SqliteTopicStore,
}

impl<'a, S: Summarizer, E: EdgeAdjacency + ?Sized> TopicEngine<'a, S, E> {
    pub fn new(
        config: TopicsConfig,
        clusterer: TopicClusterer<'a, E>,
        summarizer: S,
        store: &'a SqliteTopicStore,
    ) -> Self {
        Self {
            config,
            clusterer,
            summarizer,
            store,
        }
    }

    pub fn run(&self, bullets: &[BulletNode], force: bool) -> Result<TopicRunReport> {
        let start = Instant::now();
        let mut report = TopicRunReport::default();

        if !self.config.enabled && !force {
            return Ok(report);
        }
        if bullets.is_empty() {
            report.duration_seconds = start.elapsed().as_secs_f64();
            return Ok(report);
        }

        let clusters = self.clusterer.cluster(bullets);
        report.clusters_found = clusters.len();
        if clusters.is_empty() {
            report.duration_seconds = start.elapsed().as_secs_f64();
            return Ok(report);
        }

        let bullet_lookup: std::collections::HashMap<String, String> = bullets
            .iter()
            .map(|b| (b.bullet_id.clone(), b.content.clone()))
            .collect();

        let mut seen_source_hashes: HashSet<String> = HashSet::new();
        let mut active_page_ids: HashSet<String> = HashSet::new();

        for cluster in &clusters {
            let sh = compute_source_hash(&cluster.bullet_ids);
            seen_source_hashes.insert(sh.clone());

            let existing = self.store.get_by_source_hash(&sh)?;
            if let Some(page) = existing {
                if !force {
                    report.pages_unchanged += 1;
                    active_page_ids.insert(page.id);
                    continue;
                }
            }

            let drift_target = self.find_drift_target(cluster)?;
            if let Some(target) = &drift_target {
                if !force {
                    let drift =
                        compute_drift_fraction(&target.bullet_ids, &cluster.bullet_ids);
                    if drift < self.config.page_regen_drift_threshold {
                        report.pages_unchanged += 1;
                        active_page_ids.insert(target.id.clone());
                        continue;
                    }
                }
            }

            let mut page = self.summarise_cluster(cluster, &bullet_lookup, &sh, &mut report);

            if let Some(target) = drift_target {
                page.id = target.id.clone();
                page.created_at = target.created_at;
                report.pages_updated += 1;
            } else {
                report.pages_created += 1;
            }

            let saved = self.store.upsert(page)?;
            active_page_ids.insert(saved.id.clone());
            if let Err(e) = self.store.write_md(&saved, &bullet_lookup, &[]) {
                warn!("TopicEngine MD write failed for {}: {}", saved.slug, e);
            }
        }

        // Orphan scan — mark, never physically delete.
        match self.store.list_all() {
            Ok(pages) => {
                for p in pages {
                    if active_page_ids.contains(&p.id) {
                        continue;
                    }
                    if seen_source_hashes.contains(&p.source_hash) {
                        continue;
                    }
                    report.orphan_candidates.push(p.id);
                }
            }
            Err(e) => warn!("TopicEngine orphan scan failed: {}", e),
        }

        report.duration_seconds = start.elapsed().as_secs_f64();
        Ok(report)
    }

    fn summarise_cluster(
        &self,
        cluster: &Cluster,
        bullet_lookup: &std::collections::HashMap<String, String>,
        source_hash: &str,
        report: &mut TopicRunReport,
    ) -> TopicPage {
        let contents: Vec<String> = cluster
            .bullet_ids
            .iter()
            .map(|bid| bullet_lookup.get(bid).cloned().unwrap_or_default())
            .collect();
        let sr = self.summarizer.summarize(&contents, None);
        if sr.model_hash.starts_with("fallback:") {
            report.fallback_calls += 1;
        } else {
            report.llm_calls += 1;
        }
        let topic_id = generate_topic_id(source_hash);
        let slug = slugify(&sr.title);
        TopicPage::new(
            topic_id,
            if slug.is_empty() { "untitled".into() } else { slug },
            sr.title,
            sr.summary,
            cluster.bullet_ids.clone(),
            source_hash.to_string(),
            sr.model_hash,
        )
    }

    fn find_drift_target(&self, cluster: &Cluster) -> Result<Option<TopicPage>> {
        let cluster_ids: HashSet<&str> =
            cluster.bullet_ids.iter().map(|s| s.as_str()).collect();
        if cluster_ids.is_empty() {
            return Ok(None);
        }
        let mut best: Option<TopicPage> = None;
        let mut best_overlap = 0usize;
        let pages = self.store.list_all()?;
        for page in pages {
            let overlap = page
                .bullet_ids
                .iter()
                .filter(|id| cluster_ids.contains(id.as_str()))
                .count();
            if overlap > best_overlap {
                best_overlap = overlap;
                best = Some(page);
            }
        }
        let needed = (cluster_ids.len() / 2).max(1);
        if best_overlap >= needed { Ok(best) } else { Ok(None) }
    }
}

/// Convenience alias when the caller wants the plain fallback path.
pub type FallbackTopicEngine<'a, E> = TopicEngine<'a, FallbackSummarizer, E>;

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topic::cluster::{BulletNode, NoEdges, TopicClusterer};
    use memorus_core::config::TopicsConfig;

    fn bullets(n: usize, start: usize) -> Vec<BulletNode> {
        (0..n)
            .map(|i| BulletNode {
                bullet_id: format!("b{}", start + i),
                content: format!("topic content {}", start + i),
                decay_weight: 1.0,
                archived: false,
                embedding: Some(vec![1.0, 0.0]),
            })
            .collect()
    }

    fn fresh_store() -> (SqliteTopicStore, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let store = SqliteTopicStore::new(
            dir.path().join("topics.db").to_str().unwrap(),
            dir.path().join("pages").to_str().unwrap(),
        )
        .unwrap();
        (store, dir)
    }

    #[test]
    fn disabled_returns_empty_report() {
        let (store, _dir) = fresh_store();
        let cfg = TopicsConfig {
            enabled: false,
            ..TopicsConfig::default()
        };
        let clusterer = TopicClusterer::<NoEdges>::embedding_only(3, 0.1);
        let engine = TopicEngine::new(cfg, clusterer, FallbackSummarizer, &store);
        let report = engine.run(&bullets(5, 0), false).unwrap();
        assert_eq!(report.clusters_found, 0);
        assert_eq!(report.pages_created, 0);
    }

    #[test]
    fn enabled_creates_new_page_for_cluster() {
        let (store, _dir) = fresh_store();
        let cfg = TopicsConfig {
            enabled: true,
            min_cluster_size: 3,
            ..TopicsConfig::default()
        };
        let clusterer = TopicClusterer::<NoEdges>::embedding_only(3, 0.1);
        let engine = TopicEngine::new(cfg, clusterer, FallbackSummarizer, &store);
        let report = engine.run(&bullets(5, 0), false).unwrap();
        assert_eq!(report.clusters_found, 1);
        assert_eq!(report.pages_created, 1);
        let all = store.list_all().unwrap();
        assert_eq!(all.len(), 1);
    }

    #[test]
    fn same_bullets_second_pass_skips() {
        let (store, _dir) = fresh_store();
        let cfg = TopicsConfig {
            enabled: true,
            min_cluster_size: 3,
            ..TopicsConfig::default()
        };
        let clusterer = TopicClusterer::<NoEdges>::embedding_only(3, 0.1);
        let engine = TopicEngine::new(cfg, clusterer, FallbackSummarizer, &store);
        let _ = engine.run(&bullets(4, 0), false).unwrap();
        let report = engine.run(&bullets(4, 0), false).unwrap();
        assert_eq!(report.pages_unchanged, 1);
        assert_eq!(report.pages_created, 0);
    }

    #[test]
    fn force_regenerates_even_without_drift() {
        let (store, _dir) = fresh_store();
        let cfg = TopicsConfig {
            enabled: true,
            min_cluster_size: 3,
            ..TopicsConfig::default()
        };
        let clusterer = TopicClusterer::<NoEdges>::embedding_only(3, 0.1);
        let engine = TopicEngine::new(cfg, clusterer, FallbackSummarizer, &store);
        let _ = engine.run(&bullets(4, 0), false).unwrap();
        let report = engine.run(&bullets(4, 0), true).unwrap();
        // Force path goes through summarise; either created or updated, not unchanged.
        assert_eq!(report.pages_unchanged, 0);
    }
}
