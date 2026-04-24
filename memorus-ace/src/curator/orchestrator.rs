//! IdleOrchestrator — periodic consolidate runner for the Rust daemon (STORY-R094).
//!
//! Fires a consolidate pass only when ALL of these hold:
//! * the shared session map is empty (no active clients),
//! * the daemon has been idle for at least `min_idle_secs`,
//! * at least `min_gap_secs` have elapsed since the previous run.
//!
//! An internal [`tokio::sync::Mutex`] guarantees at most one consolidate
//! runs concurrently (acceptance criterion: concurrency-safe). Exceptions
//! inside the pipeline are logged but never propagate — the daemon
//! survives.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Utc};
use memorus_core::config::ConsolidateConfig;
use memorus_core::models::BulletMetadata;
use tokio::sync::{Mutex, Notify, RwLock};
use tokio::time::{Instant, interval};
use tracing::{debug, info};

use super::executor::{
    ConsolidateExecutor, ExecutionReport, MemoryAdapter, append_consolidate_log,
};
use super::{ConsolidateResult, Curator, CuratorConfig};

/// Async closure returning `true` when the daemon has zero sessions.
/// Boxed to keep the orchestrator free of generic parameters on its async fn.
pub type SessionsEmptyFn = Arc<
    dyn Fn() -> std::pin::Pin<
            Box<dyn std::future::Future<Output = bool> + Send>,
        > + Send
        + Sync,
>;

/// Callback producing the corpus view for consolidation.
pub type LoadBulletsFn = Box<dyn Fn() -> Vec<BulletMetadata> + Send + Sync>;

/// Optional stage executed **before** the consolidate pipeline (STORY-R095).
/// Boxed so callers can inject the `BatchAnalyzer` drain without forcing the
/// orchestrator to know the reflector crate.
pub type BatchStageFn = Arc<
    dyn Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>
        + Send
        + Sync,
>;

/// Optional stage executed **after** the consolidate pipeline (STORY-R097).
/// Boxed so callers can inject the `TopicEngine.run()` call without forcing
/// the orchestrator to know the topic subsystem.
pub type TopicStageFn = Arc<
    dyn Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>
        + Send
        + Sync,
>;

/// IdleOrchestrator coordinates consolidate runs inside the daemon.
pub struct IdleOrchestrator<A: MemoryAdapter + Send + Sync + 'static> {
    config: ConsolidateConfig,
    curator_config: CuratorConfig,
    adapter: Arc<A>,
    load_bullets: LoadBulletsFn,
    /// Optional pre-consolidate stage (STORY-R095 BatchAnalyzer).
    batch_stage: Option<BatchStageFn>,
    /// Optional post-consolidate stage (STORY-R097 TopicEngine).
    topic_stage: Option<TopicStageFn>,
    /// Last-activity tick updated by `touch()`.
    last_activity: Arc<RwLock<Instant>>,
    /// Last successful run timestamp.
    last_run: Arc<RwLock<Option<DateTime<Utc>>>>,
    /// Exclusive lock: at most one consolidate runs at a time.
    run_lock: Arc<Mutex<()>>,
    stop: Arc<Notify>,
}

impl<A: MemoryAdapter + Send + Sync + 'static> IdleOrchestrator<A> {
    pub fn new(
        config: ConsolidateConfig,
        curator_config: CuratorConfig,
        adapter: Arc<A>,
        load_bullets: LoadBulletsFn,
    ) -> Self {
        Self {
            config,
            curator_config,
            adapter,
            load_bullets,
            batch_stage: None,
            topic_stage: None,
            last_activity: Arc::new(RwLock::new(Instant::now())),
            last_run: Arc::new(RwLock::new(None)),
            run_lock: Arc::new(Mutex::new(())),
            stop: Arc::new(Notify::new()),
        }
    }

    /// Register a pre-consolidate stage (STORY-R095).
    pub fn set_batch_stage(&mut self, stage: BatchStageFn) {
        self.batch_stage = Some(stage);
    }

    /// Register a post-consolidate stage (STORY-R097).
    pub fn set_topic_stage(&mut self, stage: TopicStageFn) {
        self.topic_stage = Some(stage);
    }

    /// Mark the daemon as active now (called by any RPC handler).
    pub async fn touch(&self) {
        let mut la = self.last_activity.write().await;
        *la = Instant::now();
    }

    /// Signal the run_forever loop to exit.
    pub fn stop_signal(&self) -> Arc<Notify> {
        self.stop.clone()
    }

    /// Read the last successful run timestamp.
    pub async fn last_run(&self) -> Option<DateTime<Utc>> {
        *self.last_run.read().await
    }

    // ---- decision ----

    async fn should_run(&self, sessions_empty: &SessionsEmptyFn) -> bool {
        if !sessions_empty().await {
            return false;
        }
        let elapsed = self.last_activity.read().await.elapsed();
        if elapsed < Duration::from_secs(self.config.min_idle_secs) {
            return false;
        }
        if let Some(last) = *self.last_run.read().await {
            let gap = (Utc::now() - last)
                .to_std()
                .unwrap_or(Duration::ZERO);
            if gap < Duration::from_secs(self.config.min_gap_secs) {
                return false;
            }
        }
        true
    }

    // ---- core run ----

    /// Execute one consolidate + executor pass.
    ///
    /// The lock is acquired with `try_lock` so that an already-running
    /// consolidate does not queue up duplicate work. A forced run (from
    /// `consolidate --now`) still waits for the lock so results are
    /// consistent.
    pub async fn run_once(&self, force: bool) -> Option<ExecutionReport> {
        let _guard = if force {
            Some(self.run_lock.lock().await)
        } else {
            match self.run_lock.try_lock() {
                Ok(g) => Some(g),
                Err(_) => {
                    info!("orchestrator: already running, skipping");
                    return None;
                }
            }
        };

        let start = Utc::now();

        // STORY-R095 — run BatchAnalyzer stage BEFORE loading bullets so any
        // newly-produced bullets are visible to consolidate_corpus.
        if let Some(stage) = &self.batch_stage {
            stage().await;
        }

        let bullets = (self.load_bullets)();
        let curator = Curator::new(self.curator_config.clone());
        let scan: ConsolidateResult =
            curator.consolidate_corpus(&bullets, self.config.max_per_pass);

        let executor = ConsolidateExecutor::new(&*self.adapter, &self.config);
        let mut report = executor.execute(&scan);
        report.duration_seconds = (Utc::now() - start)
            .to_std()
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);

        append_consolidate_log(Path::new(&self.config.log_path), &report, start);

        // STORY-R097 — post-consolidate TopicEngine pass. Failures are logged
        // but never mask the successful consolidate report.
        if let Some(stage) = &self.topic_stage {
            stage().await;
        }

        *self.last_run.write().await = Some(Utc::now());
        Some(report)
    }

    // ---- main loop ----

    pub async fn run_forever(self: Arc<Self>, sessions_empty: SessionsEmptyFn) {
        info!(
            "IdleOrchestrator started (interval={}s idle>={}s gap>={}s)",
            self.config.check_interval_secs,
            self.config.min_idle_secs,
            self.config.min_gap_secs,
        );
        let mut tick = interval(Duration::from_secs(self.config.check_interval_secs));
        tick.tick().await; // consume the immediate tick at start

        loop {
            tokio::select! {
                _ = self.stop.notified() => {
                    info!("IdleOrchestrator stopping");
                    return;
                }
                _ = tick.tick() => {
                    if self.should_run(&sessions_empty).await {
                        // Exceptions inside executor are already caught per-op;
                        // here we just run and let tracing::error log anything.
                        let _ = self.run_once(false).await;
                    } else {
                        debug!("IdleOrchestrator: gate closed, sleeping");
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::curator::executor::{MemoryAdapter, MetadataPatch};
    use uuid::Uuid;

    fn sessions_fn(empty: bool) -> SessionsEmptyFn {
        Arc::new(move || Box::pin(async move { empty }))
    }

    /// Minimal fake: get_bullet always returns None (so executor no-ops).
    struct NoopAdapter;
    impl MemoryAdapter for NoopAdapter {
        fn get_bullet(&self, _id: &Uuid) -> Option<BulletMetadata> {
            None
        }
        fn update_metadata(&self, _id: &Uuid, _patch: MetadataPatch) {}
        fn mark_deleted(&self, _id: &Uuid, _when: DateTime<Utc>) {}
    }

    fn build_orch(tmpdir: &tempfile::TempDir) -> Arc<IdleOrchestrator<NoopAdapter>> {
        let mut cfg = ConsolidateConfig::default();
        cfg.check_interval_secs = 1;
        cfg.min_idle_secs = 0;
        cfg.min_gap_secs = 0;
        cfg.log_path = tmpdir
            .path()
            .join("log.md")
            .to_string_lossy()
            .to_string();
        cfg.review_queue_path = tmpdir
            .path()
            .join("q.jsonl")
            .to_string_lossy()
            .to_string();

        let load: LoadBulletsFn = Box::new(Vec::new);
        Arc::new(IdleOrchestrator::new(
            cfg,
            CuratorConfig::default(),
            Arc::new(NoopAdapter),
            load,
        ))
    }

    #[tokio::test]
    async fn test_force_run_executes() {
        let dir = tempfile::tempdir().unwrap();
        let orch = build_orch(&dir);
        let report = orch.run_once(true).await;
        assert!(report.is_some());
        assert!(orch.last_run().await.is_some());
    }

    #[tokio::test]
    async fn test_should_run_respects_sessions() {
        let dir = tempfile::tempdir().unwrap();
        let orch = build_orch(&dir);
        let sessions = sessions_fn(false);
        assert!(!orch.should_run(&sessions).await);
    }

    #[tokio::test]
    async fn test_should_run_allows_when_idle() {
        let dir = tempfile::tempdir().unwrap();
        let orch = build_orch(&dir);
        let sessions = sessions_fn(true);
        assert!(orch.should_run(&sessions).await);
    }

    #[tokio::test]
    async fn test_exclusive_lock() {
        let dir = tempfile::tempdir().unwrap();
        let orch = build_orch(&dir);
        // Hold the lock manually; second try_lock should fail
        let guard = orch.run_lock.lock().await;
        let r = orch.run_once(false).await;
        assert!(r.is_none());
        drop(guard);
    }

    #[tokio::test]
    async fn test_log_is_written_on_run() {
        let dir = tempfile::tempdir().unwrap();
        let orch = build_orch(&dir);
        let _ = orch.run_once(true).await;
        let log_file = dir.path().join("log.md");
        assert!(log_file.exists());
        let content = std::fs::read_to_string(&log_file).unwrap();
        assert!(content.contains("consolidate"));
    }
}
