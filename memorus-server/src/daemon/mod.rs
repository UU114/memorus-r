//! Daemon server: lifecycle management, session tracking, idle watchdog.
//!
//! The daemon is a background process that holds shared resources (future: ONNX models)
//! and exposes them via IPC to multiple concurrent sessions.

pub mod error;
pub mod ipc;
pub mod protocol;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use memorus_ace::curator::executor::{
    ExecutionReport, MemoryAdapter, MetadataPatch,
};
use memorus_ace::curator::orchestrator::{IdleOrchestrator, LoadBulletsFn};
use memorus_ace::curator::CuratorConfig;
use memorus_core::config::ConsolidateConfig;
use memorus_core::engine::MetadataPatchEntry;
use memorus_core::memory::AsyncMemory;
use memorus_core::models::BulletMetadata;
use tokio::sync::{Notify, RwLock, Semaphore};
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tracing::{debug, error, info, warn};

/// Maximum time to wait for the next request line on an idle connection before
/// the connection is dropped. Prevents a silent client from holding a handler
/// task (and a connection permit) open forever.
const READ_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum number of concurrently handled client connections. Bounds the
/// number of spawned handler tasks so an adversary cannot exhaust task/memory
/// resources by opening many connections at once.
const MAX_CONCURRENT_CONNECTIONS: usize = 64;

use self::error::{DaemonError, Result};
use self::ipc::{IpcListener, read_line, write_line};
use self::protocol::{RpcMethod, RpcRequest, RpcResponse};

/// Real consolidate adapter backed by a live [`AsyncMemory`] engine.
///
/// The curator's [`MemoryAdapter`] is synchronous, but `AsyncMemory` is
/// async, so each call bridges into the runtime. We only do this on a
/// multi-threaded runtime (`block_in_place` + `block_on`); on a current-thread
/// runtime — which the daemon never uses in production, only some unit tests —
/// the bridge is skipped to avoid the "runtime within runtime" panic.
///
/// Durability scope (honest):
/// * `get_bullet` reads the live corpus, so the executor processes REAL
///   bullets (vs the old `NoopAdapter` that always returned `None`).
/// * `mark_deleted` is durably applied via `AsyncMemory::persist_decay_sweep`,
///   which resolves the bullet UUID to its storage record id and removes it —
///   this covers merge-loser deletes, redundant soft-deletes, and
///   auto-supersede deletes.
/// * `update_metadata` (sources / supersedes / conflict markers) is durably
///   applied via `AsyncMemory::persist_metadata_patch`, which resolves the
///   bullet UUID to its storage record and rewrites only the patched payload
///   keys in place — preserving knowledge-evolution provenance on the winner
///   side of a merge / auto-supersede / conflict mark.
pub struct AsyncMemoryAdapter {
    memory: Arc<AsyncMemory>,
    handle: tokio::runtime::Handle,
}

impl AsyncMemoryAdapter {
    pub fn new(memory: Arc<AsyncMemory>) -> Self {
        Self {
            memory,
            handle: tokio::runtime::Handle::current(),
        }
    }

    /// Run an async op to completion from a synchronous trait method without
    /// panicking on a current-thread runtime. Returns `None` when bridging is
    /// not possible (current-thread runtime).
    fn block_bridge<F, T>(&self, fut: F) -> Option<T>
    where
        F: std::future::Future<Output = T>,
    {
        use tokio::runtime::RuntimeFlavor;
        if self.handle.runtime_flavor() == RuntimeFlavor::CurrentThread {
            warn!("AsyncMemoryAdapter: current-thread runtime, skipping durable op");
            return None;
        }
        Some(tokio::task::block_in_place(|| self.handle.block_on(fut)))
    }
}

impl MemoryAdapter for AsyncMemoryAdapter {
    fn get_bullet(&self, id: &uuid::Uuid) -> Option<BulletMetadata> {
        let target = *id;
        let bullets = self
            .block_bridge(self.memory.get_all(None, None, None, None))?
            .unwrap_or_default();
        bullets.into_iter().find(|b| b.id == target)
    }

    fn update_metadata(&self, id: &uuid::Uuid, patch: MetadataPatch) {
        // Convert the executor's patch into the backend-neutral core entry and
        // persist it durably. This preserves knowledge-evolution provenance
        // (sources / supersede markers / conflict markers) that a delete alone
        // would lose. `conflict_resolution` is carried as a pre-serialized JSON
        // blob so memorus-core stays agnostic of the ace ConflictType.
        let entry = MetadataPatchEntry {
            sources: patch.sources,
            supersedes: patch.supersedes,
            superseded_by: patch.superseded_by,
            conflict_with: patch.conflict_with,
            conflict_resolution_json: patch.conflict_resolution.map(|r| {
                serde_json::json!({
                    "conflict_type": r.conflict_type.as_wire_str(),
                    "reason": r.reason,
                    "confidence": r.confidence,
                    "resolved_at": r.resolved_at.to_rfc3339(),
                })
            }),
            updated_at: patch.updated_at,
        };
        match self.block_bridge(self.memory.persist_metadata_patch(&[(*id, entry)])) {
            Some(Ok(n)) => {
                debug!("AsyncMemoryAdapter: update_metadata({id}) patched {n} record(s)");
            }
            Some(Err(e)) => error!("AsyncMemoryAdapter: update_metadata({id}) failed: {e}"),
            None => {}
        }
    }

    fn mark_deleted(&self, id: &uuid::Uuid, _when: chrono::DateTime<Utc>) {
        // Durable delete by bullet UUID (resolved to record id internally).
        match self.block_bridge(self.memory.persist_decay_sweep(&[], &[*id])) {
            Some(Ok((_, archived))) => {
                debug!("AsyncMemoryAdapter: mark_deleted({id}) removed {archived} record(s)");
            }
            Some(Err(e)) => error!("AsyncMemoryAdapter: mark_deleted({id}) failed: {e}"),
            None => {}
        }
    }
}

/// Configuration for the daemon process.
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    /// Idle timeout in seconds before auto-exit (default: 300 = 5 minutes).
    pub idle_timeout_secs: u64,
    /// Path to the PID file.
    pub pid_path: PathBuf,
    /// IPC socket/pipe path.
    pub socket_path: String,
    /// Consolidate / IdleOrchestrator config (STORY-R094).
    pub consolidate: ConsolidateConfig,
    /// Curator config forwarded to the orchestrator's internal scan. Defaults
    /// to the bridged ace default (dedup 0.9); populated from `[ace.curator]`
    /// when `memorus_config_path` is set (see `resolve_daemon_config`).
    pub curator: CuratorConfig,
    /// Optional path to a full `MemorusConfig` file (TOML or YAML). When set,
    /// `DaemonServer::start` builds the shared memory engine from it so the
    /// daemon's store can be persistent (e.g. sqlite-on-disk) and survive a
    /// restart. `None` keeps the default in-memory engine (backward safe).
    pub memorus_config_path: Option<PathBuf>,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            idle_timeout_secs: 300,
            pid_path: ipc::default_pid_path(),
            socket_path: ipc::default_ipc_path(),
            consolidate: ConsolidateConfig::default(),
            curator: CuratorConfig::default(),
            memorus_config_path: None,
        }
    }
}

/// Information about a registered session.
#[derive(Debug, Clone)]
pub struct SessionInfo {
    /// When this session was registered.
    pub registered_at: chrono::DateTime<Utc>,
}

/// The daemon server holding shared resources and session state.
pub struct DaemonServer {
    sessions: Arc<RwLock<HashMap<String, SessionInfo>>>,
    idle_timeout: Duration,
    last_activity: Arc<RwLock<Instant>>,
    shutdown_signal: Arc<Notify>,
    config: DaemonConfig,
    orchestrator: Arc<IdleOrchestrator<AsyncMemoryAdapter>>,
    /// Shared memory engine the orchestrator consolidates over. Held so the
    /// adapter and `load_bullets` operate on the same store.
    memory: Arc<AsyncMemory>,
    /// Bounds the number of concurrently handled connections.
    conn_limit: Arc<Semaphore>,
}

impl DaemonServer {
    /// Create a new daemon server with the given configuration, backed by a
    /// default in-memory engine. Used by tests; `start` builds the engine from
    /// the full `MemorusConfig` so deployments get a persistent store.
    pub fn new(config: DaemonConfig) -> Self {
        let memory = Arc::new(
            futures_block_on_default_memory(),
        );
        Self::with_memory(config, memory)
    }

    /// Create a daemon server over an explicit shared memory engine. The
    /// orchestrator's adapter and `load_bullets` both read from it so
    /// consolidate processes — and durably deletes — real bullets.
    pub fn with_memory(config: DaemonConfig, memory: Arc<AsyncMemory>) -> Self {
        let adapter = Arc::new(AsyncMemoryAdapter::new(memory.clone()));

        // load_bullets snapshots the live corpus each pass. Bridges async ->
        // sync via the current runtime handle; degrades to an empty corpus on
        // a current-thread runtime (tests) to avoid a runtime-within-runtime
        // panic.
        let mem_for_load = memory.clone();
        let load_bullets: LoadBulletsFn = Box::new(move || {
            let handle = tokio::runtime::Handle::current();
            if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::CurrentThread {
                return Vec::<BulletMetadata>::new();
            }
            let mem = mem_for_load.clone();
            tokio::task::block_in_place(|| {
                handle.block_on(mem.get_all(None, None, None, None))
            })
            .unwrap_or_default()
        });

        let orchestrator = Arc::new(IdleOrchestrator::new(
            config.consolidate.clone(),
            config.curator.clone(),
            adapter,
            load_bullets,
        ));
        Self {
            sessions: Arc::new(RwLock::new(HashMap::new())),
            idle_timeout: Duration::from_secs(config.idle_timeout_secs),
            last_activity: Arc::new(RwLock::new(Instant::now())),
            shutdown_signal: Arc::new(Notify::new()),
            config,
            orchestrator,
            memory,
            conn_limit: Arc::new(Semaphore::new(MAX_CONCURRENT_CONNECTIONS)),
        }
    }

    /// Load the configured `MemorusConfig` (or default) and fold its
    /// authoritative sections into the `DaemonConfig` so the orchestrator's
    /// consolidate + curator settings come from the config file when one is
    /// provided. Factored out of `start` so it is unit-testable without binding
    /// a socket.
    ///
    /// When `memorus_config_path` is set the file is authoritative for
    /// `consolidate`, `curator` (bridged from `[ace.curator]`), and the IPC
    /// `socket_path` (`[daemon] ipc_path`). On the no-config path the struct
    /// defaults apply unchanged.
    pub fn resolve_daemon_config(
        mut config: DaemonConfig,
    ) -> Result<(DaemonConfig, memorus_core::config::MemorusConfig)> {
        let memorus_config = match &config.memorus_config_path {
            Some(path) => memorus_core::config::MemorusConfig::from_file(path).map_err(|e| {
                DaemonError::NotAvailable(format!(
                    "failed to load config '{}': {e}",
                    path.display()
                ))
            })?,
            None => memorus_core::config::MemorusConfig::default(),
        };
        if config.memorus_config_path.is_some() {
            config.consolidate = memorus_config.ace.consolidate.clone();
            config.curator = (&memorus_config.ace.curator).into();
            config.socket_path = memorus_config.daemon.ipc_path.clone();
        }
        Ok((config, memorus_config))
    }

    /// Start the daemon server: write PID, bind IPC, spawn watchdog, accept loop.
    pub async fn start(config: DaemonConfig) -> Result<()> {
        // 1. Check if already running
        if Self::is_running(&config.pid_path)? {
            let pid_str =
                std::fs::read_to_string(&config.pid_path).unwrap_or_else(|_| "?".to_string());
            let pid: u32 = pid_str.trim().parse().unwrap_or(0);
            return Err(DaemonError::AlreadyRunning { pid });
        }

        // 2. Write PID file
        Self::write_pid(&config.pid_path)?;

        // Resolve the full config: the config file (when provided) is
        // authoritative for the consolidate + curator settings and the IPC
        // socket path. Build the shared memory engine from it so the daemon
        // consolidates over — and durably persists to — a real store.
        let (config, memorus_config) = Self::resolve_daemon_config(config)?;
        let memory = crate::memory_factory::build_memory_from_config(memorus_config)
            .await
            .map_err(|e| DaemonError::NotAvailable(format!("memory init failed: {e}")))?;
        let server = DaemonServer::with_memory(config, Arc::new(memory));

        // 3. Bind IPC listener
        let listener = IpcListener::bind(&server.config.socket_path).await?;
        info!("Daemon started, listening on {}", listener.address());

        // 4. Spawn idle watchdog
        let watchdog = server.spawn_idle_watchdog();

        // 4b. Spawn IdleOrchestrator (STORY-R094)
        let orch_handle = server.spawn_orchestrator();

        // 5. Accept loop (runs until shutdown)
        let accept_result = server.accept_loop(&listener).await;

        // 6. Cleanup
        watchdog.abort();
        server.orchestrator.stop_signal().notify_one();
        orch_handle.abort();
        Self::remove_pid(&server.config.pid_path)?;
        info!("Daemon stopped");

        match accept_result {
            Ok(()) | Err(DaemonError::ShutdownRequested) => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Main accept loop: accept connections and spawn handlers.
    async fn accept_loop(&self, listener: &IpcListener) -> Result<()> {
        loop {
            tokio::select! {
                accept_result = listener.accept() => {
                    match accept_result {
                        Ok(stream) => {
                            // Acquire a connection permit before spawning a
                            // handler. If the cap is reached the connection is
                            // rejected (dropped) rather than spawning an
                            // unbounded number of tasks.
                            let permit = match self.conn_limit.clone().try_acquire_owned() {
                                Ok(p) => p,
                                Err(_) => {
                                    warn!(
                                        "Connection cap ({MAX_CONCURRENT_CONNECTIONS}) reached, \
                                         rejecting new connection"
                                    );
                                    // `stream` is dropped here, closing the socket.
                                    continue;
                                }
                            };
                            let sessions = self.sessions.clone();
                            let last_activity = self.last_activity.clone();
                            let shutdown_signal = self.shutdown_signal.clone();
                            let orchestrator = self.orchestrator.clone();
                            tokio::spawn(async move {
                                // Hold the permit for the connection lifetime.
                                let _permit = permit;
                                let handler = ConnectionHandler {
                                    sessions,
                                    last_activity,
                                    shutdown_signal,
                                    orchestrator,
                                };
                                if let Err(e) = handler.handle(stream).await {
                                    match e {
                                        DaemonError::ConnectionClosed => {
                                            debug!("Client disconnected");
                                        }
                                        _ => {
                                            error!("Connection handler error: {e}");
                                        }
                                    }
                                }
                            });
                        }
                        Err(e) => {
                            error!("Accept error: {e}");
                        }
                    }
                }
                _ = self.shutdown_signal.notified() => {
                    info!("Shutdown signal received, stopping accept loop");
                    return Err(DaemonError::ShutdownRequested);
                }
            }
        }
    }

    /// Check if a daemon is already running by reading the PID file.
    pub fn is_running(pid_path: &Path) -> Result<bool> {
        if !pid_path.exists() {
            return Ok(false);
        }

        let pid_str = match std::fs::read_to_string(pid_path) {
            Ok(s) => s,
            Err(_) => {
                // Cannot read PID file, treat as not running
                return Ok(false);
            }
        };

        let pid: u32 = match pid_str.trim().parse() {
            Ok(p) => p,
            Err(_) => {
                // Invalid PID, remove stale file
                warn!("Invalid PID file content, removing stale file");
                let _ = std::fs::remove_file(pid_path);
                return Ok(false);
            }
        };

        if is_process_alive(pid) {
            Ok(true)
        } else {
            // Stale PID file, process is dead
            info!("Stale PID file detected (pid={pid}), removing");
            let _ = std::fs::remove_file(pid_path);
            Ok(false)
        }
    }

    /// Write the current process PID to the PID file.
    pub fn write_pid(pid_path: &Path) -> Result<()> {
        if let Some(parent) = pid_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let pid = std::process::id();
        std::fs::write(pid_path, pid.to_string())?;
        debug!("PID file written: {} (pid={})", pid_path.display(), pid);
        Ok(())
    }

    /// Remove the PID file.
    pub fn remove_pid(pid_path: &Path) -> Result<()> {
        if pid_path.exists() {
            std::fs::remove_file(pid_path)?;
            debug!("PID file removed: {}", pid_path.display());
        }
        Ok(())
    }

    /// Spawn the IdleOrchestrator task (STORY-R094).
    fn spawn_orchestrator(&self) -> JoinHandle<()> {
        let orch = self.orchestrator.clone();
        let sessions = self.sessions.clone();
        let empty_fn: memorus_ace::curator::orchestrator::SessionsEmptyFn =
            Arc::new(move || {
                let sessions = sessions.clone();
                Box::pin(async move { sessions.read().await.is_empty() })
            });
        tokio::spawn(async move {
            orch.run_forever(empty_fn).await;
        })
    }

    /// Force-run consolidate via the orchestrator (used by the RPC).
    pub async fn run_consolidate_now(&self) -> Option<ExecutionReport> {
        self.orchestrator.run_once(true).await
    }

    /// Read-only access to the orchestrator (useful for tests).
    pub fn orchestrator(&self) -> Arc<IdleOrchestrator<AsyncMemoryAdapter>> {
        self.orchestrator.clone()
    }

    /// Read-only access to the shared memory engine (useful for tests).
    pub fn memory(&self) -> Arc<AsyncMemory> {
        self.memory.clone()
    }

    /// Spawn an idle watchdog task that shuts down the daemon when no sessions
    /// are active and the last activity is older than the idle timeout.
    fn spawn_idle_watchdog(&self) -> JoinHandle<()> {
        let sessions = self.sessions.clone();
        let last_activity = self.last_activity.clone();
        let timeout = self.idle_timeout;
        let shutdown = self.shutdown_signal.clone();

        tokio::spawn(async move {
            let check_interval = Duration::from_secs(30);
            loop {
                tokio::time::sleep(check_interval).await;

                let sess = sessions.read().await;
                let last = *last_activity.read().await;

                if sess.is_empty() && last.elapsed() > timeout {
                    info!(
                        "Daemon idle for {:?} with no sessions, initiating shutdown",
                        last.elapsed()
                    );
                    shutdown.notify_one();
                    return;
                }
            }
        })
    }

    /// Update the last activity timestamp.
    async fn touch_activity(last_activity: &RwLock<Instant>) {
        let mut la = last_activity.write().await;
        *la = Instant::now();
    }

    /// Handle a single RPC request and produce a response.
    pub async fn handle_request(
        sessions: &RwLock<HashMap<String, SessionInfo>>,
        last_activity: &RwLock<Instant>,
        shutdown_signal: &Notify,
        req: &RpcRequest,
    ) -> RpcResponse {
        Self::handle_request_with_orchestrator(
            sessions,
            last_activity,
            shutdown_signal,
            None,
            req,
        )
        .await
    }

    /// Variant with an optional orchestrator reference so
    /// `consolidate_now` requests can be routed.
    pub async fn handle_request_with_orchestrator(
        sessions: &RwLock<HashMap<String, SessionInfo>>,
        last_activity: &RwLock<Instant>,
        shutdown_signal: &Notify,
        orchestrator: Option<&Arc<IdleOrchestrator<AsyncMemoryAdapter>>>,
        req: &RpcRequest,
    ) -> RpcResponse {
        Self::touch_activity(last_activity).await;
        if let Some(orch) = orchestrator {
            orch.touch().await;
        }

        match req.resolve_method() {
            Some(RpcMethod::Ping) => RpcResponse::ok(req.id, serde_json::json!("pong")),

            Some(RpcMethod::Recall) => {
                // The daemon RPC surface does not (yet) carry a memory engine
                // handle into per-request dispatch, so recall cannot run the
                // real search pipeline here. Returning an empty result set would
                // be a silent no-op that masks the missing capability, so we
                // fail explicitly instead.
                RpcResponse::error(
                    req.id,
                    protocol::INTERNAL_ERROR,
                    "recall is not available over the daemon RPC surface; \
                     use the REST/MCP entrypoint or the in-process engine",
                )
            }

            Some(RpcMethod::Curate) => {
                // Curation runs through the IdleOrchestrator's consolidate pass
                // (see `consolidate_now`); there is no separate per-request
                // curate pipeline wired here. Fail explicitly rather than
                // returning an empty candidate list that hides the gap.
                RpcResponse::error(
                    req.id,
                    protocol::INTERNAL_ERROR,
                    "curate is not available over the daemon RPC surface; \
                     use consolidate_now to run the curator",
                )
            }

            Some(RpcMethod::SessionRegister) => {
                let session_id = req.params.get("session_id").and_then(|v| v.as_str());
                match session_id {
                    Some(id) => {
                        let mut sess = sessions.write().await;
                        sess.insert(
                            id.to_string(),
                            SessionInfo {
                                registered_at: Utc::now(),
                            },
                        );
                        info!("Session registered: {id} (total: {})", sess.len());
                        RpcResponse::ok(req.id, serde_json::json!("ok"))
                    }
                    None => RpcResponse::error(
                        req.id,
                        protocol::INVALID_REQUEST,
                        "Missing session_id parameter",
                    ),
                }
            }

            Some(RpcMethod::SessionUnregister) => {
                let session_id = req.params.get("session_id").and_then(|v| v.as_str());
                match session_id {
                    Some(id) => {
                        let mut sess = sessions.write().await;
                        sess.remove(id);
                        info!("Session unregistered: {id} (remaining: {})", sess.len());
                        RpcResponse::ok(req.id, serde_json::json!("ok"))
                    }
                    None => RpcResponse::error(
                        req.id,
                        protocol::INVALID_REQUEST,
                        "Missing session_id parameter",
                    ),
                }
            }

            Some(RpcMethod::ConsolidateNow) => match orchestrator {
                Some(orch) => match orch.run_once(true).await {
                    Some(report) => RpcResponse::ok(
                        req.id,
                        serde_json::json!({
                            "merged_groups": report.merged_groups,
                            "merged_bullets_total": report.merged_bullets_total,
                            "soft_deleted": report.soft_deleted,
                            "auto_supersede": report.auto_supersede,
                            "queued_for_review": report.queued_for_review,
                            "marked_conflict": report.marked_conflict,
                            "duration_seconds": report.duration_seconds,
                            "errors": report.errors,
                        }),
                    ),
                    None => RpcResponse::error(
                        req.id,
                        protocol::INTERNAL_ERROR,
                        "consolidate did not produce a report",
                    ),
                },
                None => RpcResponse::error(
                    req.id,
                    protocol::INTERNAL_ERROR,
                    "orchestrator unavailable",
                ),
            },

            Some(RpcMethod::Shutdown) => {
                info!("Shutdown requested via RPC");
                shutdown_signal.notify_one();
                RpcResponse::ok(req.id, serde_json::json!("shutting_down"))
            }

            None => RpcResponse::method_not_found(req.id, &req.method),
        }
    }

    /// Get the current session count.
    pub async fn session_count(&self) -> usize {
        self.sessions.read().await.len()
    }
}

/// Handles a single client connection.
struct ConnectionHandler {
    sessions: Arc<RwLock<HashMap<String, SessionInfo>>>,
    last_activity: Arc<RwLock<Instant>>,
    shutdown_signal: Arc<Notify>,
    orchestrator: Arc<IdleOrchestrator<AsyncMemoryAdapter>>,
}

impl ConnectionHandler {
    async fn handle(self, stream: ipc::IpcStream) -> Result<()> {
        let (mut reader, mut writer) = stream.into_split();

        loop {
            // Bound how long we wait for the next request. A client that
            // connects but never sends data is dropped after READ_TIMEOUT
            // instead of stalling the handler task (and its permit) forever.
            let line = match tokio::time::timeout(READ_TIMEOUT, read_line(&mut reader)).await {
                Ok(result) => result?,
                Err(_elapsed) => {
                    // Treat an idle timeout as a benign disconnect: the accept
                    // loop logs ConnectionClosed at debug level, not error.
                    debug!("Connection idle for {READ_TIMEOUT:?}, closing");
                    return Err(DaemonError::ConnectionClosed);
                }
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            let req: RpcRequest = match serde_json::from_str(trimmed) {
                Ok(r) => r,
                Err(e) => {
                    let resp = RpcResponse::error(0, protocol::PARSE_ERROR, e.to_string());
                    let resp_json = serde_json::to_string(&resp)?;
                    write_line(&mut writer, &resp_json).await?;
                    continue;
                }
            };

            let resp = DaemonServer::handle_request_with_orchestrator(
                &self.sessions,
                &self.last_activity,
                &self.shutdown_signal,
                Some(&self.orchestrator),
                &req,
            )
            .await;

            let resp_json = serde_json::to_string(&resp)?;
            write_line(&mut writer, &resp_json).await?;

            // If shutdown was requested, break out of the connection loop
            if req.resolve_method() == Some(RpcMethod::Shutdown) {
                break;
            }
        }

        Ok(())
    }
}

/// Build a default in-memory [`AsyncMemory`] synchronously, regardless of the
/// caller's runtime flavor. `DaemonServer::new` is invoked from current-thread
/// test runtimes where `block_on`/`block_in_place` would panic, so the build
/// runs on a dedicated thread with its own runtime. Used only for the
/// test-friendly default; production goes through `start` -> `with_memory`.
fn futures_block_on_default_memory() -> AsyncMemory {
    std::thread::scope(|s| {
        s.spawn(|| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build default-memory runtime");
            rt.block_on(AsyncMemory::default_async())
                .expect("build default AsyncMemory")
        })
        .join()
        .expect("default-memory thread panicked")
    })
}

/// Check if a process with the given PID is still alive.
#[cfg(unix)]
fn is_process_alive(pid: u32) -> bool {
    // On Unix, sending signal 0 checks if the process exists
    unsafe {
        libc::kill(pid as i32, 0) == 0
    }
}

/// Check if a process with the given PID is still alive.
#[cfg(windows)]
fn is_process_alive(pid: u32) -> bool {
    use std::process::Command;
    // Use tasklist to check if the PID exists
    Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/NH"])
        .output()
        .map(|output| {
            let stdout = String::from_utf8_lossy(&output.stdout);
            stdout.contains(&pid.to_string())
        })
        .unwrap_or(false)
}

/// Check if a process with the given PID is still alive (fallback).
#[cfg(not(any(unix, windows)))]
fn is_process_alive(_pid: u32) -> bool {
    // Cannot check on this platform, assume alive
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_daemon_config_default() {
        let cfg = DaemonConfig::default();
        assert_eq!(cfg.idle_timeout_secs, 300);
        assert!(cfg.pid_path.to_string_lossy().contains("daemon.pid"));
        assert!(cfg.socket_path.contains("daemon.sock"));
        // The bridged ace default flows in (dedup 0.9, not the old 0.8).
        assert!((cfg.curator.dedup_threshold - 0.9).abs() < 1e-6);
    }

    #[test]
    fn test_resolve_daemon_config_folds_curator_from_file() {
        use std::io::Write;
        let toml_content = r#"
[ace.curator]
dedup_threshold = 0.95

[ace.retrieval]
semantic_weight = 0.25
recency_weight = 0.25
frequency_weight = 0.25
decay_weight = 0.25

[daemon]
ipc_path = "/tmp/custom-daemon.sock"
"#;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("daemon-config.toml");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(toml_content.as_bytes()).unwrap();

        let base = DaemonConfig {
            memorus_config_path: Some(path),
            ..DaemonConfig::default()
        };
        let (resolved, _memorus) =
            DaemonServer::resolve_daemon_config(base).expect("resolve");
        // The [ace.curator] dedup_threshold reaches the daemon's curator config.
        assert!((resolved.curator.dedup_threshold - 0.95).abs() < 1e-6);
        // The [daemon] ipc_path overrides the socket path.
        assert_eq!(resolved.socket_path, "/tmp/custom-daemon.sock");
    }

    #[test]
    fn test_resolve_daemon_config_no_file_keeps_defaults() {
        let base = DaemonConfig::default();
        let (resolved, _memorus) =
            DaemonServer::resolve_daemon_config(base.clone()).expect("resolve");
        // No config file: struct defaults survive unchanged.
        assert!((resolved.curator.dedup_threshold - 0.9).abs() < 1e-6);
        assert_eq!(resolved.socket_path, base.socket_path);
    }

    #[test]
    fn test_pid_file_create_check_cleanup() {
        let dir = tempfile::tempdir().unwrap();
        let pid_path = dir.path().join("test.pid");

        // Initially not running
        assert!(!DaemonServer::is_running(&pid_path).unwrap());

        // Write PID (our own PID, which is alive)
        DaemonServer::write_pid(&pid_path).unwrap();
        assert!(pid_path.exists());

        // Our PID should be detected as running
        assert!(DaemonServer::is_running(&pid_path).unwrap());

        // Remove PID
        DaemonServer::remove_pid(&pid_path).unwrap();
        assert!(!pid_path.exists());
        assert!(!DaemonServer::is_running(&pid_path).unwrap());
    }

    #[test]
    fn test_stale_pid_detection() {
        let dir = tempfile::tempdir().unwrap();
        let pid_path = dir.path().join("stale.pid");

        // Write a PID that almost certainly doesn't exist (very high number)
        std::fs::write(&pid_path, "4294967290").unwrap();

        // Should detect as not running and remove the stale file
        assert!(!DaemonServer::is_running(&pid_path).unwrap());
        assert!(!pid_path.exists());
    }

    #[test]
    fn test_invalid_pid_file() {
        let dir = tempfile::tempdir().unwrap();
        let pid_path = dir.path().join("bad.pid");

        // Write garbage
        std::fs::write(&pid_path, "not-a-number").unwrap();

        // Should detect as not running and remove the bad file
        assert!(!DaemonServer::is_running(&pid_path).unwrap());
        assert!(!pid_path.exists());
    }

    #[tokio::test]
    async fn test_session_register_unregister() {
        let server = DaemonServer::new(DaemonConfig::default());

        // Register a session
        let req =
            RpcRequest::new(1, "session_register", serde_json::json!({"session_id": "s1"}));
        let resp = DaemonServer::handle_request(
            &server.sessions,
            &server.last_activity,
            &server.shutdown_signal,
            &req,
        )
        .await;
        assert!(resp.is_ok());
        assert_eq!(server.session_count().await, 1);

        // Register another
        let req =
            RpcRequest::new(2, "session_register", serde_json::json!({"session_id": "s2"}));
        let resp = DaemonServer::handle_request(
            &server.sessions,
            &server.last_activity,
            &server.shutdown_signal,
            &req,
        )
        .await;
        assert!(resp.is_ok());
        assert_eq!(server.session_count().await, 2);

        // Unregister one
        let req = RpcRequest::new(
            3,
            "session_unregister",
            serde_json::json!({"session_id": "s1"}),
        );
        let resp = DaemonServer::handle_request(
            &server.sessions,
            &server.last_activity,
            &server.shutdown_signal,
            &req,
        )
        .await;
        assert!(resp.is_ok());
        assert_eq!(server.session_count().await, 1);

        // Unregister the other
        let req = RpcRequest::new(
            4,
            "session_unregister",
            serde_json::json!({"session_id": "s2"}),
        );
        let resp = DaemonServer::handle_request(
            &server.sessions,
            &server.last_activity,
            &server.shutdown_signal,
            &req,
        )
        .await;
        assert!(resp.is_ok());
        assert_eq!(server.session_count().await, 0);
    }

    #[tokio::test]
    async fn test_session_register_missing_id() {
        let server = DaemonServer::new(DaemonConfig::default());

        let req = RpcRequest::new(1, "session_register", serde_json::json!({}));
        let resp = DaemonServer::handle_request(
            &server.sessions,
            &server.last_activity,
            &server.shutdown_signal,
            &req,
        )
        .await;
        assert!(!resp.is_ok());
        assert_eq!(
            resp.error.as_ref().unwrap().code,
            protocol::INVALID_REQUEST
        );
    }

    #[tokio::test]
    async fn test_handle_ping() {
        let server = DaemonServer::new(DaemonConfig::default());

        let req = RpcRequest::new(1, "ping", serde_json::Value::Null);
        let resp = DaemonServer::handle_request(
            &server.sessions,
            &server.last_activity,
            &server.shutdown_signal,
            &req,
        )
        .await;
        assert!(resp.is_ok());
        assert_eq!(resp.result.unwrap(), serde_json::json!("pong"));
    }

    #[tokio::test]
    async fn test_handle_recall_returns_explicit_error() {
        // Recall is not wired into the daemon RPC dispatch; it must fail
        // explicitly rather than silently returning an empty result set.
        let server = DaemonServer::new(DaemonConfig::default());

        let req = RpcRequest::new(
            1,
            "recall",
            serde_json::json!({"query": "test", "top_k": 5}),
        );
        let resp = DaemonServer::handle_request(
            &server.sessions,
            &server.last_activity,
            &server.shutdown_signal,
            &req,
        )
        .await;
        assert!(!resp.is_ok());
        assert_eq!(
            resp.error.as_ref().unwrap().code,
            protocol::INTERNAL_ERROR
        );
    }

    #[tokio::test]
    async fn test_handle_curate_returns_explicit_error() {
        // Curate has no per-request pipeline here (consolidate_now runs the
        // curator); it must fail explicitly, not return an empty candidate list.
        let server = DaemonServer::new(DaemonConfig::default());

        let req = RpcRequest::new(1, "curate", serde_json::json!({}));
        let resp = DaemonServer::handle_request(
            &server.sessions,
            &server.last_activity,
            &server.shutdown_signal,
            &req,
        )
        .await;
        assert!(!resp.is_ok());
        assert_eq!(
            resp.error.as_ref().unwrap().code,
            protocol::INTERNAL_ERROR
        );
    }

    #[tokio::test]
    async fn test_handle_shutdown() {
        let server = DaemonServer::new(DaemonConfig::default());

        let req = RpcRequest::new(99, "shutdown", serde_json::Value::Null);
        let resp = DaemonServer::handle_request(
            &server.sessions,
            &server.last_activity,
            &server.shutdown_signal,
            &req,
        )
        .await;
        assert!(resp.is_ok());
        assert_eq!(resp.result.unwrap(), serde_json::json!("shutting_down"));
    }

    #[tokio::test]
    async fn test_handle_unknown_method() {
        let server = DaemonServer::new(DaemonConfig::default());

        let req = RpcRequest::new(1, "nonexistent", serde_json::Value::Null);
        let resp = DaemonServer::handle_request(
            &server.sessions,
            &server.last_activity,
            &server.shutdown_signal,
            &req,
        )
        .await;
        assert!(!resp.is_ok());
        assert_eq!(
            resp.error.as_ref().unwrap().code,
            protocol::METHOD_NOT_FOUND
        );
    }

    #[tokio::test]
    async fn test_activity_updates_on_request() {
        let server = DaemonServer::new(DaemonConfig {
            idle_timeout_secs: 1,
            ..DaemonConfig::default()
        });

        // Record initial time
        let before = *server.last_activity.read().await;

        // Small delay to ensure time difference
        tokio::time::sleep(Duration::from_millis(10)).await;

        // Make a request
        let req = RpcRequest::new(1, "ping", serde_json::Value::Null);
        let _ = DaemonServer::handle_request(
            &server.sessions,
            &server.last_activity,
            &server.shutdown_signal,
            &req,
        )
        .await;

        let after = *server.last_activity.read().await;
        assert!(after > before);
    }

    #[tokio::test]
    async fn test_duplicate_session_register() {
        let server = DaemonServer::new(DaemonConfig::default());

        // Register same session twice
        let req = RpcRequest::new(
            1,
            "session_register",
            serde_json::json!({"session_id": "dup"}),
        );
        let _ = DaemonServer::handle_request(
            &server.sessions,
            &server.last_activity,
            &server.shutdown_signal,
            &req,
        )
        .await;

        let req = RpcRequest::new(
            2,
            "session_register",
            serde_json::json!({"session_id": "dup"}),
        );
        let _ = DaemonServer::handle_request(
            &server.sessions,
            &server.last_activity,
            &server.shutdown_signal,
            &req,
        )
        .await;

        // Should still be 1 session (replaced)
        assert_eq!(server.session_count().await, 1);
    }

    #[tokio::test]
    async fn test_unregister_nonexistent_session() {
        let server = DaemonServer::new(DaemonConfig::default());

        let req = RpcRequest::new(
            1,
            "session_unregister",
            serde_json::json!({"session_id": "ghost"}),
        );
        let resp = DaemonServer::handle_request(
            &server.sessions,
            &server.last_activity,
            &server.shutdown_signal,
            &req,
        )
        .await;
        // Should succeed even if session doesn't exist
        assert!(resp.is_ok());
        assert_eq!(server.session_count().await, 0);
    }
}
