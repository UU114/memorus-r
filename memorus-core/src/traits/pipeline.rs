//! Ingest + Search pipeline traits: ACE component injection seams.
//!
//! `memorus-ace` depends on `memorus-core`, so the core engine cannot call
//! ACE types directly. Following the Verifier precedent (traits/verifier.rs),
//! the engine owns orchestration inside `MemoryCrudEngine` and dispatches to
//! these traits; `memorus-ace` provides the concrete implementations and each
//! surface (bindings, server, CLI) constructs + injects them. Both pipeline
//! slots default to `None`, so ACE-disabled behavior is byte-identical to the
//! pre-pipeline flow.

use async_trait::async_trait;

use crate::error::Result;
use crate::models::{BulletMetadata, Scope};

/// Outcome of running the ingest pipeline (Sanitize -> Reflect -> Curate).
#[derive(Debug, Clone, Default)]
pub struct IngestOutcome {
    /// Fully-formed bullets to persist (scope/anchors/tags already set).
    pub to_add: Vec<BulletMetadata>,
    /// Existing bullets to update with improved candidate content.
    pub to_merge: Vec<MergeInstruction>,
    /// Near-duplicate candidates discarded (count only, for logging).
    pub skipped: usize,
    /// When the reflector found no candidates: SANITIZED raw content to
    /// persist as a single fallback bullet (mirrors the Python `raw_fallback`
    /// branch). `None` when `to_add`/`to_merge` carry the result.
    pub raw_fallback: Option<String>,
}

/// A single merge: replace the content of an existing bullet with the
/// candidate's improved content.
#[derive(Debug, Clone)]
pub struct MergeInstruction {
    pub existing_id: uuid::Uuid,
    pub content: String,
}

/// Sanitize -> Reflector -> Curator ingest hook (P0-3).
///
/// CONTRACT (fail-closed): if `process` returns `Err`, the engine MUST NOT
/// persist anything for this `add()` — a sanitizer failure must never leak raw
/// content (parity with the Python ingest fail-closed boundary).
#[async_trait]
pub trait IngestPipeline: Send + Sync {
    async fn process(
        &self,
        content: &str,
        existing: &[BulletMetadata],
        scope: &Scope,
    ) -> Result<IngestOutcome>;

    /// Run ONLY the sanitize stage and return the cleaned content.
    ///
    /// The direct add path (caller-supplied anchors, or `infer` extraction)
    /// bypasses [`process`](Self::process), so it would otherwise persist raw
    /// content with no PII redaction. This seam lets that path run the same
    /// fail-closed sanitize gate: an `Err` here MUST abort the add before any
    /// persistence, identical to the `process` contract. The default impl is a
    /// pass-through so non-sanitizing pipelines stay opt-in.
    fn sanitize(&self, content: &str) -> Result<String> {
        Ok(content.to_string())
    }
}

/// Options for a single ranking pass through the search pipeline.
#[derive(Debug, Clone, Default)]
pub struct RankOptions {
    pub limit: usize,
    pub min_score: f64,
    /// `None` lets the pipeline impl apply its own configured token budget.
    pub token_budget: Option<usize>,
    pub scope: Option<Scope>,
    /// bullet-UUID(string) -> vector-store similarity, injected as the L4
    /// semantic component (payload-hydrated bullets carry no embedding to
    /// recompute cosine from).
    pub semantic_scores: std::collections::HashMap<String, f64>,
}

/// A bullet ranked by the search pipeline.
#[derive(Debug, Clone)]
pub struct RankedBullet {
    /// Bullet UUID (`BulletMetadata::id`).
    pub id: uuid::Uuid,
    /// Final hybrid score, clamped to `[0, 1]` by the impl.
    pub score: f64,
    pub token_count: usize,
}

/// Snapshot of a recalled bullet's decay state, fed into the reinforcement
/// math (the impl never reads storage itself).
#[derive(Debug, Clone)]
pub struct RecallSnapshot {
    pub id: uuid::Uuid,
    pub recall_count: u32,
    pub decay_weight: f64,
    pub created_at: chrono::DateTime<chrono::Utc>,
}

/// A reinforcement write-back computed by the search pipeline.
#[derive(Debug, Clone)]
pub struct RecallUpdate {
    pub id: uuid::Uuid,
    /// old recall_count + 1.
    pub recall_count: u32,
    /// Recomputed decay weight.
    pub decay_weight: f64,
    pub last_recall: chrono::DateTime<chrono::Utc>,
}

/// Hybrid L1-L4 ranking + token budget + recall reinforcement hook (P0-4/P0-5).
pub trait SearchPipeline: Send + Sync {
    /// Pure ranking over pre-fetched bullets (the Generator is sync by design).
    fn rank(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        candidates: &[BulletMetadata],
        opts: &RankOptions,
    ) -> Vec<RankedBullet>;

    /// Pure reinforcement math (RecallBooster). Returns an empty vec when
    /// recall-boost is disabled in config — that emptiness IS the gate.
    fn reinforce(&self, recalled: &[RecallSnapshot]) -> Vec<RecallUpdate>;
}
