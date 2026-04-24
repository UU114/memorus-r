//! BatchAnalyzer — idle-time batch distillation (STORY-R095).
//!
//! Drains the inbox produced by [`super::router::ReflectorRouter`] into
//! bullets using a two-step LLM pipeline:
//!
//! * **Stage 1 — Analyze** — cluster the batch into themes.
//! * **Stage 2 — Generate** — emit one bullet per theme with
//!   [`SourceRef`]s back to inbox turn IDs.
//!
//! The analyser plugs into [`crate::curator::orchestrator::IdleOrchestrator`]
//! as a new stage executed **before** consolidate. Real LLM traffic is
//! abstracted behind the [`LlmCaller`] trait so tests and benchmarks can
//! inject deterministic fakes.

use std::collections::HashMap;
use std::sync::Arc;

use memorus_core::config::{ReflectorBatchConfig, ReflectorConfig};
use memorus_core::error::Result;
use memorus_core::models::{KnowledgeType, MemoryCategory, Section, SourceRef, SourceType};
use serde::Deserialize;
use tracing::{debug, error, info, warn};

use super::inbox::{Inbox, InboxEntry};
use super::stage4_distill::CandidateBullet;

// ---------------------------------------------------------------------------
// LLM abstraction
// ---------------------------------------------------------------------------

/// Stage sent to the LLM caller — lets fakes branch on Analyze vs Generate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LlmStage {
    Analyze,
    Generate,
}

/// Low-level LLM call. Implementations should return the raw JSON text or
/// an error so BatchAnalyzer can apply retry/fallback policy.
pub trait LlmCaller: Send + Sync {
    fn call(&self, prompt: &str, max_tokens: u32, stage: LlmStage) -> Result<String>;
}

/// LLM caller that always errors — used when batching is enabled but no
/// provider is wired up yet. Ensures the fallback path is always available.
pub struct ErrorLlmCaller;

impl LlmCaller for ErrorLlmCaller {
    fn call(&self, _: &str, _: u32, _: LlmStage) -> Result<String> {
        Err(memorus_core::error::MemoryError::LlmError {
            source: None,
            message: "no LLM provider configured for BatchAnalyzer".into(),
        })
    }
}

// ---------------------------------------------------------------------------
// Prompt templates
// ---------------------------------------------------------------------------

const ANALYZE_SYSTEM: &str = concat!(
    "You are analyzing a batch of conversation turns to extract learnable knowledge.\n",
    "Return a JSON object (no prose, no markdown fences) with this shape:\n",
    "{\"themes\": [{\"id\": \"t1\", \"title\": \"short title\", \"turn_ids\": [\"...\"], \"entities\": [\"...\"], \"tools\": [\"...\"]}]}\n",
    "Group related turns. Only include a theme if it teaches something actionable. If nothing, return {\"themes\": []}.",
);

const GENERATE_SYSTEM: &str = concat!(
    "You are generating reusable knowledge bullets from analysed themes.\n",
    "Each bullet must follow \"When [condition], [action], because [reason].\" Return JSON:\n",
    "{\"bullets\": [{\"theme_id\": \"t1\", \"distilled_rule\": \"...\", \"content\": \"...\", \"section\": \"commands|...\", \"knowledge_type\": \"method|trick|pitfall|preference|knowledge\", \"related_tools\": [\"...\"], \"key_entities\": [\"...\"], \"tags\": [\"...\"], \"turn_ids\": [\"...\"]}]}",
);

const CHARS_PER_TOKEN: f64 = 4.0;

pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    1 + (text.len() as f64 / CHARS_PER_TOKEN) as usize
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
pub struct BatchReport {
    pub batches: usize,
    pub turns_processed: usize,
    pub bullets_produced: usize,
    pub bullets_fallback: usize,
    pub batches_retried: usize,
    pub batches_failed: usize,
    pub analyze_tokens: usize,
    pub generate_tokens: usize,
    pub consumed_ids: Vec<String>,
}

// ---------------------------------------------------------------------------
// Analyzer
// ---------------------------------------------------------------------------

type EmitFn = Arc<dyn Fn(Vec<CandidateBullet>) + Send + Sync>;
type FallbackFn = Arc<dyn Fn(&InboxEntry) -> Vec<CandidateBullet> + Send + Sync>;

pub struct BatchAnalyzer {
    reflector_config: ReflectorConfig,
    batch_cfg: ReflectorBatchConfig,
    inbox: Arc<Inbox>,
    llm: Arc<dyn LlmCaller>,
    emit: Option<EmitFn>,
    fallback: FallbackFn,
}

impl BatchAnalyzer {
    pub fn new(
        reflector_config: ReflectorConfig,
        inbox: Arc<Inbox>,
        llm: Arc<dyn LlmCaller>,
    ) -> Self {
        let batch_cfg = reflector_config.batch.clone();
        Self {
            reflector_config,
            batch_cfg,
            inbox,
            llm,
            emit: None,
            fallback: Arc::new(default_fallback),
        }
    }

    pub fn set_emit_callback<F>(&mut self, cb: F)
    where
        F: Fn(Vec<CandidateBullet>) + Send + Sync + 'static,
    {
        self.emit = Some(Arc::new(cb));
    }

    pub fn set_fallback<F>(&mut self, cb: F)
    where
        F: Fn(&InboxEntry) -> Vec<CandidateBullet> + Send + Sync + 'static,
    {
        self.fallback = Arc::new(cb);
    }

    // -- Triggers ------------------------------------------------------

    pub fn should_run(&self) -> Result<bool> {
        let pending = self.inbox.list_pending()?;
        if pending.is_empty() {
            return Ok(false);
        }
        if pending.len() >= self.batch_cfg.batch_min_turns {
            return Ok(true);
        }
        let age = self.inbox.oldest_pending_age_seconds()?.unwrap_or(0.0);
        Ok(age >= self.batch_cfg.batch_max_age_seconds as f64)
    }

    // -- Main loop -----------------------------------------------------

    pub fn run_once(&self, force: bool) -> Result<BatchReport> {
        self.inbox.recover_crashed()?;

        let mut report = BatchReport::default();
        loop {
            if !force && !self.should_run()? {
                break;
            }
            let pending = self.inbox.list_pending()?;
            if pending.is_empty() {
                break;
            }
            let batches = self.split_into_batches(&pending);
            if batches.is_empty() {
                break;
            }

            let previous_consumed = report.consumed_ids.len();
            for batch in batches {
                self.process_batch(batch, &mut report)?;
            }
            if force {
                break;
            }
            if report.consumed_ids.len() == previous_consumed {
                break;
            }
        }
        Ok(report)
    }

    fn split_into_batches<'a>(
        &self,
        pending: &'a [InboxEntry],
    ) -> Vec<Vec<&'a InboxEntry>> {
        let max_size = self.batch_cfg.max_batch_size;
        let content_budget = (self.batch_cfg.prompt_token_budget as f64 * 0.85) as usize;
        let mut out: Vec<Vec<&'a InboxEntry>> = Vec::new();
        let mut current: Vec<&'a InboxEntry> = Vec::new();
        let mut current_tokens = 0;
        for e in pending {
            let est = estimate_tokens(&render_turn(e));
            if !current.is_empty()
                && (current.len() >= max_size || current_tokens + est > content_budget)
            {
                out.push(std::mem::take(&mut current));
                current_tokens = 0;
            }
            current.push(e);
            current_tokens += est;
        }
        if !current.is_empty() {
            out.push(current);
        }
        out
    }

    fn process_batch(
        &self,
        batch: Vec<&InboxEntry>,
        report: &mut BatchReport,
    ) -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }
        let claimed = self.inbox.claim(batch.len())?;
        let wanted: std::collections::HashSet<&str> =
            batch.iter().map(|e| e.id.as_str()).collect();
        let (active, extras): (Vec<_>, Vec<_>) = claimed
            .into_iter()
            .partition(|c| wanted.contains(c.id.as_str()));
        if !extras.is_empty() {
            let ids: Vec<String> = extras.iter().map(|e| e.id.clone()).collect();
            let _ = self.inbox.requeue(&ids)?;
        }
        if active.is_empty() {
            return Ok(());
        }
        report.batches += 1;
        report.turns_processed += active.len();

        let mut last_err = None;
        for attempt in 1..=self.batch_cfg.max_batch_retries {
            match self.run_two_step(&active) {
                Ok((bullets, a_tok, g_tok)) => {
                    report.analyze_tokens += a_tok;
                    report.generate_tokens += g_tok;
                    report.bullets_produced += bullets.len();
                    let ids: Vec<String> = active.iter().map(|e| e.id.clone()).collect();
                    self.inbox.mark_consumed(&ids)?;
                    report.consumed_ids.extend(ids);
                    info!(
                        "BatchAnalyzer: batch of {} turns -> {} bullets (attempt {})",
                        active.len(),
                        bullets.len(),
                        attempt,
                    );
                    self.emit_bullets(bullets);
                    return Ok(());
                }
                Err(e) => {
                    warn!(
                        "BatchAnalyzer: attempt {}/{} failed: {}",
                        attempt, self.batch_cfg.max_batch_retries, e,
                    );
                    report.batches_retried += 1;
                    last_err = Some(e);
                }
            }
        }

        error!(
            "BatchAnalyzer: batch of {} turns failed after {} attempts ({:?}); falling back",
            active.len(),
            self.batch_cfg.max_batch_retries,
            last_err,
        );
        report.batches_failed += 1;
        let mut fallback_bullets: Vec<CandidateBullet> = Vec::new();
        for e in &active {
            let bs = (self.fallback)(e);
            fallback_bullets.extend(bs);
        }
        report.bullets_fallback += fallback_bullets.len();
        report.bullets_produced += fallback_bullets.len();
        let ids: Vec<String> = active.iter().map(|e| e.id.clone()).collect();
        self.inbox.mark_consumed(&ids)?;
        report.consumed_ids.extend(ids);
        self.emit_bullets(fallback_bullets);
        Ok(())
    }

    fn run_two_step(
        &self,
        batch: &[InboxEntry],
    ) -> Result<(Vec<CandidateBullet>, usize, usize)> {
        // Analyze
        let analyze_user = render_batch(batch);
        let analyze_prompt = format!("{ANALYZE_SYSTEM}\n---\n{analyze_user}");
        let analyze_tokens = estimate_tokens(&analyze_prompt);
        let analyze_raw = self.llm.call(
            &analyze_prompt,
            self.reflector_config.max_content_length as u32,
            LlmStage::Analyze,
        )?;
        let themes = parse_themes(&analyze_raw).unwrap_or_default();
        if themes.is_empty() {
            return Ok((Vec::new(), analyze_tokens, 0));
        }

        // Generate
        let generate_user = render_generate_user(batch, &themes);
        let generate_prompt = format!("{GENERATE_SYSTEM}\n---\n{generate_user}");
        let generate_tokens = estimate_tokens(&generate_prompt);
        let generate_raw = self.llm.call(
            &generate_prompt,
            self.reflector_config.max_content_length as u32,
            LlmStage::Generate,
        )?;
        let raw_bullets = parse_bullets(&generate_raw).unwrap_or_default();
        let entries_by_id: HashMap<&str, &InboxEntry> =
            batch.iter().map(|e| (e.id.as_str(), e)).collect();
        let mut bullets = Vec::with_capacity(raw_bullets.len());
        for rb in raw_bullets {
            if let Some(b) = raw_bullet_to_candidate(rb, &entries_by_id) {
                bullets.push(b);
            }
        }
        Ok((bullets, analyze_tokens, generate_tokens))
    }

    fn emit_bullets(&self, bullets: Vec<CandidateBullet>) {
        if bullets.is_empty() {
            return;
        }
        match &self.emit {
            Some(cb) => cb(bullets),
            None => debug!(
                "BatchAnalyzer: no emit callback; {} bullets dropped",
                bullets.len()
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Prompt rendering
// ---------------------------------------------------------------------------

fn render_turn(e: &InboxEntry) -> String {
    format!(
        "<turn id=\"{}\" conv=\"{}\" offset=\"{}\">\nUSER: {}\nASSISTANT: {}\n</turn>",
        e.id,
        e.conversation_id,
        e.turn_offset,
        e.content,
        e.assistant_message.as_deref().unwrap_or(""),
    )
}

fn render_batch(batch: &[InboxEntry]) -> String {
    batch
        .iter()
        .map(render_turn)
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn render_generate_user(batch: &[InboxEntry], themes: &[ThemeRaw]) -> String {
    let themes_json = serde_json::to_string(&serde_json::json!({"themes": themes})).unwrap_or_default();
    let index: String = batch
        .iter()
        .map(|e| {
            let snippet: String = e
                .content
                .chars()
                .take(160)
                .collect::<String>()
                .replace('\n', " ");
            format!("- {}: {}", e.id, snippet)
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("Themes:\n{themes_json}\n\nTurn index:\n{index}")
}

// ---------------------------------------------------------------------------
// LLM response parsing
// ---------------------------------------------------------------------------

fn strip_fences(raw: &str) -> String {
    let text = raw.trim();
    let trimmed = if let Some(rest) = text.strip_prefix("```") {
        let mut parts = rest.splitn(2, '\n');
        parts.next();
        parts.next().unwrap_or("").to_string()
    } else {
        text.to_string()
    };
    match trimmed.rsplit_once("```") {
        Some((head, _)) => head.trim().to_string(),
        None => trimmed.trim().to_string(),
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct ThemeRaw {
    pub id: Option<String>,
    pub title: Option<String>,
    #[serde(default)]
    pub turn_ids: Vec<String>,
    #[serde(default)]
    pub entities: Vec<String>,
    #[serde(default)]
    pub tools: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ThemesEnvelope {
    themes: Vec<ThemeRaw>,
}

#[derive(Debug, Deserialize)]
struct BulletsEnvelope {
    bullets: Vec<BulletRaw>,
}

#[derive(Debug, Deserialize)]
struct BulletRaw {
    #[serde(default)]
    theme_id: Option<String>,
    #[serde(default)]
    distilled_rule: Option<String>,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    section: Option<String>,
    #[serde(default)]
    knowledge_type: Option<String>,
    #[serde(default)]
    related_tools: Vec<String>,
    #[serde(default)]
    key_entities: Vec<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    turn_ids: Vec<String>,
}

fn parse_themes(raw: &str) -> Option<Vec<ThemeRaw>> {
    let text = strip_fences(raw);
    if text.is_empty() {
        return None;
    }
    serde_json::from_str::<ThemesEnvelope>(&text)
        .ok()
        .map(|e| e.themes)
}

fn parse_bullets(raw: &str) -> Option<Vec<BulletRaw>> {
    let text = strip_fences(raw);
    if text.is_empty() {
        return None;
    }
    serde_json::from_str::<BulletsEnvelope>(&text)
        .ok()
        .map(|e| e.bullets)
}

fn raw_bullet_to_candidate(
    raw: BulletRaw,
    entries_by_id: &HashMap<&str, &InboxEntry>,
) -> Option<CandidateBullet> {
    let content = raw
        .content
        .clone()
        .or_else(|| raw.distilled_rule.clone())
        .unwrap_or_default();
    let content = content.trim().to_string();
    if content.is_empty() {
        return None;
    }
    let distilled_rule = raw
        .distilled_rule
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let section = parse_section(raw.section.as_deref());
    let knowledge_type = parse_knowledge_type(raw.knowledge_type.as_deref());

    let mut sources: Vec<SourceRef> = Vec::new();
    for tid in &raw.turn_ids {
        if let Some(entry) = entries_by_id.get(tid.as_str()) {
            sources.push(SourceRef {
                conversation_id: entry.conversation_id.clone(),
                turn_hash: entry.turn_hash.clone(),
                turn_offset: entry.turn_offset,
                timestamp: entry.timestamp,
                role: entry.role.clone(),
            });
        }
    }

    let _ = raw.theme_id; // currently unused; retained for diagnostics

    let mut content_trunc = content.clone();
    if content_trunc.len() > 500 {
        content_trunc.truncate(500);
    }

    Some(CandidateBullet {
        content: content_trunc,
        code_content: None,
        knowledge_type,
        section,
        instructivity_score: 60,
        related_tools: limited(raw.related_tools),
        related_files: Vec::new(),
        key_entities: limited(raw.key_entities),
        tags: limited(raw.tags),
        distilled_rule,
        source_type: SourceType::Interaction,
        metadata: HashMap::new(),
        memory_category: MemoryCategory::default(),
        embedding: None,
        sources,
        // Batch analyzer deals with turn-history aggregates, not
        // per-turn source events — no anchors to produce here.
        anchors: Vec::new(),
    })
}

fn limited(v: Vec<String>) -> Vec<String> {
    v.into_iter().take(10).collect()
}

fn parse_section(s: Option<&str>) -> Section {
    match s.map(|x| x.to_ascii_lowercase()).as_deref() {
        Some("commands") => Section::Commands,
        Some("debugging") => Section::Debugging,
        Some("architecture") => Section::Architecture,
        Some("workflow") => Section::Workflow,
        Some("tools") => Section::Tools,
        Some("patterns") => Section::Patterns,
        Some("preferences") => Section::Preferences,
        _ => Section::General,
    }
}

fn parse_knowledge_type(s: Option<&str>) -> KnowledgeType {
    match s.map(|x| x.to_ascii_lowercase()).as_deref() {
        Some("method") => KnowledgeType::Method,
        Some("trick") => KnowledgeType::Trick,
        Some("pitfall") => KnowledgeType::Pitfall,
        Some("preference") => KnowledgeType::Preference,
        _ => KnowledgeType::Knowledge,
    }
}

fn default_fallback(entry: &InboxEntry) -> Vec<CandidateBullet> {
    // Minimal fallback: emit a single knowledge bullet with the user content.
    let mut content = entry.content.clone();
    if content.len() > 500 {
        content.truncate(500);
    }
    let sr = SourceRef {
        conversation_id: entry.conversation_id.clone(),
        turn_hash: entry.turn_hash.clone(),
        turn_offset: entry.turn_offset,
        timestamp: entry.timestamp,
        role: entry.role.clone(),
    };
    vec![CandidateBullet {
        content,
        code_content: None,
        knowledge_type: KnowledgeType::Knowledge,
        section: Section::General,
        instructivity_score: 50,
        related_tools: Vec::new(),
        related_files: Vec::new(),
        key_entities: Vec::new(),
        tags: Vec::new(),
        distilled_rule: None,
        source_type: SourceType::Interaction,
        metadata: HashMap::new(),
        memory_category: MemoryCategory::default(),
        embedding: None,
        sources: vec![sr],
        // Fallback path — bullet is a raw turn dump; no anchor context.
        anchors: Vec::new(),
    }]
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::inbox::InboxStatus;
    use std::sync::Mutex;
    use tempfile::tempdir;

    struct FakeLlm {
        responses: Mutex<HashMap<LlmStage, Vec<String>>>,
        calls: Mutex<Vec<(LlmStage, String)>>,
    }

    impl FakeLlm {
        fn new() -> Self {
            Self {
                responses: Mutex::new(HashMap::new()),
                calls: Mutex::new(Vec::new()),
            }
        }
        fn queue(&self, stage: LlmStage, response: &str) {
            let mut m = self.responses.lock().unwrap();
            m.entry(stage).or_default().push(response.to_string());
        }
    }

    impl LlmCaller for FakeLlm {
        fn call(&self, prompt: &str, _: u32, stage: LlmStage) -> Result<String> {
            self.calls.lock().unwrap().push((stage, prompt.to_string()));
            let mut m = self.responses.lock().unwrap();
            if let Some(v) = m.get_mut(&stage) {
                if !v.is_empty() {
                    return Ok(v.remove(0));
                }
            }
            Ok(String::new())
        }
    }

    fn seed(dir: &tempfile::TempDir, n: u32) -> Arc<Inbox> {
        let inbox = Arc::new(
            Inbox::new(dir.path().join("inbox.jsonl"), 7 * 24 * 3600).unwrap(),
        );
        for i in 0..n {
            let e = InboxEntry::new(
                "c1",
                i,
                "user",
                format!("user turn {i} about git rebase"),
                format!("answer {i}"),
                false,
                None,
            );
            inbox.append(&e).unwrap();
        }
        inbox
    }

    fn config_batch_on() -> ReflectorConfig {
        let mut cfg = ReflectorConfig::default();
        cfg.batch.batch_enabled = true;
        cfg.batch.batch_min_turns = 1;
        cfg
    }

    #[test]
    fn should_run_respects_min_turns() {
        let dir = tempdir().unwrap();
        let inbox = seed(&dir, 2);
        let mut cfg = config_batch_on();
        cfg.batch.batch_min_turns = 5;
        cfg.batch.batch_max_age_seconds = 10u64.pow(9);
        let analyzer = BatchAnalyzer::new(cfg, inbox.clone(), Arc::new(FakeLlm::new()));
        assert!(!analyzer.should_run().unwrap());
    }

    #[test]
    fn two_step_flow_produces_bullets() {
        let dir = tempdir().unwrap();
        let inbox = seed(&dir, 3);
        let pending_ids: Vec<String> = inbox
            .list_pending()
            .unwrap()
            .iter()
            .map(|e| e.id.clone())
            .collect();

        let fake = Arc::new(FakeLlm::new());
        let analyze_resp = serde_json::json!({
            "themes": [{
                "id": "t1",
                "title": "git rebase",
                "turn_ids": pending_ids,
                "entities": [],
                "tools": ["git"],
            }]
        });
        let generate_resp = serde_json::json!({
            "bullets": [{
                "theme_id": "t1",
                "distilled_rule": "When rebasing, prefer interactive mode.",
                "content": "Git rebase with -i is flexible.",
                "section": "commands",
                "knowledge_type": "method",
                "related_tools": ["git"],
                "key_entities": ["git rebase"],
                "tags": ["git"],
                "turn_ids": pending_ids,
            }]
        });
        fake.queue(LlmStage::Analyze, &analyze_resp.to_string());
        fake.queue(LlmStage::Generate, &generate_resp.to_string());

        let emitted: Arc<Mutex<Vec<CandidateBullet>>> =
            Arc::new(Mutex::new(Vec::new()));
        let emitted_clone = Arc::clone(&emitted);
        let mut analyzer = BatchAnalyzer::new(config_batch_on(), inbox.clone(), fake);
        analyzer.set_emit_callback(move |bs| {
            emitted_clone.lock().unwrap().extend(bs);
        });

        let report = analyzer.run_once(true).unwrap();
        assert_eq!(report.turns_processed, 3);
        assert_eq!(report.bullets_produced, 1);
        assert_eq!(report.bullets_fallback, 0);
        assert_eq!(inbox.list_pending().unwrap().len(), 0);
        let got = emitted.lock().unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].sources.len(), 3);
    }

    #[test]
    fn retry_then_fallback_on_persistent_failure() {
        let dir = tempdir().unwrap();
        let inbox = seed(&dir, 2);

        struct FailingLlm;
        impl LlmCaller for FailingLlm {
            fn call(&self, _: &str, _: u32, _: LlmStage) -> Result<String> {
                Err(memorus_core::error::MemoryError::LlmError {
                    source: None,
                    message: "boom".into(),
                })
            }
        }

        let mut cfg = config_batch_on();
        cfg.batch.max_batch_retries = 2;

        let mut analyzer = BatchAnalyzer::new(cfg, inbox.clone(), Arc::new(FailingLlm));
        let count = Arc::new(Mutex::new(0usize));
        let c2 = Arc::clone(&count);
        analyzer.set_fallback(move |_| {
            *c2.lock().unwrap() += 1;
            Vec::new()
        });
        let report = analyzer.run_once(true).unwrap();
        assert_eq!(report.batches_retried, 2);
        assert_eq!(report.batches_failed, 1);
        assert_eq!(*count.lock().unwrap(), 2);
        assert_eq!(inbox.list_pending().unwrap().len(), 0);
        assert!(inbox
            .list_all()
            .unwrap()
            .iter()
            .all(|e| e.status == InboxStatus::Consumed));
    }

    #[test]
    fn batch_splits_by_max_size() {
        let dir = tempdir().unwrap();
        let inbox = seed(&dir, 7);
        let fake = Arc::new(FakeLlm::new());
        for _ in 0..10 {
            fake.queue(LlmStage::Analyze, r#"{"themes": []}"#);
        }
        let mut cfg = config_batch_on();
        cfg.batch.max_batch_size = 3;
        let analyzer = BatchAnalyzer::new(cfg, inbox.clone(), fake);
        let report = analyzer.run_once(true).unwrap();
        assert_eq!(report.batches, 3);
        assert_eq!(report.turns_processed, 7);
    }

    #[test]
    fn render_helpers_are_callable() {
        let entry = InboxEntry::new("c", 0, "user", "hi", "bye", false, None);
        assert!(render_turn(&entry).contains("USER: hi"));
        let _ = estimate_tokens("abc");
    }
}
