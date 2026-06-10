# Changelog

All notable changes to the Memorus Rust workspace will be documented in this
file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] — Python/Rust convergence

This batch establishes the Rust core as the single source of truth and converges
the Python shim onto it. The Rust-side changes below are the canonical behavior;
several defaults changed.

### Changed — defaults

- Reflector `mode` defaults to `rules`. This is an intentional, documented
  divergence from the Python-era `hybrid` default: the Rust reflector has no LLM
  provider wired in, so a `hybrid`/`llm` default would not actually enable
  distillation. LLM-based distillation is explicit opt-in.
- Curator dedup threshold (`default_dedup_threshold`) is `0.9`. A higher
  threshold yields fewer false-positive dedup merges.
- `retrieval.scope_boost` is `1.5` (`default_scope_boost`).
- `retrieval.token_budget` is `4096` (`default_token_budget`).
- `ace.enabled` and `daemon.enabled` default to `true`.

### Changed — behavior

- `add` / `add_with_options` runs the ACE path (Sanitize → Reflect → Curate)
  when an ingest pipeline is attached and no anchors were supplied; otherwise it
  takes the direct path. **Both paths run a fail-closed sanitizer**: a sanitizer
  error aborts before any persistence, so raw, unsanitized content can never be
  written. `add_with_anchors` takes the direct path and runs the same sanitizer
  gate — an anchored add with a sanitizer failure is dropped, not persisted raw.
- Hybrid (keyword + semantic) search ranking is wired into the public search
  path; result scores are normalized to `[0, 1]`.
- Project- and team-scoped search returns `global` memories as well: the scope
  filter is a union of the requested scope and `global`.
- Recall reinforcement persists on search: recalled bullets have their recall
  count incremented so frequently used knowledge resists Ebbinghaus decay.
- The raw-fallback add path returns the per-item rows reported by the store, so
  callers can surface the persisted record ids.
- ONNX embeddings are L2-normalized after mean pooling
  (`memorus-providers/src/embedding/onnx.rs`, `mean_pool` + `l2_normalize`),
  matching the Python reference. **Stores created by the older Rust path (which
  did not normalize) should be re-embedded or re-indexed**, otherwise cosine
  ranking will drift because old and new vectors have different magnitudes.

### Changed — configuration

- The canonical config schema is the Rust nested form (e.g. nested `[ace.*]`
  blocks).
- Python-era flat keys load via load-only serde aliases on the Rust side:
  `similarity_threshold` (→ dedup threshold), `half_life_days`,
  `custom_patterns`, `conflict_min_similarity`, `conflict_max_similarity`, and
  related keys. Serialization always emits the canonical names, never the
  aliases.

### Changed — privacy

- The secrets PII layer (`SECRETS_RE`) gained the `token` and `credential`
  keywords, for parity with the Python `password_field` layer. The `oauth_token`
  layer only catches `token` values of length ≥ 20, so short `token=<value>` and
  all `credential=<value>` previously slipped through; the secrets layer now
  redacts them.

### Changed — server

- **Contract change:** the daemon `recall` and `curate` RPC commands no longer
  return a silent empty result. The daemon RPC surface does not carry a memory
  engine handle into per-request dispatch, so these commands now return an
  explicit error instead of an empty result set that would mask the missing
  capability. Use the REST/MCP entrypoint or the in-process engine for recall,
  and `consolidate_now` to run the curator.
- The REST server is fail-closed on CORS configuration: a malformed
  `--cors-origins` entry refuses to start (`exit 2`) instead of silently
  degrading to permissive CORS. Pass `*` explicitly for permissive CORS.
- The MCP server exposes an `import_memories` tool (JSON / JSONL payloads,
  envelope-aware, deduplicated against existing knowledge).
