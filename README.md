# memorus-r

> High-performance AI memory engine built in Rust — with ACE Intelligence, 28+ vector backends, and multi-language bindings.

[![CI](https://github.com/memorus/memorus-r/actions/workflows/ci.yml/badge.svg)](https://github.com/memorus/memorus-r/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/memorus-r.svg)](https://crates.io/crates/memorus-r)
[![PyPI](https://img.shields.io/pypi/v/memorus-r.svg)](https://pypi.org/project/memorus-r/)
[![npm](https://img.shields.io/npm/v/memorus-r.svg)](https://www.npmjs.com/package/memorus-r)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## What is memorus-r?

memorus-r is a production-grade **persistent memory layer for AI agents**, built around two core systems: **ACE** (automatic knowledge extraction, semantic deduplication, decay lifecycle, and 4-layer hybrid retrieval) and **Team Memory** (federated, governed knowledge sharing across agents and users).

It lets you add, retrieve, and manage long-term knowledge across conversations — without prompt bloat, without re-summarizing every session, and without locking into a single vector database or LLM provider.

---

## What can it do?

### Store and retrieve conversation-level knowledge
Feed raw conversation messages; memorus-r automatically extracts the meaningful facts, preferences, and patterns. No manual parsing.

```rust
memory.add(
    "I always use dark mode and prefer Rust over Python",
    Some("user-1"), None, None, None, true,
)?;

let results = memory.search("coding preferences", Some(10), None, None, None)?;
// → ["prefers dark mode", "prefers Rust over Python"]
```

### Scope memory across individuals, sessions, agents, and teams
Memory can be scoped to a user, agent, team, or globally shared. Team memory supports federation — multiple agents or users can contribute to a shared knowledge pool with access governance.

### Survive backend migrations
Swap from SQLite to Qdrant to Pinecone without changing application code. All 28+ backends implement the same trait; configuration is a one-line change.

### Deploy anywhere
Single binary CLI, REST API, MCP Server for Claude/LLM toolchains, Python/Node.js/WASM bindings. Zero external dependencies for the default SQLite mode.

---

## The ACE Intelligence Engine

ACE (Adaptive Cognitive Engine) is what separates memorus-r from a simple vector store wrapper. It is a four-component intelligence layer that runs on top of any storage backend.

### Reflector — Automatic Knowledge Extraction

**What it does:** Converts raw conversation turns into structured, concise memory bullets. You don't write memories manually — the Reflector reads messages and distills what's worth keeping.

**How it works — 4-stage pipeline:**

| Stage | Name | Description |
|-------|------|-------------|
| 1 | Detect | Rule-based pattern matching (preferences, facts, corrections, code snippets, decisions) |
| 2 | Score | Instructivity scoring — filters out noise, small talk, and filler content |
| 3 | Privacy | PII/secret scrubbing before any data is stored or sent to an LLM |
| 4 | Distill | Compress candidates into clean, canonical bullet form |

**Three operating modes:**
- `Rules` — fully local, zero LLM calls, deterministic, fast. **This is the
  default**; LLM-based distillation is explicit opt-in.
- `Llm` — LLM-powered extraction for complex or ambiguous content
- `Hybrid` — rules first, LLM fills gaps rules missed

The Reflector is configurable at every stage: score thresholds, max bullet length, code line limits, custom privacy patterns, LLM timeout.

---

### Curator — Semantic Deduplication & Conflict Detection

**What it does:** Before writing a new memory bullet, the Curator compares it against everything already stored. It decides whether to **add** (genuinely new), **merge** (update existing), or **skip** (redundant).

**How it works:**
- Cosine similarity on embeddings (primary)
- Jaccard token overlap (fallback when embeddings are unavailable)
- Configurable `dedup_threshold` (default 0.90) and `skip_threshold` (default 0.95)
- Conflict detection for semantically related but contradictory bullets (e.g., "prefers Python" vs. "prefers Rust")

**Why it matters:** Without a Curator, long-running agents accumulate thousands of near-duplicate memories. The Curator keeps the knowledge base lean and consistent.

---

### Decay — Ebbinghaus Forgetting Curve

**What it does:** Applies a biologically-inspired forgetting model to every memory bullet. Old, unused memories lose weight over time and are eventually archived. Frequently-recalled memories become permanent.

**Parameters (all configurable):**

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `half_life` | 30 days | Weight halves every N days without recall |
| `boost_factor` | 0.1 | Weight multiplier per recall event |
| `protection_days` | 7 days | New bullets stay at full weight for N days |
| `permanent_threshold` | 15 recalls | Recalled this many times → never decays |
| `archive_threshold` | 0.02 | Below this weight → bullet is archived |

**Why it matters:** Without decay, memory grows unboundedly. With decay, the active memory pool stays focused on what's actually relevant to the user's current context — mimicking how human long-term memory prioritizes by recency and frequency.

---

### Generator — 4-Layer Hybrid Retrieval

**What it does:** Runs a multi-strategy search over stored bullets, combining four complementary scoring layers to rank results by relevance.

**The four layers:**

| Layer | Method | Strength |
|-------|--------|----------|
| L1 | Exact keyword match | High precision for known terms |
| L2 | Fuzzy/stem match | Handles typos and word variants |
| L3 | Metadata match | Tag, scope, recency, entity filters |
| L4 | Semantic similarity | Catches meaning, not just words |

**Final score formula:**
```
score = (keyword_weight × (L1+L2+L3)) + (semantic_weight × L4) + recency_boost + decay_weight
```

Additional features:
- **Token budget** — cap total output size for LLM context window management
- **Scope isolation** — restrict search to user/agent/team scope while always including Global
- **Configurable weights** — tune the keyword/semantic balance per use case (default 0.6/0.4)

**Why it matters:** Pure vector search misses exact-match queries. Pure keyword search misses paraphrase. The 4-layer hybrid consistently outperforms either approach alone — especially for short queries or domain-specific terminology.

---

## Behavior notes

A few defaults and behaviors worth knowing before you rely on them:

- **Reflector default is `Rules`** — fully local, no LLM calls. `Hybrid`/`Llm`
  are explicit opt-in (and require an LLM provider to actually distill).
- **`add` runs a fail-closed sanitizer.** Both the ACE path (Sanitize → Reflect
  → Curate) and the direct path (anchored adds / no ingest pipeline) sanitize
  before persistence; a sanitizer error drops the ingest rather than writing raw
  content. On the ACE path the `infer` flag is ignored (the Reflector supersedes
  LLM fact extraction).
- **`search` returns `global` memories alongside the requested scope** (the
  scope filter is a union), normalizes scores to `[0, 1]`, and reinforces recall
  counts on the bullets it returns so frequently used knowledge resists decay.

---

## Advantages over alternatives

| | memorus-r | mem0 (Python) | LangChain Memory | Roll your own |
|---|---|---|---|---|
| Language | Rust (fast, safe) | Python | Python | Any |
| Storage backends | 28+ | ~5 | ~3 | 1 |
| Auto knowledge extraction | ACE Reflector | Basic LLM summary | Manual | Manual |
| Deduplication | ACE Curator (semantic) | None | None | Manual |
| Memory decay | ACE Decay (Ebbinghaus) | None | None | Manual |
| Hybrid retrieval | 4-layer (L1+L2+L3+L4) | Semantic only | Semantic only | Manual |
| Team/federated memory | Yes | No | No | Manual |
| Privacy scrubbing | Built-in (Stage 3) | None | None | Manual |
| Zero-config default | SQLite, no services | Requires API keys | Requires config | — |
| Multi-language | Rust, Python, Node.js, WASM, C FFI | Python only | Python only | — |
| MCP Server | Yes | No | No | — |

---

## Integrating with AI Agents

memorus-r is designed to be the memory layer in an AI agent stack. There are three integration paths depending on your setup.

### The core pattern

Every agent integration follows the same loop:

```
User input
   │
   ▼
search_memory(query) ──► recall relevant context
   │
   ▼
inject into system prompt / context window
   │
   ▼
LLM inference
   │
   ▼
add_memory(conversation) ──► ACE Reflector extracts and stores new knowledge
   │
   ▼
Response to user
```

---

### Option 1: MCP Server — plug into Claude (zero code changes)

Build and start the MCP server (stdio transport):
```bash
cargo build --release -p memorus-server
./target/release/memorus-server mcp
```

Add to your Claude Desktop or Claude Code MCP config:
```json
{
  "mcpServers": {
    "memorus": {
      "command": "/path/to/memorus-server",
      "args": ["mcp"]
    }
  }
}
```

Claude can then call the memory tools as needed — no agent code changes required.

---

### Option 2: REST API — connect any agent framework

Start the REST server:
```bash
./target/release/memorus-server serve --port 8080
```

Wrap it as a tool function in your agent:
```python
import requests

# Store a memory
requests.post("http://localhost:8080/api/v1/memories", json={
    "content": "User prefers dark mode",
    "user_id": "user-1"
})

# Retrieve relevant context before LLM inference
resp = requests.get("http://localhost:8080/api/v1/memories/search", params={
    "query": "UI preferences",
    "user_id": "user-1"
})
memories = resp.json()
```

Works with OpenAI function calling, LangChain tools, LlamaIndex, and any HTTP-capable framework.

---

### Option 3: Python bindings — embed directly in a Python agent

```bash
pip install memorus-r
```

```python
from memorus_r import Memory

memory = Memory()

# Build system prompt with recalled context
def build_system_prompt(user_id: str, query: str) -> str:
    recalled = memory.search(query, user_id=user_id, limit=10)
    context = "\n".join(f"- {r['memory']}" for r in recalled)
    return f"What you know about this user:\n{context}\n\nAnswer based on the above."

# Save new knowledge after each conversation
def save_conversation(messages: list, user_id: str):
    memory.add(messages, user_id=user_id)
    # ACE Reflector automatically extracts facts, deduplicates, and stores
```

---

## Quick Start

### Rust
```rust
use memorus_core::config::MemorusConfig;
use memorus_core::memory::Memory;

let memory = Memory::new(MemorusConfig::default())?;

// Add — Reflector automatically extracts knowledge from the content.
// Signature: add(content, user_id, agent_id, run_id, metadata, infer)
let added = memory.add(
    "I prefer dark mode in all my editors. My team uses Rust for all systems code.",
    Some("user-1"), // user_id
    None,           // agent_id
    None,           // run_id
    None,           // metadata
    true,           // infer — run the ACE pipeline
)?;
for item in &added.results {
    println!("{:?}  {}", item.event, item.memory);
}

// Search — Generator runs 4-layer hybrid retrieval.
// Signature: search(query, limit, filters, threshold, rerank)
let results = memory.search(
    "editor preferences",
    Some(10),  // limit
    None,      // filters (FilterExpression)
    Some(0.3), // threshold
    None,      // rerank
)?;
for r in &results {
    println!("{:.2}  {}", r.score, r.memory);
}
```

### Python
```python
from memorus_r import Memory

memory = Memory()
memory.add([
    {"role": "user", "content": "I prefer dark mode"},
    {"role": "user", "content": "Always use type hints in Python"},
], user_id="user-1")

results = memory.search("coding preferences", user_id="user-1")
for r in results:
    print(f"{r.score:.2f}  {r.memory}")
```

### Node.js
```javascript
const { Memory } = require('memorus-r');

const memory = new Memory();
await memory.add([
  { role: 'user', content: 'I prefer dark mode' }
], 'user-1');

const results = await memory.search('editor preferences', 'user-1');
```

### CLI

The `memorus-r` binary is the local management CLI. (REST and MCP servers
live in the separate `memorus-server` binary — see below.)

```bash
# Learn (add) a memory
memorus-r learn "I prefer dark mode in all editors" --user-id user-1

# Search
memorus-r search "editor preferences" --limit 10 --threshold 0.3

# List stored memories
memorus-r list --limit 20 --sort created

# Forget a memory by ID
memorus-r forget <memory-uuid>

# Run a decay sweep over all memories
memorus-r sweep

# Export the knowledge base
memorus-r export --format json --output backup.json

# Memory Trust (STORY-R105):
memorus-r verify --rehydrate-anchors --dry-run --json
memorus-r verify --stale-only
memorus-r conflicts --type anchor_mismatch
```

---

## Memory Trust

EPIC-R018 ships a verification layer: bullets carry `Anchor` rows pointing
at source-file regions, and `FileSystemVerifier` re-checks them at retrieval
time, returning one of `Verified` / `Stale` / `Unverifiable` /
`NotApplicable`. Three policies (`Flag` / `Demote` / `Drop`) decide how
stale rows reach the prompt.

The `memorus-r verify` CLI backfills anchors on legacy bullets and refreshes
`verified_status` across the store. The full model, configuration table,
migration steps, and LLM prompt patterns are documented in
[`doc/verification.md`](doc/verification.md).

The Python sibling lives at [`../doc/verification.md`](../doc/verification.md);
the JSON report shape and on-disk encoding are byte-identical so the same
store round-trips across languages.

### MCP Server (for Claude and other LLM toolchains)

The MCP and REST servers ship in the separate `memorus-server` binary:
```bash
# MCP Server (stdio transport — for Claude Desktop / Claude Code)
memorus-server mcp

# REST API server
memorus-server serve --port 8080
```

---

## Recommended Setup

### Embedding models

| Model | Dimensions | Size | Best for |
|-------|-----------|------|----------|
| `all-MiniLM-L6-v2` | 384 | ~23 MB | **Default — zero config, fast, good general quality** |
| `BAAI/bge-small-en-v1.5` | 384 | ~33 MB | Slightly better retrieval quality, same speed |
| `BAAI/bge-base-en-v1.5` | 768 | ~110 MB | Higher quality, higher memory use |

All three run **fully local via ONNX or FastEmbed** — no API key, no network after first download. Models are cached to `~/.memorus-r/models/` automatically.

```toml
[embedding]
provider = "fastembed"          # fully local, CPU-only
model = "BAAI/bge-small-en-v1.5"

# Or bring your own .onnx file:
# provider = "onnx"
# model_path = "/path/to/model.onnx"
# embedding_dims = 384
```

### Vector store

| Backend | When to use |
|---------|-------------|
| **SQLite** (default) | Single machine, up to ~100k memories, zero setup |
| **Qdrant** | Production, high query volume, need filtering at scale |
| **LanceDB** | Local but need better performance than SQLite at large scale |
| **PGVector** | Already running PostgreSQL |
| **FAISS** | Batch/offline workloads, no persistence needed |

For most agent projects, **SQLite + FastEmbed is the right starting point** — no services to run, fully offline, and handles millions of records before performance becomes a concern.

To move to Qdrant when ready:
```bash
docker run -p 6334:6334 qdrant/qdrant
```
```toml
[vector_store]
provider = "qdrant"
url = "http://localhost:6334"
```

---

## Configuration

Zero config by default (SQLite, local embeddings). Override in `~/.memorus-r/config.toml`:

```toml
[vector_store]
provider = "qdrant"
url = "http://localhost:6334"

[llm]
provider = "openai"
api_key = "${OPENAI_API_KEY}"
model = "gpt-4o-mini"

[embedding]
provider = "openai"
api_key = "${OPENAI_API_KEY}"
model = "text-embedding-3-small"

[ace.reflector]
mode = "rules"            # "rules" (default) | "llm" | "hybrid"
score_threshold = 30
max_content_len = 500

[ace.decay]
half_life = 30.0
permanent_threshold = 15

[ace.curator]
dedup_threshold = 0.90
skip_threshold = 0.95
```

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                  Language Bindings                   │
│     Python  │  Node.js  │  WASM  │  C FFI  │  CLI  │
├─────────────────────────────────────────────────────┤
│              REST API  │  MCP Server                 │
├─────────────────────────────────────────────────────┤
│                   Core Engine                        │
│                                                      │
│   Memory ◄──────────────────────► ACE Engine        │
│                                   ┌──────────────┐   │
│   .add(messages)  ────────────►   │  Reflector   │   │
│                                   │  (4-stage)   │   │
│                              ┌──► │  Curator     │   │
│                              │    │  (dedup)     │   │
│                              │    │  Decay       │   │
│   .search(query)  ◄──────────┘    │  (lifecycle) │   │
│                                   │  Generator   │   │
│                                   │  (4-layer)   │   │
│                                   └──────────────┘   │
├─────────────────────────────────────────────────────┤
│              Provider Layer (Traits)                 │
│   VectorStore  │  LLM  │  Embedder  │  GraphStore   │
│                │       │  Reranker  │               │
├─────────────────────────────────────────────────────┤
│   28+ Vector  │  17+ LLM  │  12+ Embed  │  4 Graph │
│   5 Reranker                                        │
└─────────────────────────────────────────────────────┘
```

---

## Supported Backends

<details>
<summary>Vector Stores (28+)</summary>

| Backend | Feature Flag | Type |
|---------|-------------|------|
| SQLite | `sqlite` (default) | Local |
| FAISS | `faiss` | Local |
| LanceDB | `lancedb` | Local |
| HNSW | `hnsw` | Local |
| Qdrant | `qdrant` | Self-hosted |
| ChromaDB | `chroma` | Self-hosted |
| Milvus | `milvus` | Self-hosted |
| Weaviate | `weaviate` | Self-hosted |
| PGVector | `pgvector` | Self-hosted |
| Elasticsearch | `elasticsearch` | Self-hosted |
| OpenSearch | `opensearch` | Self-hosted |
| MongoDB | `mongodb` | Self-hosted |
| Redis | `redis` | Self-hosted |
| Cassandra | `cassandra` | Self-hosted |
| Pinecone | `pinecone` | Cloud |
| Supabase | `supabase` | Cloud |
| Azure AI Search | `azure-ai-search` | Cloud |
| Azure MySQL | `azure-mysql` | Cloud |
| Databricks | `databricks` | Cloud |
| Upstash | `upstash` | Cloud |
| Neptune | `neptune` | Cloud |
| Vertex AI | `vertex-ai` | Cloud |
| Baidu | `baidu` | Cloud |
| S3 Vectors | `s3-vectors` | Cloud |
| Neo4j (graph) | `neo4j` | Self-hosted |
| Memgraph (graph) | `memgraph` | Self-hosted |
| Neptune (graph) | `neptune-graph` | Cloud |
| Kuzu (graph) | `kuzu` | Embedded |

</details>

<details>
<summary>LLM Providers (17+)</summary>

OpenAI, Anthropic (Claude), Google Gemini, Azure OpenAI, AWS Bedrock, Ollama, Groq, Mistral, Cohere, Together AI, Fireworks AI, DeepSeek, xAI Grok, Perplexity, HuggingFace Inference, LM Studio, OpenRouter

</details>

<details>
<summary>Embedding Providers (12+)</summary>

OpenAI, Google Gemini, Vertex AI, AWS Bedrock, HuggingFace, FastEmbed, ONNX (fully local), Cohere, Jina, Voyage, Nomic, Mistral

</details>

---

## License

MIT

## Contributing

Contributions welcome. Open an issue first to discuss the change.
