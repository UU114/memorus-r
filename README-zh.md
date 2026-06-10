# memorus-r

> 高性能 AI 记忆引擎，基于 Rust 构建 — 集成 ACE 智能引擎、28+ 向量后端与多语言绑定。

[![CI](https://github.com/memorus/memorus-r/actions/workflows/ci.yml/badge.svg)](https://github.com/memorus/memorus-r/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/memorus-r.svg)](https://crates.io/crates/memorus-r)
[![PyPI](https://img.shields.io/pypi/v/memorus-r.svg)](https://pypi.org/project/memorus-r/)
[![npm](https://img.shields.io/npm/v/memorus-r.svg)](https://www.npmjs.com/package/memorus-r)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## 项目介绍

memorus-r 是一个生产级 **AI Agent 持久化记忆层**，围绕两个核心系统构建：**ACE**（自动知识提取、语义去重、衰减生命周期与 4 层混合检索）和**团队记忆**（跨 Agent 与用户的联邦化、受治理的知识共享）。

它让你能够在对话之间添加、检索和管理长期知识 — 无需膨胀 Prompt，无需每次会话重新总结，也不被任何单一向量数据库或 LLM 提供商绑定。

---

## 能做什么？

### 存储与检索对话级知识
直接输入原始对话消息，memorus-r 自动提取有价值的事实、偏好和规律，无需手动解析。

```rust
memory.add(
    "I always use dark mode and prefer Rust over Python",
    Some("user-1"), None, None, None, true,
)?;

let results = memory.search("coding preferences", Some(10), None, None, None)?;
// → ["prefers dark mode", "prefers Rust over Python"]
```

### 跨个人、会话、Agent 与团队的记忆作用域
记忆可以限定在用户、Agent、团队或全局共享范围内。团队记忆支持联邦化 — 多个 Agent 或用户可向共享知识池贡献内容，并带有访问治理。

### 无缝切换后端
从 SQLite 换到 Qdrant 再换到 Pinecone，无需修改业务代码。28+ 后端均实现同一 Trait，配置仅需一行变更。

### 随处部署
单二进制 CLI、REST API、面向 Claude/LLM 工具链的 MCP Server、Python/Node.js/WASM 绑定。默认 SQLite 模式零外部依赖。

---

## ACE 智能引擎

ACE（Adaptive Cognitive Engine，自适应认知引擎）是 memorus-r 区别于普通向量库封装的核心所在。它是运行在任意存储后端之上的四组件智能层。

### Reflector — 自动知识提取

**作用：** 将原始对话轮次转换为结构化、简洁的记忆条目。无需手动编写记忆 — Reflector 读取消息并提炼值得保留的内容。

**4 阶段流水线：**

| 阶段 | 名称 | 说明 |
|------|------|------|
| 1 | Detect（检测） | 基于规则的模式匹配（偏好、事实、纠正、代码片段、决策） |
| 2 | Score（评分） | 信息量评分 — 过滤噪音、闲聊与无效内容 |
| 3 | Privacy（隐私） | 在存储或发送给 LLM 前清除 PII / 敏感信息 |
| 4 | Distill（提炼） | 将候选内容压缩为简洁、规范的条目形式 |

**三种运行模式：**
- `Rules` — 完全本地，零 LLM 调用，确定性，速度最快。**默认即此模式**；基于
  LLM 的蒸馏需显式开启。
- `Llm` — LLM 驱动，适合复杂或模糊内容
- `Hybrid` — 规则优先，LLM 补充规则遗漏部分

每个阶段均可配置：评分阈值、最大条目长度、代码行数上限、自定义隐私规则、LLM 超时时间。

---

### Curator — 语义去重与冲突检测

**作用：** 在写入新记忆条目之前，Curator 将其与已存储的所有内容进行比较，决定是**添加**（真正新内容）、**合并**（更新已有条目）还是**跳过**（冗余）。

**工作原理：**
- 基于向量嵌入的余弦相似度（主方法）
- Jaccard 词元重叠（嵌入不可用时的回退方案）
- 可配置的 `dedup_threshold`（默认 0.90）和 `skip_threshold`（默认 0.95）
- 对语义相关但相互矛盾的条目进行冲突检测（例如"偏好 Python" vs. "偏好 Rust"）

**为什么重要：** 没有 Curator，长期运行的 Agent 会积累数千条近似重复的记忆。Curator 保持知识库精简且一致。

---

### Decay — Ebbinghaus 遗忘曲线

**作用：** 对每条记忆条目应用受生物学启发的遗忘模型。旧的、未被使用的记忆权重随时间降低并最终归档；频繁被召回的记忆则变为永久记忆。

**参数（均可配置）：**

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `half_life` | 30 天 | 未被召回时，权重每 N 天减半 |
| `boost_factor` | 0.1 | 每次召回事件的权重乘数 |
| `protection_days` | 7 天 | 新条目在 N 天内保持满权重 |
| `permanent_threshold` | 15 次召回 | 召回达到此次数后永不衰减 |
| `archive_threshold` | 0.02 | 权重低于此值时归档 |

**为什么重要：** 没有衰减，记忆无限膨胀。有了衰减，活跃记忆池始终聚焦在真正与当前上下文相关的内容 — 模拟人类长期记忆按时效性和频率进行优先级排序的方式。

---

### Generator — 4 层混合检索

**作用：** 在已存储的条目上执行多策略搜索，融合四个互补的评分层对结果按相关性排序。

**四个检索层：**

| 层级 | 方法 | 优势 |
|------|------|------|
| L1 | 精确关键词匹配 | 对已知术语高精度 |
| L2 | 模糊/词干匹配 | 处理拼写错误和词形变体 |
| L3 | 元数据匹配 | 标签、作用域、时效性、实体过滤 |
| L4 | 语义相似度 | 捕捉含义而非字面词汇 |

**最终评分公式：**
```
score = (keyword_weight × (L1+L2+L3)) + (semantic_weight × L4) + recency_boost + decay_weight
```

附加特性：
- **Token 预算** — 限制总输出大小，用于 LLM 上下文窗口管理
- **作用域隔离** — 将检索限定在用户/Agent/团队范围，同时始终包含全局作用域
- **可配置权重** — 按使用场景调节关键词/语义的权重平衡（默认 0.6/0.4）

**为什么重要：** 纯向量搜索会遗漏精确匹配查询；纯关键词搜索会遗漏语义相似的表达。4 层混合方案持续优于任何单一方法 — 尤其对短查询或领域专有术语。

---

## 行为说明

在依赖以下默认值与行为前，请先了解：

- **Reflector 默认 `Rules`** — 完全本地，零 LLM 调用。`Hybrid`/`Llm` 需显式开启
  （且需配置 LLM 提供方才能真正蒸馏）。
- **`add` 走 fail-closed 净化器。** ACE 路径（Sanitize → Reflect → Curate）与
  直接路径（带锚点的 add / 未挂接 ingest 流水线）都会在落盘前净化；净化器报错
  会丢弃本次写入，绝不落盘原始内容。ACE 路径上 `infer` 标志被忽略（Reflector
  取代 LLM 事实抽取）。
- **`search` 在返回请求 scope 的同时也返回 `global` 记忆**（scope 过滤为二者并
  集），将分数归一到 `[0, 1]`，并对返回的条目递增 recall 计数，使常用知识抵抗
  衰减。

---

## 与同类方案的对比

| | memorus-r | mem0 (Python) | LangChain Memory | 自行实现 |
|---|---|---|---|---|
| 实现语言 | Rust（高性能、内存安全） | Python | Python | 任意 |
| 存储后端数量 | 28+ | ~5 | ~3 | 1 |
| 自动知识提取 | ACE Reflector | 基础 LLM 摘要 | 手动 | 手动 |
| 去重 | ACE Curator（语义级） | 无 | 无 | 手动 |
| 记忆衰减 | ACE Decay（Ebbinghaus） | 无 | 无 | 手动 |
| 混合检索 | 4 层（L1+L2+L3+L4） | 仅语义 | 仅语义 | 手动 |
| 团队/联邦记忆 | 有 | 无 | 无 | 手动 |
| 隐私脱敏 | 内置（第 3 阶段） | 无 | 无 | 手动 |
| 零配置默认 | SQLite，无需外部服务 | 需要 API Key | 需要配置 | — |
| 多语言支持 | Rust、Python、Node.js、WASM、C FFI | 仅 Python | 仅 Python | — |
| MCP Server | 有 | 无 | 无 | — |

---

## 与 AI Agent 集成

memorus-r 设计为 AI agent 技术栈中的记忆层。根据你的技术栈，有三种接入方式。

### 核心工作模式

所有 agent 集成都遵循同一个闭环：

```
用户输入
   │
   ▼
search_memory(query) ──► 召回相关上下文
   │
   ▼
注入 system prompt / 上下文窗口
   │
   ▼
LLM 推理
   │
   ▼
add_memory(conversation) ──► ACE Reflector 提炼新知识并存储
   │
   ▼
输出给用户
```

---

### 方式一：MCP Server — 直接接入 Claude（无需改代码）

编译并启动 MCP Server（stdio 传输）：
```bash
cargo build --release -p memorus-server
./target/release/memorus-server mcp
```

在 Claude Desktop 或 Claude Code 的 MCP 配置中添加：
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

Claude 会按需调用记忆相关工具，**无需修改任何 agent 代码**。

---

### 方式二：REST API — 对接任意 agent 框架

启动 REST Server：
```bash
./target/release/memorus-server serve --port 8080
```

在 agent 中封装为工具函数：
```python
import requests

# 存储记忆
requests.post("http://localhost:8080/api/v1/memories", json={
    "content": "用户偏好暗色主题",
    "user_id": "user-1"
})

# LLM 推理前召回相关上下文
resp = requests.get("http://localhost:8080/api/v1/memories/search", params={
    "query": "界面偏好",
    "user_id": "user-1"
})
memories = resp.json()
```

兼容 OpenAI function calling、LangChain tools、LlamaIndex 及任何支持 HTTP 的框架。

---

### 方式三：Python 绑定 — 直接嵌入 Python agent 项目

```bash
pip install memorus-r
```

```python
from memorus_r import Memory

memory = Memory()

# 在推理前构建含记忆上下文的 system prompt
def build_system_prompt(user_id: str, query: str) -> str:
    recalled = memory.search(query, user_id=user_id, limit=10)
    context = "\n".join(f"- {r['memory']}" for r in recalled)
    return f"关于该用户你已知道：\n{context}\n\n请基于以上记忆回答。"

# 对话结束后保存新知识
def save_conversation(messages: list, user_id: str):
    memory.add(messages, user_id=user_id)
    # ACE Reflector 自动提炼事实、去重并存储
```

---

## 快速上手

### Rust
```rust
use memorus_core::config::MemorusConfig;
use memorus_core::memory::Memory;

let memory = Memory::new(MemorusConfig::default())?;

// 添加 — Reflector 自动从内容中提取知识。
// 签名：add(content, user_id, agent_id, run_id, metadata, infer)
let added = memory.add(
    "I prefer dark mode in all my editors. My team uses Rust for all systems code.",
    Some("user-1"), // user_id
    None,           // agent_id
    None,           // run_id
    None,           // metadata
    true,           // infer — 运行 ACE 流水线
)?;
for item in &added.results {
    println!("{:?}  {}", item.event, item.memory);
}

// 搜索 — Generator 执行 4 层混合检索。
// 签名：search(query, limit, filters, threshold, rerank)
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

`memorus-r` 二进制是本地管理 CLI。（REST 与 MCP Server 位于独立的
`memorus-server` 二进制 — 见下文。）

```bash
# 学习（添加）记忆
memorus-r learn "I prefer dark mode in all editors" --user-id user-1

# 搜索
memorus-r search "editor preferences" --limit 10 --threshold 0.3

# 列出已存储的记忆
memorus-r list --limit 20 --sort created

# 按 ID 遗忘（删除）一条记忆
memorus-r forget <memory-uuid>

# 对所有记忆执行一次衰减扫描
memorus-r sweep

# 导出知识库
memorus-r export --format json --output backup.json
```

### MCP Server（供 Claude 等 LLM 工具链使用）

MCP 与 REST Server 位于独立的 `memorus-server` 二进制：
```bash
# MCP Server（stdio 传输 — 供 Claude Desktop / Claude Code）
memorus-server mcp

# REST API Server
memorus-server serve --port 8080
```

---

## 推荐配置

### 嵌入模型

| 模型 | 维度 | 大小 | 适用场景 |
|------|------|------|----------|
| `all-MiniLM-L6-v2` | 384 | ~23 MB | **默认推荐 — 零配置，速度快，通用质量好** |
| `BAAI/bge-small-en-v1.5` | 384 | ~33 MB | 检索质量略优，速度相当 |
| `BAAI/bge-base-en-v1.5` | 768 | ~110 MB | 更高质量，内存占用更大 |

三者均通过 **ONNX 或 FastEmbed 完全本地运行** — 首次下载后无需 API Key，无需网络。模型自动缓存到 `~/.memorus-r/models/`。

```toml
[embedding]
provider = "fastembed"          # 完全本地，仅需 CPU
model = "BAAI/bge-small-en-v1.5"

# 或使用自己的 .onnx 文件：
# provider = "onnx"
# model_path = "/path/to/model.onnx"
# embedding_dims = 384
```

### 向量数据库

| 后端 | 适用场景 |
|------|----------|
| **SQLite**（默认） | 单机部署，记忆量 10 万条以内，零配置 |
| **Qdrant** | 生产环境，高查询量，需要大规模过滤 |
| **LanceDB** | 本地部署但数据量大，性能优于 SQLite |
| **PGVector** | 已有 PostgreSQL 环境 |
| **FAISS** | 批处理/离线场景，不需要持久化 |

对大多数 agent 项目来说，**SQLite + FastEmbed 是最佳起点** — 无需启动任何服务，完全离线，在性能成为瓶颈之前可支撑百万级记忆条目。

需要升级到 Qdrant 时：
```bash
docker run -p 6334:6334 qdrant/qdrant
```
```toml
[vector_store]
provider = "qdrant"
url = "http://localhost:6334"
```

---

## 配置

默认零配置（SQLite + 本地嵌入）。在 `~/.memorus-r/config.toml` 中覆盖：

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
mode = "rules"            # "rules"（默认）| "llm" | "hybrid"
score_threshold = 30
max_content_len = 500

[ace.decay]
half_life = 30.0
permanent_threshold = 15

[ace.curator]
dedup_threshold = 0.80
skip_threshold = 0.95
```

---

## 架构

```
┌─────────────────────────────────────────────────────┐
│                    语言绑定层                         │
│     Python  │  Node.js  │  WASM  │  C FFI  │  CLI  │
├─────────────────────────────────────────────────────┤
│              REST API  │  MCP Server                 │
├─────────────────────────────────────────────────────┤
│                    核心引擎                           │
│                                                      │
│   Memory ◄──────────────────────► ACE 引擎          │
│                                   ┌──────────────┐   │
│   .add(messages)  ────────────►   │  Reflector   │   │
│                                   │  （4 阶段）   │   │
│                              ┌──► │  Curator     │   │
│                              │    │  （去重）     │   │
│                              │    │  Decay       │   │
│   .search(query)  ◄──────────┘    │  （生命周期） │   │
│                                   │  Generator   │   │
│                                   │  （4 层检索） │   │
│                                   └──────────────┘   │
├─────────────────────────────────────────────────────┤
│               Provider 层（Trait 接口）               │
│   VectorStore  │  LLM  │  Embedder  │  GraphStore   │
│                │       │  Reranker  │               │
├─────────────────────────────────────────────────────┤
│  28+ 向量  │  17+ LLM  │  12+ 嵌入  │  4 图数据库  │
│  5 重排序器                                          │
└─────────────────────────────────────────────────────┘
```

---

## 支持的后端

<details>
<summary>向量存储（28+）</summary>

| 后端 | Feature Flag | 类型 |
|------|-------------|------|
| SQLite | `sqlite`（默认） | 本地 |
| FAISS | `faiss` | 本地 |
| LanceDB | `lancedb` | 本地 |
| HNSW | `hnsw` | 本地 |
| Qdrant | `qdrant` | 自托管 |
| ChromaDB | `chroma` | 自托管 |
| Milvus | `milvus` | 自托管 |
| Weaviate | `weaviate` | 自托管 |
| PGVector | `pgvector` | 自托管 |
| Elasticsearch | `elasticsearch` | 自托管 |
| OpenSearch | `opensearch` | 自托管 |
| MongoDB | `mongodb` | 自托管 |
| Redis | `redis` | 自托管 |
| Cassandra | `cassandra` | 自托管 |
| Pinecone | `pinecone` | 云端 |
| Supabase | `supabase` | 云端 |
| Azure AI Search | `azure-ai-search` | 云端 |
| Azure MySQL | `azure-mysql` | 云端 |
| Databricks | `databricks` | 云端 |
| Upstash | `upstash` | 云端 |
| Neptune | `neptune` | 云端 |
| Vertex AI | `vertex-ai` | 云端 |
| Baidu | `baidu` | 云端 |
| S3 Vectors | `s3-vectors` | 云端 |
| Neo4j（图） | `neo4j` | 自托管 |
| Memgraph（图） | `memgraph` | 自托管 |
| Neptune（图） | `neptune-graph` | 云端 |
| Kuzu（图） | `kuzu` | 嵌入式 |

</details>

<details>
<summary>LLM 提供商（17+）</summary>

OpenAI、Anthropic (Claude)、Google Gemini、Azure OpenAI、AWS Bedrock、Ollama、Groq、Mistral、Cohere、Together AI、Fireworks AI、DeepSeek、xAI Grok、Perplexity、HuggingFace Inference、LM Studio、OpenRouter

</details>

<details>
<summary>嵌入模型提供商（12+）</summary>

OpenAI、Google Gemini、Vertex AI、AWS Bedrock、HuggingFace、FastEmbed、ONNX（完全本地）、Cohere、Jina、Voyage、Nomic、Mistral

</details>

---

## 许可证

MIT

## 贡献

欢迎贡献！请先开 Issue 讨论你想做的改动。
