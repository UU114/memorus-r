/**
 * tsd type tests for memorus-r Node.js bindings.
 *
 * Run with: npx tsd
 * These tests verify compile-time type correctness only — no runtime execution.
 */

import { expectType, expectError } from "tsd";
import {
  Memory,
  MemoryConfig,
  AddOptions,
  AddResult,
  AddResultItem,
  SearchOptions,
  SearchResult,
  BulletMetadata,
  HistoryEntry,
  MemoryEvent,
  FilterExpression,
  FilterComparison,
  CompareOp,
  Section,
  KnowledgeType,
  SourceType,
  Scope,
} from "..";

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

// Default construction (no args)
const mem1 = new Memory();
expectType<Memory>(mem1);

// Construction with config
const mem2 = new Memory({ configPath: "/path/to/config.toml" });
expectType<Memory>(mem2);

// Construction with empty config
const mem3 = new Memory({});
expectType<Memory>(mem3);

// ---------------------------------------------------------------------------
// add()
// ---------------------------------------------------------------------------

async function testAdd() {
  const mem = new Memory();

  // Minimal call
  const result1 = await mem.add("some content");
  expectType<AddResult>(result1);
  expectType<AddResultItem[]>(result1.results);
  expectType<string>(result1.results[0].id);
  expectType<string>(result1.results[0].memory);
  expectType<MemoryEvent>(result1.results[0].event);

  // Full options
  const result2 = await mem.add("content", {
    userId: "user-1",
    agentId: "agent-1",
    runId: "run-1",
    metadata: { key: "value", nested: { a: 1 } },
    infer: true,
  });
  expectType<AddResult>(result2);
}

// ---------------------------------------------------------------------------
// search()
// ---------------------------------------------------------------------------

async function testSearch() {
  const mem = new Memory();

  // Minimal call
  const results1 = await mem.search("query");
  expectType<SearchResult[]>(results1);
  expectType<string>(results1[0].id);
  expectType<string>(results1[0].memory);
  expectType<number>(results1[0].score);
  expectType<Record<string, unknown>>(results1[0].metadata);

  // With limit and threshold
  const results2 = await mem.search("query", { limit: 10, threshold: 0.5 });
  expectType<SearchResult[]>(results2);

  // With filter (Comparison)
  const results3 = await mem.search("query", {
    filters: {
      Comparison: { field: "section", op: "eq", value: "debugging" },
    },
  });
  expectType<SearchResult[]>(results3);

  // With filter (And)
  const results4 = await mem.search("query", {
    filters: {
      And: [
        { Comparison: { field: "tags", op: "contains", value: "rust" } },
        { Comparison: { field: "instructivity_score", op: "gte", value: 80 } },
      ],
    },
  });
  expectType<SearchResult[]>(results4);

  // With filter (Or)
  const results5 = await mem.search("query", {
    filters: {
      Or: [
        { Comparison: { field: "section", op: "eq", value: "commands" } },
        { Comparison: { field: "section", op: "eq", value: "debugging" } },
      ],
    },
  });
  expectType<SearchResult[]>(results5);

  // With filter (Not)
  const results6 = await mem.search("query", {
    filters: {
      Not: {
        Comparison: { field: "user_id", op: "eq", value: null },
      },
    },
  });
  expectType<SearchResult[]>(results6);

  // Nested filters
  const results7 = await mem.search("query", {
    filters: {
      And: [
        {
          Or: [
            { Comparison: { field: "section", op: "eq", value: "debugging" } },
            { Comparison: { field: "section", op: "eq", value: "commands" } },
          ],
        },
        {
          Not: {
            Comparison: { field: "agent_id", op: "eq", value: null },
          },
        },
      ],
    },
  });
  expectType<SearchResult[]>(results7);
}

// ---------------------------------------------------------------------------
// update(), delete()
// ---------------------------------------------------------------------------

async function testUpdateDelete() {
  const mem = new Memory();

  const updateResult = await mem.update("some-id", "new content");
  expectType<void>(updateResult);

  const deleteResult = await mem.delete("some-id");
  expectType<void>(deleteResult);
}

// ---------------------------------------------------------------------------
// get()
// ---------------------------------------------------------------------------

async function testGet() {
  const mem = new Memory();

  const bullet = await mem.get("some-id");
  expectType<BulletMetadata | null>(bullet);

  if (bullet !== null) {
    expectType<string>(bullet.id);
    expectType<string>(bullet.content);
    expectType<string>(bullet.hash);
    expectType<Section>(bullet.section);
    expectType<KnowledgeType>(bullet.knowledgeType);
    expectType<number>(bullet.instructivityScore);
    expectType<number>(bullet.recallCount);
    expectType<string | null>(bullet.lastRecall);
    expectType<number>(bullet.decayWeight);
    expectType<string[]>(bullet.relatedTools);
    expectType<string[]>(bullet.relatedFiles);
    expectType<string[]>(bullet.keyEntities);
    expectType<string[]>(bullet.tags);
    expectType<string | null>(bullet.distilledRule);
    expectType<SourceType>(bullet.sourceType);
    expectType<Scope>(bullet.scope);
    expectType<number>(bullet.schemaVersion);
    expectType<string[]>(bullet.incompatibleTags);
    expectType<Record<string, unknown>>(bullet.metadata);
    expectType<string | null>(bullet.userId);
    expectType<string | null>(bullet.agentId);
    expectType<string | null>(bullet.runId);
    expectType<string>(bullet.createdAt);
    expectType<string>(bullet.updatedAt);
  }
}

// ---------------------------------------------------------------------------
// getAll()
// ---------------------------------------------------------------------------

async function testGetAll() {
  const mem = new Memory();
  const bullets = await mem.getAll();
  expectType<BulletMetadata[]>(bullets);
}

// ---------------------------------------------------------------------------
// history()
// ---------------------------------------------------------------------------

async function testHistory() {
  const mem = new Memory();

  const entries = await mem.history("some-id");
  expectType<HistoryEntry[]>(entries);
  expectType<string>(entries[0].id);
  expectType<string>(entries[0].memoryId);
  expectType<string | null>(entries[0].oldMemory);
  expectType<string | null>(entries[0].newMemory);
  expectType<MemoryEvent>(entries[0].event);
  expectType<string>(entries[0].createdAt);
}

// ---------------------------------------------------------------------------
// count(), reset()
// ---------------------------------------------------------------------------

async function testCountReset() {
  const mem = new Memory();

  const n = await mem.count();
  expectType<number>(n);

  const resetResult = await mem.reset();
  expectType<void>(resetResult);
}

// ---------------------------------------------------------------------------
// CompareOp values
// ---------------------------------------------------------------------------

function testCompareOps() {
  const ops: CompareOp[] = [
    "eq",
    "ne",
    "gt",
    "gte",
    "lt",
    "lte",
    "in",
    "nin",
    "contains",
    "i_contains",
  ];
  expectType<CompareOp[]>(ops);
}

// ---------------------------------------------------------------------------
// FilterExpression type narrowing
// ---------------------------------------------------------------------------

function testFilterTypes() {
  // Valid filter expressions
  const f1: FilterExpression = { And: [] };
  const f2: FilterExpression = { Or: [] };
  const f3: FilterExpression = {
    Not: { Comparison: { field: "x", op: "eq", value: 1 } },
  };
  const f4: FilterExpression = {
    Comparison: { field: "x", op: "eq", value: "test" },
  };

  expectType<FilterExpression>(f1);
  expectType<FilterExpression>(f2);
  expectType<FilterExpression>(f3);
  expectType<FilterExpression>(f4);

  // FilterComparison
  const comp: FilterComparison = { field: "tags", op: "contains", value: "rust" };
  expectType<FilterComparison>(comp);
}

// ---------------------------------------------------------------------------
// Scope variants
// ---------------------------------------------------------------------------

function testScopeTypes() {
  const s1: Scope = "global";
  const s2: Scope = { project: "my-project" };
  const s3: Scope = { team: "my-team" };

  expectType<Scope>(s1);
  expectType<Scope>(s2);
  expectType<Scope>(s3);
}
