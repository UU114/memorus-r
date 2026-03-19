/**
 * memorus-r: High-performance AI memory engine powered by Rust.
 *
 * TypeScript type definitions for the napi-rs Node.js bindings.
 */

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/** Configuration object for creating a Memory instance. */
export interface MemoryConfig {
  /** Path to a TOML configuration file. If omitted, uses in-memory defaults. */
  configPath?: string;
}

// ---------------------------------------------------------------------------
// Add options & result
// ---------------------------------------------------------------------------

/** Options for the `Memory.add()` method. */
export interface AddOptions {
  /** User identifier for scoping memories. */
  userId?: string;
  /** Agent identifier for scoping memories. */
  agentId?: string;
  /** Run/session identifier for scoping memories. */
  runId?: string;
  /** Arbitrary key-value metadata to attach to the memory. */
  metadata?: Record<string, unknown>;
  /** Whether to use LLM inference to extract structured memories. */
  infer?: boolean;
}

/** Result returned by `Memory.add()`. */
export interface AddResult {
  /** Array of individual memory operations performed. */
  results: Array<AddResultItem>;
}

/** A single item within an AddResult. */
export interface AddResultItem {
  /** Unique identifier of the memory record. */
  id: string;
  /** The textual content of the memory. */
  memory: string;
  /** The type of mutation: "ADD", "UPDATE", "DELETE", or "NOOP". */
  event: MemoryEvent;
}

/** The kind of mutation that occurred on a memory record. */
export type MemoryEvent = "ADD" | "UPDATE" | "DELETE" | "NOOP";

// ---------------------------------------------------------------------------
// Search options & result
// ---------------------------------------------------------------------------

/** Options for the `Memory.search()` method. */
export interface SearchOptions {
  /** Maximum number of results to return. */
  limit?: number;
  /** Minimum similarity threshold (0.0 - 1.0). */
  threshold?: number;
  /** Filter expression to narrow search results. */
  filters?: FilterExpression;
}

/** A single search hit with relevance score. */
export interface SearchResult {
  /** Unique identifier of the memory record. */
  id: string;
  /** The textual content of the memory. */
  memory: string;
  /** Similarity score (0.0 - 1.0, higher is more relevant). */
  score: number;
  /** Key-value metadata attached to the memory. */
  metadata: Record<string, unknown>;
}

// ---------------------------------------------------------------------------
// Filter expressions
// ---------------------------------------------------------------------------

/**
 * Recursive filter expression supporting logical combinators and field comparisons.
 *
 * Uses serde externally-tagged enum format:
 * - `{ And: [...] }` — all sub-expressions must match.
 * - `{ Or: [...] }` — at least one sub-expression must match.
 * - `{ Not: expr }` — negates the sub-expression.
 * - `{ Comparison: { field, op, value } }` — field-level comparison.
 */
export type FilterExpression =
  | { And: FilterExpression[] }
  | { Or: FilterExpression[] }
  | { Not: FilterExpression }
  | { Comparison: FilterComparison };

/** A single field-level comparison within a FilterExpression. */
export interface FilterComparison {
  /** The field name to compare (e.g. "section", "tags", "metadata.key"). */
  field: string;
  /** The comparison operator. */
  op: CompareOp;
  /** The value to compare against. */
  value: unknown;
}

/**
 * Comparison operators for filter expressions.
 *
 * Serialized as snake_case strings matching the Rust `CompareOp` enum.
 */
export type CompareOp =
  | "eq"
  | "ne"
  | "gt"
  | "gte"
  | "lt"
  | "lte"
  | "in"
  | "nin"
  | "contains"
  | "i_contains";

// ---------------------------------------------------------------------------
// Bullet metadata (full memory record)
// ---------------------------------------------------------------------------

/** Section category for a memory bullet. */
export type Section =
  | "commands"
  | "debugging"
  | "architecture"
  | "workflow"
  | "tools"
  | "patterns"
  | "preferences"
  | "general";

/** Knowledge type classification. */
export type KnowledgeType = "method" | "trick" | "pitfall" | "preference" | "knowledge";

/** Source type indicating how the memory was created. */
export type SourceType = "interaction" | "manual" | "import";

/**
 * Scope of a memory bullet.
 *
 * Uses serde tagged format: `"global"`, `{ project: "name" }`, or `{ team: "name" }`.
 */
export type Scope =
  | "global"
  | { project: string }
  | { team: string };

/** Full metadata for a stored memory bullet. */
export interface BulletMetadata {
  /** UUID string identifier. */
  id: string;
  /** Textual content of the memory. */
  content: string;
  /** MD5 hash of the content. */
  hash: string;
  /** Section category. */
  section: Section;
  /** Knowledge type classification. */
  knowledgeType: KnowledgeType;
  /** Instructivity score (0-255). */
  instructivityScore: number;
  /** Number of times this memory has been recalled. */
  recallCount: number;
  /** ISO 8601 timestamp of last recall, or null if never recalled. */
  lastRecall: string | null;
  /** Decay weight for relevance scoring (0.0 - 1.0). */
  decayWeight: number;
  /** Related tool names. */
  relatedTools: string[];
  /** Related file paths. */
  relatedFiles: string[];
  /** Key entities extracted from the content. */
  keyEntities: string[];
  /** Tags for categorization. */
  tags: string[];
  /** Distilled rule derived from the memory, if any. */
  distilledRule: string | null;
  /** How the memory was created. */
  sourceType: SourceType;
  /** Scope of the memory. */
  scope: Scope;
  /** Schema version number. */
  schemaVersion: number;
  /** Tags that are incompatible with this memory. */
  incompatibleTags: string[];
  /** Arbitrary key-value metadata. */
  metadata: Record<string, unknown>;
  /** User identifier, if scoped. */
  userId: string | null;
  /** Agent identifier, if scoped. */
  agentId: string | null;
  /** Run/session identifier, if scoped. */
  runId: string | null;
  /** ISO 8601 creation timestamp. */
  createdAt: string;
  /** ISO 8601 last-updated timestamp. */
  updatedAt: string;
}

// ---------------------------------------------------------------------------
// History
// ---------------------------------------------------------------------------

/** A single entry in a memory's change history. */
export interface HistoryEntry {
  /** Unique identifier of the history entry. */
  id: string;
  /** Identifier of the memory this entry belongs to. */
  memoryId: string;
  /** Previous content before the change, or null for initial creation. */
  oldMemory: string | null;
  /** New content after the change, or null for deletion. */
  newMemory: string | null;
  /** The type of mutation that occurred. */
  event: MemoryEvent;
  /** ISO 8601 timestamp of when the change occurred. */
  createdAt: string;
}

// ---------------------------------------------------------------------------
// Memory class
// ---------------------------------------------------------------------------

/**
 * Main Memory class wrapping the Rust async memory engine.
 *
 * All CRUD methods are async and return Promises.
 */
export class Memory {
  /**
   * Create a new Memory instance.
   *
   * @param config - Optional configuration. Pass `{ configPath: "/path/to/config.toml" }`
   *                 to load from file, or omit for in-memory defaults.
   */
  constructor(config?: MemoryConfig);

  /**
   * Add content to the memory store.
   *
   * The engine extracts and deduplicates memories from the provided content.
   *
   * @param content - The text content to ingest.
   * @param options - Optional parameters for scoping and inference.
   * @returns A promise resolving to the add result with extracted memories.
   */
  add(content: string, options?: AddOptions): Promise<AddResult>;

  /**
   * Perform semantic search across stored memories.
   *
   * @param query - The search query text.
   * @param options - Optional parameters for limiting, thresholding, and filtering results.
   * @returns A promise resolving to an array of matching search results.
   */
  search(query: string, options?: SearchOptions): Promise<SearchResult[]>;

  /**
   * Update the content of an existing memory by ID.
   *
   * @param id - The UUID of the memory to update.
   * @param content - The new content to replace the existing text.
   * @returns A promise that resolves when the update is complete.
   */
  update(id: string, content: string): Promise<void>;

  /**
   * Delete a single memory by ID.
   *
   * @param id - The UUID of the memory to delete.
   * @returns A promise that resolves when the deletion is complete.
   */
  delete(id: string): Promise<void>;

  /**
   * Retrieve a single memory by ID.
   *
   * @param id - The UUID of the memory to retrieve.
   * @returns A promise resolving to the bullet metadata, or null if not found.
   */
  get(id: string): Promise<BulletMetadata | null>;

  /**
   * Retrieve all stored memories.
   *
   * @returns A promise resolving to an array of all bullet metadata records.
   */
  getAll(): Promise<BulletMetadata[]>;

  /**
   * Retrieve the change history for a memory.
   *
   * @param id - The UUID of the memory whose history to retrieve.
   * @returns A promise resolving to an array of history entries.
   */
  history(id: string): Promise<HistoryEntry[]>;

  /**
   * Return the number of stored memories.
   *
   * @returns A promise resolving to the total count of memories.
   */
  count(): Promise<number>;

  /**
   * Reset the entire memory store, removing all records.
   *
   * @returns A promise that resolves when the reset is complete.
   */
  reset(): Promise<void>;
}
