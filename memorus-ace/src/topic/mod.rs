//! TopicPage aggregation layer (STORY-R097).
//!
//! Mirrors the Python `memorus/core/engines/topic` package. Adds a layer
//! above bullets:
//!
//! 1. cluster related bullets using the R096 edge graph + Louvain,
//! 2. summarise each cluster into a narrative `TopicPage`,
//! 3. expose pages as a first-class retrieval target.
//!
//! Opt-in via `config.topics.enabled` — when disabled, every entry point
//! is a no-op so the Generator stays byte-identical to its R096 form.

pub mod cluster;
pub mod engine;
pub mod store;
pub mod summarize;

pub use cluster::{BulletNode, Cluster, TopicClusterer, louvain_communities};
pub use engine::{TopicEngine, TopicRunReport};
pub use store::{
    SqliteTopicStore, TopicPage, compute_drift_fraction, compute_source_hash,
    generate_topic_id, render_markdown, slugify,
};
pub use summarize::{FallbackSummarizer, LlmSummarizer, Summarizer, SummaryResult};
