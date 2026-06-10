//! Compile-checked quickstart for the `memorus-core` public API.
//!
//! Built in CI via `cargo build --examples` so the README quickstart cannot
//! silently drift away from the real `Memory` / `MemorusConfig` surface.
//!
//! Run it directly with:
//!
//! ```sh
//! cargo run --example quickstart -p memorus-core
//! ```
//!
//! With `MemorusConfig::default()` the engine wires an in-memory MockVectorStore
//! and a 384-dim MockEmbedder, and configures no LLM provider. Because there is
//! no LLM, ingestion must run with `infer = false` (raw store). `infer = true`
//! requires an LLM provider in the config and would otherwise error.

use memorus_core::config::MemorusConfig;
use memorus_core::memory::Memory;

fn main() -> memorus_core::error::Result<()> {
    // Construct with defaults: in-memory MockVectorStore + 384-dim MockEmbedder,
    // no LLM provider.
    let memory = Memory::new(MemorusConfig::default())?;

    // Add — infer=false stores the raw content. infer=true requires an LLM.
    let added = memory.add(
        "I prefer dark mode in all my editors. My team uses Rust for systems code.",
        Some("user-1"),
        None,
        None,
        None,
        false,
    )?;
    for item in &added.results {
        println!("{:?}  {}", item.event, item.memory);
    }

    // Search — threshold=0.0 returns all hits in mock mode; no reranker.
    let results = memory.search("editor preferences", Some(10), None, Some(0.0), None)?;
    for hit in &results {
        println!("{:.2}  {}", hit.score, hit.memory);
    }

    // List everything stored for this user.
    let all = memory.get_all(Some("user-1"), None, None, None)?;
    println!("Total memories: {}", all.len());

    Ok(())
}
