//! Graph store provider implementations and factory.

pub mod entity_extractor;
pub mod factory;

#[cfg(any(feature = "neo4j", feature = "memgraph"))]
pub(crate) mod bolt_common;

#[cfg(feature = "neo4j")]
pub mod neo4j;
#[cfg(feature = "neo4j")]
pub use neo4j::Neo4jGraphStore;

#[cfg(feature = "memgraph")]
pub mod memgraph;
#[cfg(feature = "memgraph")]
pub use memgraph::MemgraphGraphStore;

#[cfg(feature = "neptune-graph")]
pub mod neptune;
#[cfg(feature = "neptune-graph")]
pub use neptune::NeptuneGraphStore;

#[cfg(feature = "kuzu")]
pub mod kuzu;
#[cfg(feature = "kuzu")]
pub use kuzu::KuzuGraphStore;

pub use factory::GraphStoreFactory;
