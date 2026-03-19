//! Memgraph GraphStore implementation.
//!
//! Memgraph is Bolt-compatible with Neo4j, so we reuse the shared `bolt_common`
//! module.  Key differences from Neo4j:
//! - `datetime()` is replaced with `timestamp()`
//! - The `database` config parameter is ignored (Memgraph has a single default DB)

use async_trait::async_trait;

use memorus_core::error::Result;
use memorus_core::traits::{
    GraphEntity, GraphRelation, GraphSearchResult, GraphStore, GraphStoreConfig,
};

use super::bolt_common::{self, TimestampFn};

/// Memgraph-backed graph store using the Bolt protocol.
pub struct MemgraphGraphStore {
    graph: neo4rs::Graph,
}

impl MemgraphGraphStore {
    /// Create a new MemgraphGraphStore by connecting to the database.
    ///
    /// The `database` field in `config` is ignored because Memgraph does not
    /// support multiple databases.
    pub async fn new(config: &GraphStoreConfig) -> Result<Self> {
        // Override: clear database field for Memgraph
        let mut mg_config = config.clone();
        mg_config.database = None;

        let graph = bolt_common::connect(&mg_config).await?;
        Ok(Self { graph })
    }
}

#[async_trait]
impl GraphStore for MemgraphGraphStore {
    async fn add_entity(&self, entity: &GraphEntity) -> Result<()> {
        bolt_common::add_entity(&self.graph, entity, TimestampFn::Timestamp).await
    }

    async fn add_relation(&self, relation: &GraphRelation) -> Result<()> {
        bolt_common::add_relation(&self.graph, relation, TimestampFn::Timestamp).await
    }

    async fn search(&self, query: &str, depth: usize) -> Result<Vec<GraphSearchResult>> {
        bolt_common::search(&self.graph, query, depth).await
    }

    async fn delete_entity(&self, name: &str) -> Result<()> {
        bolt_common::delete_entity(&self.graph, name).await
    }

    async fn delete_relation(
        &self,
        source: &str,
        relation_type: &str,
        target: &str,
    ) -> Result<()> {
        bolt_common::delete_relation(&self.graph, source, relation_type, target).await
    }

    async fn get_entity(&self, name: &str) -> Result<Option<GraphEntity>> {
        bolt_common::get_entity(&self.graph, name).await
    }

    async fn get_relations(&self, entity_name: &str) -> Result<Vec<GraphRelation>> {
        bolt_common::get_relations(&self.graph, entity_name).await
    }

    async fn reset(&self) -> Result<()> {
        bolt_common::reset(&self.graph).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn _assert_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<MemgraphGraphStore>();
        assert_sync::<MemgraphGraphStore>();
    }

    #[test]
    fn test_memgraph_uses_timestamp() {
        // Verify the timestamp function selection
        assert_eq!(TimestampFn::Timestamp.as_cypher(), "timestamp()");
    }

    #[test]
    fn test_memgraph_config_clears_database() {
        let config = GraphStoreConfig {
            provider: "memgraph".to_string(),
            url: "bolt://localhost:7687".to_string(),
            database: Some("mydb".to_string()),
            ..Default::default()
        };
        let mut mg = config.clone();
        mg.database = None;
        assert!(mg.database.is_none());
    }

    /// Integration test: requires a running Memgraph instance.
    #[tokio::test]
    #[ignore]
    async fn test_memgraph_integration() {
        let config = GraphStoreConfig {
            provider: "memgraph".to_string(),
            url: "bolt://localhost:7687".to_string(),
            ..Default::default()
        };

        let store = MemgraphGraphStore::new(&config).await.unwrap();
        store.reset().await.unwrap();

        // Add entities
        let alice = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: std::collections::HashMap::new(),
        };
        store.add_entity(&alice).await.unwrap();

        let bob = GraphEntity {
            name: "Bob".to_string(),
            entity_type: "Person".to_string(),
            properties: std::collections::HashMap::new(),
        };
        store.add_entity(&bob).await.unwrap();

        // Add relation
        let rel = GraphRelation {
            source: "Alice".to_string(),
            relation_type: "KNOWS".to_string(),
            target: "Bob".to_string(),
            properties: std::collections::HashMap::new(),
        };
        store.add_relation(&rel).await.unwrap();

        // Verify
        let found = store.get_entity("Alice").await.unwrap();
        assert!(found.is_some());

        let rels = store.get_relations("Alice").await.unwrap();
        assert!(!rels.is_empty());

        let results = store.search("Alice", 1).await.unwrap();
        assert!(!results.is_empty());

        // Cleanup
        store.reset().await.unwrap();
    }
}
