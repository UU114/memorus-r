//! Neo4j GraphStore implementation using the Bolt protocol via `neo4rs`.

use async_trait::async_trait;

use memorus_core::error::Result;
use memorus_core::traits::{
    GraphEntity, GraphRelation, GraphSearchResult, GraphStore, GraphStoreConfig,
};

use super::bolt_common::{self, TimestampFn};

/// Neo4j-backed graph store using the Bolt protocol.
pub struct Neo4jGraphStore {
    graph: neo4rs::Graph,
}

impl Neo4jGraphStore {
    /// Create a new Neo4jGraphStore by connecting to the database.
    pub async fn new(config: &GraphStoreConfig) -> Result<Self> {
        let graph = bolt_common::connect(config).await?;
        Ok(Self { graph })
    }
}

#[async_trait]
impl GraphStore for Neo4jGraphStore {
    async fn add_entity(&self, entity: &GraphEntity) -> Result<()> {
        bolt_common::add_entity(&self.graph, entity, TimestampFn::DateTime).await
    }

    async fn add_relation(&self, relation: &GraphRelation) -> Result<()> {
        bolt_common::add_relation(&self.graph, relation, TimestampFn::DateTime).await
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
        assert_send::<Neo4jGraphStore>();
        assert_sync::<Neo4jGraphStore>();
    }

    #[test]
    fn test_neo4j_uses_datetime() {
        // Verify the timestamp function selection
        assert_eq!(TimestampFn::DateTime.as_cypher(), "datetime()");
    }

    /// Integration test: requires a running Neo4j instance.
    #[tokio::test]
    #[ignore]
    async fn test_neo4j_integration() {
        let config = GraphStoreConfig {
            provider: "neo4j".to_string(),
            url: "bolt://localhost:7687".to_string(),
            username: Some("neo4j".to_string()),
            password: Some("test".to_string()),
            database: Some("neo4j".to_string()),
            ..Default::default()
        };

        let store = Neo4jGraphStore::new(&config).await.unwrap();
        store.reset().await.unwrap();

        // Add entities
        let alice = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: {
                let mut m = std::collections::HashMap::new();
                m.insert("role".to_string(), "engineer".to_string());
                m
            },
        };
        store.add_entity(&alice).await.unwrap();

        let project = GraphEntity {
            name: "ProjectX".to_string(),
            entity_type: "Project".to_string(),
            properties: std::collections::HashMap::new(),
        };
        store.add_entity(&project).await.unwrap();

        // Add relation
        let rel = GraphRelation {
            source: "Alice".to_string(),
            relation_type: "WORKS_ON".to_string(),
            target: "ProjectX".to_string(),
            properties: std::collections::HashMap::new(),
        };
        store.add_relation(&rel).await.unwrap();

        // Get entity
        let found = store.get_entity("Alice").await.unwrap();
        assert!(found.is_some());
        assert_eq!(found.unwrap().name, "Alice");

        // Get relations
        let rels = store.get_relations("Alice").await.unwrap();
        assert!(!rels.is_empty());

        // Search
        let results = store.search("Alice", 2).await.unwrap();
        assert!(!results.is_empty());
        assert_eq!(results[0].entity.name, "Alice");

        // Delete relation
        store
            .delete_relation("Alice", "WORKS_ON", "ProjectX")
            .await
            .unwrap();

        // Delete entity
        store.delete_entity("Alice").await.unwrap();
        let gone = store.get_entity("Alice").await.unwrap();
        assert!(gone.is_none());

        // Reset
        store.reset().await.unwrap();
    }
}
