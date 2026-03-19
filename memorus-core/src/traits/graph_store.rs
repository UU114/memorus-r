//! GraphStore trait abstraction for knowledge graph backends.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::error::Result;

/// A node in the knowledge graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphEntity {
    /// Unique display name (also used as the graph node key)
    pub name: String,
    /// Entity category, e.g. "Person", "Project", "Concept"
    pub entity_type: String,
    /// Arbitrary key-value properties attached to the node
    #[serde(default)]
    pub properties: HashMap<String, String>,
}

/// A directed edge between two entities.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphRelation {
    /// Name of the source entity
    pub source: String,
    /// Relationship label, e.g. "WORKS_ON", "DEPENDS_ON"
    pub relation_type: String,
    /// Name of the target entity
    pub target: String,
    /// Arbitrary key-value properties attached to the edge
    #[serde(default)]
    pub properties: HashMap<String, String>,
}

/// Result of a graph neighbourhood search around a starting entity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphSearchResult {
    /// The entity found during traversal
    pub entity: GraphEntity,
    /// Relations connected to this entity within the search scope
    pub relations: Vec<GraphRelation>,
    /// Hop distance from the query entity (0 = exact match)
    pub depth: usize,
}

/// Configuration for a graph store backend.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphStoreConfig {
    /// Provider name, e.g. "neo4j", "memgraph"
    pub provider: String,
    /// Connection URL (bolt:// or neo4j://)
    pub url: String,
    /// Optional authentication username
    #[serde(default)]
    pub username: Option<String>,
    /// Optional authentication password
    #[serde(default)]
    pub password: Option<String>,
    /// Optional database name (Neo4j specific; ignored by Memgraph)
    #[serde(default)]
    pub database: Option<String>,
    /// Minimum similarity threshold for fuzzy entity matching (default 0.7)
    #[serde(default = "default_entity_match_threshold")]
    pub entity_match_threshold: f64,
    /// Provider-specific extra configuration
    #[serde(default)]
    pub extra: HashMap<String, serde_json::Value>,
}

fn default_entity_match_threshold() -> f64 {
    0.7
}

impl Default for GraphStoreConfig {
    fn default() -> Self {
        Self {
            provider: "neo4j".to_string(),
            url: "bolt://localhost:7687".to_string(),
            username: None,
            password: None,
            database: None,
            entity_match_threshold: default_entity_match_threshold(),
            extra: HashMap::new(),
        }
    }
}

/// Unified graph store abstraction.
///
/// Implementations provide CRUD operations for entities (nodes) and
/// relations (edges) backed by a graph database such as Neo4j or Memgraph.
#[async_trait]
pub trait GraphStore: Send + Sync {
    /// Insert or merge an entity node.
    async fn add_entity(&self, entity: &GraphEntity) -> Result<()>;

    /// Insert or merge a relation between two existing entities.
    async fn add_relation(&self, relation: &GraphRelation) -> Result<()>;

    /// Search the graph starting from an entity name, returning neighbours
    /// up to the given `depth` hops away.
    async fn search(&self, query: &str, depth: usize) -> Result<Vec<GraphSearchResult>>;

    /// Delete an entity and all its relations.
    async fn delete_entity(&self, name: &str) -> Result<()>;

    /// Delete a specific relation.
    async fn delete_relation(
        &self,
        source: &str,
        relation_type: &str,
        target: &str,
    ) -> Result<()>;

    /// Get a single entity by name.
    async fn get_entity(&self, name: &str) -> Result<Option<GraphEntity>>;

    /// Get all relations connected to an entity.
    async fn get_relations(&self, entity_name: &str) -> Result<Vec<GraphRelation>>;

    /// Delete all nodes and relations (reset the graph).
    async fn reset(&self) -> Result<()>;
}

#[cfg(test)]
mod tests {
    use super::*;

    // Compile-time Send + Sync verification
    fn _assert_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<Box<dyn GraphStore>>();
        assert_sync::<Box<dyn GraphStore>>();
    }

    #[test]
    fn test_graph_entity_serialize() {
        let entity = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: {
                let mut m = HashMap::new();
                m.insert("role".to_string(), "engineer".to_string());
                m
            },
        };
        let json = serde_json::to_value(&entity).unwrap();
        assert_eq!(json["name"], "Alice");
        assert_eq!(json["entity_type"], "Person");
        assert_eq!(json["properties"]["role"], "engineer");
    }

    #[test]
    fn test_graph_entity_deserialize() {
        let json = r#"{"name":"Bob","entity_type":"Project","properties":{}}"#;
        let entity: GraphEntity = serde_json::from_str(json).unwrap();
        assert_eq!(entity.name, "Bob");
        assert_eq!(entity.entity_type, "Project");
        assert!(entity.properties.is_empty());
    }

    #[test]
    fn test_graph_relation_serialize() {
        let relation = GraphRelation {
            source: "Alice".to_string(),
            relation_type: "WORKS_ON".to_string(),
            target: "ProjectX".to_string(),
            properties: HashMap::new(),
        };
        let json = serde_json::to_value(&relation).unwrap();
        assert_eq!(json["source"], "Alice");
        assert_eq!(json["relation_type"], "WORKS_ON");
        assert_eq!(json["target"], "ProjectX");
    }

    #[test]
    fn test_graph_search_result_serialize() {
        let result = GraphSearchResult {
            entity: GraphEntity {
                name: "Alice".to_string(),
                entity_type: "Person".to_string(),
                properties: HashMap::new(),
            },
            relations: vec![GraphRelation {
                source: "Alice".to_string(),
                relation_type: "KNOWS".to_string(),
                target: "Bob".to_string(),
                properties: HashMap::new(),
            }],
            depth: 1,
        };
        let json = serde_json::to_value(&result).unwrap();
        assert_eq!(json["depth"], 1);
        assert_eq!(json["entity"]["name"], "Alice");
        assert_eq!(json["relations"][0]["target"], "Bob");
    }

    #[test]
    fn test_graph_store_config_default() {
        let config = GraphStoreConfig::default();
        assert_eq!(config.provider, "neo4j");
        assert_eq!(config.url, "bolt://localhost:7687");
        assert!(config.username.is_none());
        assert!(config.password.is_none());
        assert!(config.database.is_none());
        assert!((config.entity_match_threshold - 0.7).abs() < f64::EPSILON);
        assert!(config.extra.is_empty());
    }

    #[test]
    fn test_graph_store_config_serialize() {
        let config = GraphStoreConfig {
            provider: "memgraph".to_string(),
            url: "bolt://mg:7687".to_string(),
            username: Some("user".to_string()),
            password: Some("pass".to_string()),
            database: None,
            entity_match_threshold: 0.8,
            extra: HashMap::new(),
        };
        let json = serde_json::to_value(&config).unwrap();
        assert_eq!(json["provider"], "memgraph");
        assert_eq!(json["url"], "bolt://mg:7687");
        assert_eq!(json["username"], "user");
        let threshold = json["entity_match_threshold"].as_f64().unwrap();
        assert!((threshold - 0.8).abs() < f64::EPSILON);
    }

    #[test]
    fn test_graph_store_config_deserialize_defaults() {
        let json = r#"{"provider":"neo4j","url":"bolt://localhost:7687"}"#;
        let config: GraphStoreConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.provider, "neo4j");
        assert!((config.entity_match_threshold - 0.7).abs() < f64::EPSILON);
        assert!(config.username.is_none());
    }

    #[test]
    fn test_graph_entity_default_properties() {
        let json = r#"{"name":"Test","entity_type":"Node"}"#;
        let entity: GraphEntity = serde_json::from_str(json).unwrap();
        assert!(entity.properties.is_empty());
    }

    #[test]
    fn test_graph_relation_default_properties() {
        let json = r#"{"source":"A","relation_type":"REL","target":"B"}"#;
        let rel: GraphRelation = serde_json::from_str(json).unwrap();
        assert!(rel.properties.is_empty());
    }
}
