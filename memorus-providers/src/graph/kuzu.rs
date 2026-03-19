//! Kuzu-compatible embedded GraphStore backed by in-process storage with file persistence.
//!
//! Since the `kuzu` crate may not be available or stable, this implementation uses
//! an in-process graph structure with file-backed persistence using bincode.
//! All operations are `Send + Sync` safe via `tokio::sync::RwLock`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tracing::debug;

use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{
    GraphEntity, GraphRelation, GraphSearchResult, GraphStore, GraphStoreConfig,
};

/// File name for the persisted graph data.
const GRAPH_FILE: &str = "graph.bin";

/// Internal serializable graph state.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct GraphData {
    entities: HashMap<String, GraphEntity>,
    relations: Vec<GraphRelation>,
}

/// Kuzu-compatible embedded graph store with file-backed persistence.
///
/// Uses an in-memory graph structure (entities + relations) that is loaded from
/// and saved to a bincode-encoded file on disk.
pub struct KuzuGraphStore {
    data: tokio::sync::RwLock<GraphData>,
    db_path: PathBuf,
}

impl KuzuGraphStore {
    /// Create a new KuzuGraphStore.
    ///
    /// Config fields:
    /// - `url`: Database directory path (will be created if it doesn't exist)
    pub async fn new(config: &GraphStoreConfig) -> Result<Self> {
        let db_path = PathBuf::from(&config.url);

        // Create directory if needed
        let dir = db_path.clone();
        tokio::task::spawn_blocking(move || {
            std::fs::create_dir_all(&dir).map_err(|e| MemoryError::GraphError {
                source: Some(Box::new(e)),
                message: format!("Failed to create database directory: {}", dir.display()),
            })
        })
        .await
        .map_err(|e| MemoryError::GraphError {
            source: Some(Box::new(e)),
            message: "Task join error during directory creation".to_string(),
        })??;

        // Load existing data from file
        let file_path = db_path.join(GRAPH_FILE);
        let data = if file_path.exists() {
            let fp = file_path.clone();
            tokio::task::spawn_blocking(move || -> Result<GraphData> {
                let bytes = std::fs::read(&fp).map_err(|e| MemoryError::GraphError {
                    source: Some(Box::new(e)),
                    message: format!("Failed to read graph file: {}", fp.display()),
                })?;
                bincode::deserialize(&bytes).map_err(|e| MemoryError::GraphError {
                    source: Some(Box::new(e)),
                    message: format!("Failed to deserialize graph file: {}", fp.display()),
                })
            })
            .await
            .map_err(|e| MemoryError::GraphError {
                source: Some(Box::new(e)),
                message: "Task join error during file load".to_string(),
            })??
        } else {
            GraphData::default()
        };

        debug!(
            "Kuzu: loaded graph with {} entities, {} relations from {}",
            data.entities.len(),
            data.relations.len(),
            db_path.display()
        );

        Ok(Self {
            data: tokio::sync::RwLock::new(data),
            db_path,
        })
    }

    /// Persist graph data to disk.
    async fn save(&self) -> Result<()> {
        let data = self.data.read().await.clone();
        let file_path = self.db_path.join(GRAPH_FILE);

        tokio::task::spawn_blocking(move || -> Result<()> {
            let bytes = bincode::serialize(&data).map_err(|e| MemoryError::GraphError {
                source: Some(Box::new(e)),
                message: "Failed to serialize graph data".to_string(),
            })?;
            std::fs::write(&file_path, bytes).map_err(|e| MemoryError::GraphError {
                source: Some(Box::new(e)),
                message: format!("Failed to write graph file: {}", file_path.display()),
            })?;
            Ok(())
        })
        .await
        .map_err(|e| MemoryError::GraphError {
            source: Some(Box::new(e)),
            message: "Task join error during save".to_string(),
        })?
    }

    /// BFS traversal from a starting entity, collecting neighbours up to `depth` hops.
    fn bfs(data: &GraphData, start_name: &str, max_depth: usize) -> Vec<GraphSearchResult> {
        let start_entity = match data.entities.get(start_name) {
            Some(e) => e.clone(),
            None => return Vec::new(),
        };

        let mut results = Vec::new();
        let mut visited: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();
        let mut entity_indices: HashMap<String, usize> = HashMap::new();

        // Add start entity at depth 0
        visited.insert(start_name.to_string());
        entity_indices.insert(start_name.to_string(), 0);
        results.push(GraphSearchResult {
            entity: start_entity,
            relations: Vec::new(),
            depth: 0,
        });
        queue.push_back((start_name.to_string(), 0));

        while let Some((current_name, current_depth)) = queue.pop_front() {
            if current_depth >= max_depth {
                continue;
            }

            // Find all relations involving this entity
            for rel in &data.relations {
                let neighbor = if rel.source == current_name {
                    &rel.target
                } else if rel.target == current_name {
                    &rel.source
                } else {
                    continue;
                };

                if !visited.contains(neighbor) {
                    if let Some(entity) = data.entities.get(neighbor) {
                        visited.insert(neighbor.clone());
                        let idx = results.len();
                        entity_indices.insert(neighbor.clone(), idx);
                        results.push(GraphSearchResult {
                            entity: entity.clone(),
                            relations: Vec::new(),
                            depth: current_depth + 1,
                        });
                        queue.push_back((neighbor.clone(), current_depth + 1));
                    }
                }
            }
        }

        // Attach relations to their source entities
        for rel in &data.relations {
            if let Some(&idx) = entity_indices.get(&rel.source) {
                if entity_indices.contains_key(&rel.target) {
                    results[idx].relations.push(rel.clone());
                }
            }
        }

        results
    }
}

#[async_trait]
impl GraphStore for KuzuGraphStore {
    async fn add_entity(&self, entity: &GraphEntity) -> Result<()> {
        {
            let mut data = self.data.write().await;
            data.entities
                .insert(entity.name.clone(), entity.clone());
        }
        self.save().await?;
        debug!(
            "Kuzu: added entity '{}' (type={})",
            entity.name, entity.entity_type
        );
        Ok(())
    }

    async fn add_relation(&self, relation: &GraphRelation) -> Result<()> {
        {
            let mut data = self.data.write().await;
            // Remove existing identical relation (MERGE behaviour)
            data.relations.retain(|r| {
                !(r.source == relation.source
                    && r.relation_type == relation.relation_type
                    && r.target == relation.target)
            });
            data.relations.push(relation.clone());
        }
        self.save().await?;
        debug!(
            "Kuzu: added relation '{}' -[{}]-> '{}'",
            relation.source, relation.relation_type, relation.target
        );
        Ok(())
    }

    async fn search(&self, query: &str, depth: usize) -> Result<Vec<GraphSearchResult>> {
        let depth = depth.clamp(1, 3);
        let data = self.data.read().await;
        let results = Self::bfs(&data, query, depth);
        Ok(results)
    }

    async fn delete_entity(&self, name: &str) -> Result<()> {
        {
            let mut data = self.data.write().await;
            data.entities.remove(name);
            // Remove all relations involving this entity (DETACH DELETE)
            data.relations
                .retain(|r| r.source != name && r.target != name);
        }
        self.save().await?;
        debug!("Kuzu: deleted entity '{name}'");
        Ok(())
    }

    async fn delete_relation(
        &self,
        source: &str,
        relation_type: &str,
        target: &str,
    ) -> Result<()> {
        {
            let mut data = self.data.write().await;
            data.relations.retain(|r| {
                !(r.source == source && r.relation_type == relation_type && r.target == target)
            });
        }
        self.save().await?;
        debug!("Kuzu: deleted relation '{source}' -[{relation_type}]-> '{target}'");
        Ok(())
    }

    async fn get_entity(&self, name: &str) -> Result<Option<GraphEntity>> {
        let data = self.data.read().await;
        Ok(data.entities.get(name).cloned())
    }

    async fn get_relations(&self, entity_name: &str) -> Result<Vec<GraphRelation>> {
        let data = self.data.read().await;
        let relations: Vec<GraphRelation> = data
            .relations
            .iter()
            .filter(|r| r.source == entity_name || r.target == entity_name)
            .cloned()
            .collect();
        Ok(relations)
    }

    async fn reset(&self) -> Result<()> {
        {
            let mut data = self.data.write().await;
            data.entities.clear();
            data.relations.clear();
        }
        self.save().await?;
        debug!("Kuzu: reset all nodes and relations");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn _assert_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<KuzuGraphStore>();
        assert_sync::<KuzuGraphStore>();
    }

    async fn create_temp_store() -> (KuzuGraphStore, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let config = GraphStoreConfig {
            provider: "kuzu".to_string(),
            url: dir.path().to_string_lossy().to_string(),
            ..Default::default()
        };
        let store = KuzuGraphStore::new(&config).await.unwrap();
        (store, dir)
    }

    #[tokio::test]
    async fn test_kuzu_add_and_get_entity() {
        let (store, _dir) = create_temp_store().await;

        let entity = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: {
                let mut m = HashMap::new();
                m.insert("role".to_string(), "engineer".to_string());
                m
            },
        };
        store.add_entity(&entity).await.unwrap();

        let found = store.get_entity("Alice").await.unwrap();
        assert!(found.is_some());
        let found = found.unwrap();
        assert_eq!(found.name, "Alice");
        assert_eq!(found.entity_type, "Person");
        assert_eq!(found.properties.get("role").unwrap(), "engineer");
    }

    #[tokio::test]
    async fn test_kuzu_get_nonexistent_entity() {
        let (store, _dir) = create_temp_store().await;

        let found = store.get_entity("Nobody").await.unwrap();
        assert!(found.is_none());
    }

    #[tokio::test]
    async fn test_kuzu_add_and_get_relation() {
        let (store, _dir) = create_temp_store().await;

        let alice = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        let bob = GraphEntity {
            name: "Bob".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        store.add_entity(&alice).await.unwrap();
        store.add_entity(&bob).await.unwrap();

        let rel = GraphRelation {
            source: "Alice".to_string(),
            relation_type: "KNOWS".to_string(),
            target: "Bob".to_string(),
            properties: HashMap::new(),
        };
        store.add_relation(&rel).await.unwrap();

        let rels = store.get_relations("Alice").await.unwrap();
        assert_eq!(rels.len(), 1);
        assert_eq!(rels[0].source, "Alice");
        assert_eq!(rels[0].relation_type, "KNOWS");
        assert_eq!(rels[0].target, "Bob");

        // Bob also sees the relation
        let bob_rels = store.get_relations("Bob").await.unwrap();
        assert_eq!(bob_rels.len(), 1);
    }

    #[tokio::test]
    async fn test_kuzu_merge_relation() {
        let (store, _dir) = create_temp_store().await;

        let alice = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        let bob = GraphEntity {
            name: "Bob".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        store.add_entity(&alice).await.unwrap();
        store.add_entity(&bob).await.unwrap();

        let rel = GraphRelation {
            source: "Alice".to_string(),
            relation_type: "KNOWS".to_string(),
            target: "Bob".to_string(),
            properties: HashMap::new(),
        };
        // Add same relation twice — should not duplicate
        store.add_relation(&rel).await.unwrap();
        store.add_relation(&rel).await.unwrap();

        let rels = store.get_relations("Alice").await.unwrap();
        assert_eq!(rels.len(), 1);
    }

    #[tokio::test]
    async fn test_kuzu_delete_entity() {
        let (store, _dir) = create_temp_store().await;

        let alice = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        let bob = GraphEntity {
            name: "Bob".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        store.add_entity(&alice).await.unwrap();
        store.add_entity(&bob).await.unwrap();

        let rel = GraphRelation {
            source: "Alice".to_string(),
            relation_type: "KNOWS".to_string(),
            target: "Bob".to_string(),
            properties: HashMap::new(),
        };
        store.add_relation(&rel).await.unwrap();

        // Delete Alice — should also remove the relation
        store.delete_entity("Alice").await.unwrap();

        assert!(store.get_entity("Alice").await.unwrap().is_none());
        let rels = store.get_relations("Bob").await.unwrap();
        assert!(rels.is_empty());
    }

    #[tokio::test]
    async fn test_kuzu_delete_relation() {
        let (store, _dir) = create_temp_store().await;

        let alice = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        let bob = GraphEntity {
            name: "Bob".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        store.add_entity(&alice).await.unwrap();
        store.add_entity(&bob).await.unwrap();

        let rel = GraphRelation {
            source: "Alice".to_string(),
            relation_type: "KNOWS".to_string(),
            target: "Bob".to_string(),
            properties: HashMap::new(),
        };
        store.add_relation(&rel).await.unwrap();

        store
            .delete_relation("Alice", "KNOWS", "Bob")
            .await
            .unwrap();

        let rels = store.get_relations("Alice").await.unwrap();
        assert!(rels.is_empty());

        // Entities should still exist
        assert!(store.get_entity("Alice").await.unwrap().is_some());
        assert!(store.get_entity("Bob").await.unwrap().is_some());
    }

    #[tokio::test]
    async fn test_kuzu_search_depth_1() {
        let (store, _dir) = create_temp_store().await;

        let alice = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        let bob = GraphEntity {
            name: "Bob".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        let charlie = GraphEntity {
            name: "Charlie".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        store.add_entity(&alice).await.unwrap();
        store.add_entity(&bob).await.unwrap();
        store.add_entity(&charlie).await.unwrap();

        store
            .add_relation(&GraphRelation {
                source: "Alice".to_string(),
                relation_type: "KNOWS".to_string(),
                target: "Bob".to_string(),
                properties: HashMap::new(),
            })
            .await
            .unwrap();
        store
            .add_relation(&GraphRelation {
                source: "Bob".to_string(),
                relation_type: "KNOWS".to_string(),
                target: "Charlie".to_string(),
                properties: HashMap::new(),
            })
            .await
            .unwrap();

        // Depth 1: Alice -> Bob only
        let results = store.search("Alice", 1).await.unwrap();
        assert_eq!(results.len(), 2); // Alice + Bob
        assert_eq!(results[0].entity.name, "Alice");
        assert_eq!(results[0].depth, 0);
        assert_eq!(results[1].entity.name, "Bob");
        assert_eq!(results[1].depth, 1);
    }

    #[tokio::test]
    async fn test_kuzu_search_depth_2() {
        let (store, _dir) = create_temp_store().await;

        let alice = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        let bob = GraphEntity {
            name: "Bob".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        let charlie = GraphEntity {
            name: "Charlie".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        store.add_entity(&alice).await.unwrap();
        store.add_entity(&bob).await.unwrap();
        store.add_entity(&charlie).await.unwrap();

        store
            .add_relation(&GraphRelation {
                source: "Alice".to_string(),
                relation_type: "KNOWS".to_string(),
                target: "Bob".to_string(),
                properties: HashMap::new(),
            })
            .await
            .unwrap();
        store
            .add_relation(&GraphRelation {
                source: "Bob".to_string(),
                relation_type: "KNOWS".to_string(),
                target: "Charlie".to_string(),
                properties: HashMap::new(),
            })
            .await
            .unwrap();

        // Depth 2: Alice -> Bob -> Charlie
        let results = store.search("Alice", 2).await.unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].entity.name, "Alice");
        assert_eq!(results[0].depth, 0);
        assert_eq!(results[1].entity.name, "Bob");
        assert_eq!(results[1].depth, 1);
        assert_eq!(results[2].entity.name, "Charlie");
        assert_eq!(results[2].depth, 2);
    }

    #[tokio::test]
    async fn test_kuzu_search_nonexistent() {
        let (store, _dir) = create_temp_store().await;
        let results = store.search("Nobody", 2).await.unwrap();
        assert!(results.is_empty());
    }

    #[tokio::test]
    async fn test_kuzu_search_attaches_relations() {
        let (store, _dir) = create_temp_store().await;

        let alice = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        let bob = GraphEntity {
            name: "Bob".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        store.add_entity(&alice).await.unwrap();
        store.add_entity(&bob).await.unwrap();

        store
            .add_relation(&GraphRelation {
                source: "Alice".to_string(),
                relation_type: "KNOWS".to_string(),
                target: "Bob".to_string(),
                properties: HashMap::new(),
            })
            .await
            .unwrap();

        let results = store.search("Alice", 1).await.unwrap();
        assert!(!results[0].relations.is_empty());
        assert_eq!(results[0].relations[0].relation_type, "KNOWS");
    }

    #[tokio::test]
    async fn test_kuzu_reset() {
        let (store, _dir) = create_temp_store().await;

        let entity = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        store.add_entity(&entity).await.unwrap();

        store.reset().await.unwrap();

        assert!(store.get_entity("Alice").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_kuzu_persistence() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_string_lossy().to_string();

        // First session: add data
        {
            let config = GraphStoreConfig {
                provider: "kuzu".to_string(),
                url: path.clone(),
                ..Default::default()
            };
            let store = KuzuGraphStore::new(&config).await.unwrap();

            let entity = GraphEntity {
                name: "Alice".to_string(),
                entity_type: "Person".to_string(),
                properties: HashMap::new(),
            };
            store.add_entity(&entity).await.unwrap();
        }

        // Second session: verify data persisted
        {
            let config = GraphStoreConfig {
                provider: "kuzu".to_string(),
                url: path,
                ..Default::default()
            };
            let store = KuzuGraphStore::new(&config).await.unwrap();

            let found = store.get_entity("Alice").await.unwrap();
            assert!(found.is_some());
            assert_eq!(found.unwrap().name, "Alice");
        }
    }

    #[tokio::test]
    async fn test_kuzu_entity_update_merge() {
        let (store, _dir) = create_temp_store().await;

        // Add entity
        let entity = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: {
                let mut m = HashMap::new();
                m.insert("role".to_string(), "engineer".to_string());
                m
            },
        };
        store.add_entity(&entity).await.unwrap();

        // Update entity (MERGE behaviour: same name, new properties)
        let updated = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: {
                let mut m = HashMap::new();
                m.insert("role".to_string(), "lead".to_string());
                m
            },
        };
        store.add_entity(&updated).await.unwrap();

        let found = store.get_entity("Alice").await.unwrap().unwrap();
        assert_eq!(found.properties.get("role").unwrap(), "lead");
    }

    #[tokio::test]
    async fn test_kuzu_get_relations_empty() {
        let (store, _dir) = create_temp_store().await;

        let entity = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        store.add_entity(&entity).await.unwrap();

        let rels = store.get_relations("Alice").await.unwrap();
        assert!(rels.is_empty());
    }
}
