//! Shared Bolt-protocol helpers used by both Neo4j and Memgraph backends.

use std::collections::HashMap;

use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{GraphEntity, GraphRelation, GraphSearchResult, GraphStoreConfig};
use neo4rs::{query, Graph, Node, Row};

/// Timestamp function name differs between Neo4j and Memgraph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimestampFn {
    /// Neo4j: `datetime()`
    DateTime,
    /// Memgraph: `timestamp()`
    Timestamp,
}

impl TimestampFn {
    pub fn as_cypher(&self) -> &'static str {
        match self {
            Self::DateTime => "datetime()",
            Self::Timestamp => "timestamp()",
        }
    }
}

/// Create a `neo4rs::Graph` connection from config.
pub async fn connect(config: &GraphStoreConfig) -> Result<Graph> {
    let mut builder = neo4rs::ConfigBuilder::default();
    builder = builder.uri(&config.url);

    if let (Some(user), Some(pass)) = (&config.username, &config.password) {
        builder = builder.user(user).password(pass);
    }

    if let Some(db) = &config.database {
        builder = builder.db(db.as_str());
    }

    let neo_config = builder.build().map_err(|e| MemoryError::GraphError {
        source: Some(Box::new(e)),
        message: "Failed to build Neo4j config".to_string(),
    })?;

    Graph::connect(neo_config)
        .await
        .map_err(|e| MemoryError::GraphError {
            source: Some(Box::new(e)),
            message: format!("Failed to connect to graph DB at {}", config.url),
        })
}

/// MERGE an entity node with APOC-free Cypher.
pub async fn add_entity(graph: &Graph, entity: &GraphEntity, ts_fn: TimestampFn) -> Result<()> {
    // Build properties SET clause
    let prop_sets = entity
        .properties
        .iter()
        .enumerate()
        .map(|(i, (k, _))| format!("e.`{k}` = $prop_{i}"))
        .collect::<Vec<_>>();

    let set_clause = if prop_sets.is_empty() {
        format!("SET e.updated_at = {}", ts_fn.as_cypher())
    } else {
        format!(
            "SET {}, e.updated_at = {}",
            prop_sets.join(", "),
            ts_fn.as_cypher()
        )
    };

    let cypher = format!(
        "MERGE (e:`{}` {{name: $name}}) {}",
        entity.entity_type, set_clause
    );

    let mut q = query(&cypher).param("name", entity.name.as_str());

    for (i, (_, v)) in entity.properties.iter().enumerate() {
        q = q.param(&format!("prop_{i}"), v.as_str());
    }

    graph.run(q).await.map_err(|e| MemoryError::GraphError {
        source: Some(Box::new(e)),
        message: format!("Failed to add entity '{}'", entity.name),
    })?;

    Ok(())
}

/// MERGE a relation between two existing entities.
pub async fn add_relation(
    graph: &Graph,
    relation: &GraphRelation,
    ts_fn: TimestampFn,
) -> Result<()> {
    let prop_sets = relation
        .properties
        .iter()
        .enumerate()
        .map(|(i, (k, _))| format!("r.`{k}` = $prop_{i}"))
        .collect::<Vec<_>>();

    let set_clause = if prop_sets.is_empty() {
        format!("SET r.updated_at = {}", ts_fn.as_cypher())
    } else {
        format!(
            "SET {}, r.updated_at = {}",
            prop_sets.join(", "),
            ts_fn.as_cypher()
        )
    };

    let cypher = format!(
        "MATCH (s {{name: $source}}), (t {{name: $target}}) \
         MERGE (s)-[r:`{}`]->(t) {}",
        relation.relation_type, set_clause
    );

    let mut q = query(&cypher)
        .param("source", relation.source.as_str())
        .param("target", relation.target.as_str());

    for (i, (_, v)) in relation.properties.iter().enumerate() {
        q = q.param(&format!("prop_{i}"), v.as_str());
    }

    graph.run(q).await.map_err(|e| MemoryError::GraphError {
        source: Some(Box::new(e)),
        message: format!(
            "Failed to add relation '{}' -[{}]-> '{}'",
            relation.source, relation.relation_type, relation.target
        ),
    })?;

    Ok(())
}

/// Search the graph from a starting entity, traversing up to `depth` hops.
pub async fn search(
    graph: &Graph,
    query_name: &str,
    depth: usize,
) -> Result<Vec<GraphSearchResult>> {
    // Clamp depth to 1..=3
    let depth = depth.clamp(1, 3);

    let cypher = format!(
        "MATCH (start {{name: $query}}) \
         OPTIONAL MATCH path = (start)-[*1..{depth}]-(related) \
         WITH start, path, related, \
              CASE WHEN path IS NULL THEN 0 ELSE length(path) END AS dist \
         RETURN start, path, related, dist \
         ORDER BY dist ASC \
         LIMIT 50"
    );

    let mut result = graph
        .execute(query(&cypher).param("query", query_name))
        .await
        .map_err(|e| MemoryError::GraphError {
            source: Some(Box::new(e)),
            message: format!("Failed to search for '{query_name}'"),
        })?;

    let mut results: Vec<GraphSearchResult> = Vec::new();
    let mut seen_entities: HashMap<String, usize> = HashMap::new();

    while let Some(row) = result.next().await.map_err(|e| MemoryError::GraphError {
        source: Some(Box::new(e)),
        message: "Failed to fetch search row".to_string(),
    })? {
        // Process the start node (depth 0) on first row
        if results.is_empty() {
            if let Ok(start_node) = row.get::<Node>("start") {
                let entity = node_to_entity(&start_node);
                seen_entities.insert(entity.name.clone(), 0);
                results.push(GraphSearchResult {
                    entity,
                    relations: Vec::new(),
                    depth: 0,
                });
            }
        }

        // Process related nodes
        let dist = row.get::<i64>("dist").unwrap_or(0) as usize;
        if dist == 0 {
            continue;
        }

        if let Ok(related_node) = row.get::<Node>("related") {
            let entity = node_to_entity(&related_node);
            if seen_entities.contains_key(&entity.name) {
                continue;
            }
            seen_entities.insert(entity.name.clone(), results.len());
            results.push(GraphSearchResult {
                entity,
                relations: Vec::new(),
                depth: dist,
            });
        }
    }

    // Fetch relations for all found entities
    if !results.is_empty() {
        let names: Vec<String> = results.iter().map(|r| r.entity.name.clone()).collect();
        let rels = get_relations_for_names(graph, &names).await?;
        for rel in rels {
            // Attach to the source entity result
            if let Some(&idx) = seen_entities.get(&rel.source) {
                results[idx].relations.push(rel);
            }
        }
    }

    Ok(results)
}

/// Delete an entity and all connected relations.
pub async fn delete_entity(graph: &Graph, name: &str) -> Result<()> {
    let cypher = "MATCH (e {name: $name}) DETACH DELETE e";
    graph
        .run(query(cypher).param("name", name))
        .await
        .map_err(|e| MemoryError::GraphError {
            source: Some(Box::new(e)),
            message: format!("Failed to delete entity '{name}'"),
        })?;
    Ok(())
}

/// Delete a specific relation.
pub async fn delete_relation(
    graph: &Graph,
    source: &str,
    relation_type: &str,
    target: &str,
) -> Result<()> {
    let cypher = format!(
        "MATCH (s {{name: $source}})-[r:`{relation_type}`]->(t {{name: $target}}) DELETE r"
    );
    graph
        .run(query(&cypher).param("source", source).param("target", target))
        .await
        .map_err(|e| MemoryError::GraphError {
            source: Some(Box::new(e)),
            message: format!("Failed to delete relation '{source}' -[{relation_type}]-> '{target}'"),
        })?;
    Ok(())
}

/// Get a single entity by name.
pub async fn get_entity(graph: &Graph, name: &str) -> Result<Option<GraphEntity>> {
    let cypher = "MATCH (e {name: $name}) RETURN e LIMIT 1";
    let mut result = graph
        .execute(query(cypher).param("name", name))
        .await
        .map_err(|e| MemoryError::GraphError {
            source: Some(Box::new(e)),
            message: format!("Failed to get entity '{name}'"),
        })?;

    match result.next().await.map_err(|e| MemoryError::GraphError {
        source: Some(Box::new(e)),
        message: "Failed to fetch entity row".to_string(),
    })? {
        Some(row) => {
            let node: Node = row.get("e").map_err(|e| MemoryError::GraphError {
                source: Some(Box::new(e)),
                message: "Failed to deserialize entity node".to_string(),
            })?;
            Ok(Some(node_to_entity(&node)))
        }
        None => Ok(None),
    }
}

/// Get all relations connected to an entity.
pub async fn get_relations(graph: &Graph, entity_name: &str) -> Result<Vec<GraphRelation>> {
    let cypher = "MATCH (e {name: $name})-[r]-(other) \
                  RETURN type(r) AS rel_type, \
                         startNode(r).name AS src, \
                         endNode(r).name AS tgt, \
                         properties(r) AS props";
    let mut result = graph
        .execute(query(cypher).param("name", entity_name))
        .await
        .map_err(|e| MemoryError::GraphError {
            source: Some(Box::new(e)),
            message: format!("Failed to get relations for '{entity_name}'"),
        })?;

    let mut relations = Vec::new();
    while let Some(row) = result.next().await.map_err(|e| MemoryError::GraphError {
        source: Some(Box::new(e)),
        message: "Failed to fetch relation row".to_string(),
    })? {
        if let Some(rel) = row_to_relation(&row) {
            relations.push(rel);
        }
    }

    Ok(relations)
}

/// Reset the graph by deleting all nodes and relations.
pub async fn reset(graph: &Graph) -> Result<()> {
    let cypher = "MATCH (n) DETACH DELETE n";
    graph.run(query(cypher)).await.map_err(|e| MemoryError::GraphError {
        source: Some(Box::new(e)),
        message: "Failed to reset graph".to_string(),
    })?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Convert a neo4rs Node to a GraphEntity.
fn node_to_entity(node: &Node) -> GraphEntity {
    let name = node.get::<String>("name").unwrap_or_default();

    // Extract labels — use the first label as entity_type
    let labels = node.labels();
    let entity_type = labels
        .first()
        .map(|s| s.to_string())
        .unwrap_or_else(|| "Unknown".to_string());

    // Extract all properties except "name" and "updated_at"
    let mut properties = HashMap::new();
    for key in node.keys() {
        if key != "name" && key != "updated_at" {
            if let Ok(val) = node.get::<String>(key) {
                properties.insert(key.to_string(), val);
            }
        }
    }

    GraphEntity {
        name,
        entity_type,
        properties,
    }
}

/// Convert a row from the get_relations query to a GraphRelation.
fn row_to_relation(row: &Row) -> Option<GraphRelation> {
    let rel_type = row.get::<String>("rel_type").ok()?;
    let source = row.get::<String>("src").ok()?;
    let target = row.get::<String>("tgt").ok()?;

    // Properties from the relation
    let properties = HashMap::new();
    // Note: extracting arbitrary map properties from neo4rs rows is limited;
    // we return an empty map and let callers re-query if needed.

    Some(GraphRelation {
        source,
        relation_type: rel_type,
        target,
        properties,
    })
}

/// Fetch relations for a set of entity names.
async fn get_relations_for_names(
    graph: &Graph,
    names: &[String],
) -> Result<Vec<GraphRelation>> {
    if names.is_empty() {
        return Ok(Vec::new());
    }

    let cypher = "MATCH (e)-[r]-(other) \
                  WHERE e.name IN $names \
                  RETURN type(r) AS rel_type, \
                         startNode(r).name AS src, \
                         endNode(r).name AS tgt";

    let mut result = graph
        .execute(query(cypher).param("names", names.to_vec()))
        .await
        .map_err(|e| MemoryError::GraphError {
            source: Some(Box::new(e)),
            message: "Failed to fetch batch relations".to_string(),
        })?;

    let mut relations = Vec::new();
    while let Some(row) = result.next().await.map_err(|e| MemoryError::GraphError {
        source: Some(Box::new(e)),
        message: "Failed to fetch relation row".to_string(),
    })? {
        if let Some(rel) = row_to_relation(&row) {
            relations.push(rel);
        }
    }

    Ok(relations)
}
