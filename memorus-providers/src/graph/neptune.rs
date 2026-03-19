//! Neptune Analytics GraphStore implementation via REST API with SigV4 signing.
//!
//! Neptune Analytics provides graph-native openCypher queries via HTTPS.
//! Authentication uses AWS SigV4 request signing.

use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use aws_credential_types::Credentials;
use aws_sigv4::http_request::{
    sign, SignableBody, SignableRequest, SigningParams, SigningSettings,
};
use aws_sigv4::sign::v4;
use reqwest::Client;
use serde_json::{json, Value};
use tracing::debug;

use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{
    GraphEntity, GraphRelation, GraphSearchResult, GraphStore, GraphStoreConfig,
};

const DEFAULT_REGION: &str = "us-east-1";
const SERVICE_NAME: &str = "neptune-graph";

/// Neptune Analytics-backed GraphStore using REST API with SigV4 signing.
pub struct NeptuneGraphStore {
    client: Client,
    /// Neptune Analytics endpoint URL
    base_url: String,
    /// AWS region
    region: String,
    /// AWS credentials for SigV4 signing
    credentials: Credentials,
    /// Graph identifier (used for namespacing in multi-graph environments)
    #[allow(dead_code)]
    graph_id: String,
}

impl NeptuneGraphStore {
    /// Create a new NeptuneGraphStore.
    ///
    /// Config fields:
    /// - `url`: Neptune Analytics graph endpoint URL
    /// - `extra.region`: AWS region (or `AWS_REGION` env var)
    /// - `extra.access_key_id`: AWS access key (or `AWS_ACCESS_KEY_ID` env var)
    /// - `extra.secret_access_key`: AWS secret key (or `AWS_SECRET_ACCESS_KEY` env var)
    /// - `extra.graph_id`: Neptune graph identifier
    pub fn new(config: &GraphStoreConfig) -> Result<Self> {
        let base_url = config.url.trim_end_matches('/').to_string();

        if base_url.is_empty() {
            return Err(MemoryError::ConfigError {
                message: "Neptune GraphStore requires a non-empty 'url'".to_string(),
            });
        }

        let region = config
            .extra
            .get("region")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_REGION").ok())
            .or_else(|| std::env::var("AWS_DEFAULT_REGION").ok())
            .unwrap_or_else(|| DEFAULT_REGION.to_string());

        let access_key = config
            .extra
            .get("access_key_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_ACCESS_KEY_ID").ok())
            .ok_or_else(|| MemoryError::ConfigError {
                message: "Neptune requires extra.access_key_id or AWS_ACCESS_KEY_ID env var"
                    .to_string(),
            })?;

        let secret_key = config
            .extra
            .get("secret_access_key")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_SECRET_ACCESS_KEY").ok())
            .ok_or_else(|| MemoryError::ConfigError {
                message:
                    "Neptune requires extra.secret_access_key or AWS_SECRET_ACCESS_KEY env var"
                        .to_string(),
            })?;

        let session_token = config
            .extra
            .get("session_token")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("AWS_SESSION_TOKEN").ok());

        let graph_id = config
            .extra
            .get("graph_id")
            .and_then(|v| v.as_str())
            .unwrap_or("default")
            .to_string();

        let credentials = Credentials::new(
            access_key,
            secret_key,
            session_token,
            None,
            "memorus-neptune-graph",
        );

        let client = Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .connect_timeout(std::time::Duration::from_secs(10))
            .build()
            .map_err(|e| MemoryError::ConfigError {
                message: format!("Failed to build HTTP client: {e}"),
            })?;

        Ok(Self {
            client,
            base_url,
            region,
            credentials,
            graph_id,
        })
    }

    /// Sign an HTTP request with SigV4.
    fn sign_request(
        &self,
        method: &str,
        url: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<Vec<(String, String)>> {
        let identity = self.credentials.clone().into();
        let signing_settings = SigningSettings::default();
        let signing_params = v4::SigningParams::builder()
            .identity(&identity)
            .region(&self.region)
            .name(SERVICE_NAME)
            .time(SystemTime::now())
            .settings(signing_settings)
            .build()
            .map_err(|e| MemoryError::GraphError {
                source: None,
                message: format!("Failed to build SigV4 signing params: {e}"),
            })?;

        let signable_request = SignableRequest::new(
            method,
            url,
            headers.iter().copied(),
            SignableBody::Bytes(body),
        )
        .map_err(|e| MemoryError::GraphError {
            source: None,
            message: format!("Failed to create signable request: {e}"),
        })?;

        let signing_params = SigningParams::V4(signing_params);
        let (signing_instructions, _signature) = sign(signable_request, &signing_params)
            .map_err(|e| MemoryError::GraphError {
                source: None,
                message: format!("SigV4 signing failed: {e}"),
            })?
            .into_parts();

        let mut signed_headers = Vec::new();
        for (name, value) in signing_instructions.headers() {
            signed_headers.push((name.to_string(), value.to_string()));
        }

        Ok(signed_headers)
    }

    /// Execute an openCypher query via Neptune Analytics REST API.
    async fn execute_cypher(&self, query: &str, parameters: &Value) -> Result<Value> {
        let url = format!("{}/opencypher", self.base_url);
        let body = json!({
            "query": query,
            "parameters": parameters,
        });

        let body_bytes = serde_json::to_vec(&body)?;
        let headers = [("content-type", "application/json")];

        let signed = self.sign_request("POST", &url, &headers, &body_bytes)?;

        let mut builder = self.client.post(&url);
        builder = builder.header("content-type", "application/json");
        for (name, value) in &signed {
            builder = builder.header(name.as_str(), value.as_str());
        }

        let resp = builder
            .body(body_bytes)
            .send()
            .await
            .map_err(|e| MemoryError::GraphError {
                source: Some(Box::new(e)),
                message: format!("Neptune graph request failed for query: {query}"),
            })?;

        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();

        if !status.is_success() {
            return Err(MemoryError::GraphError {
                source: None,
                message: format!("Neptune graph HTTP {status}: {text}"),
            });
        }

        if text.is_empty() {
            Ok(json!({}))
        } else {
            serde_json::from_str(&text).map_err(|e| {
                let msg = format!("Neptune graph response parse error: {e}");
                MemoryError::GraphError {
                    source: Some(Box::new(e)),
                    message: msg,
                }
            })
        }
    }

    /// Build the Cypher SET clause for entity properties.
    fn build_entity_set_clause(entity: &GraphEntity) -> String {
        let prop_sets: Vec<String> = entity
            .properties
            .iter()
            .enumerate()
            .map(|(i, (k, _))| format!("e.`{k}` = $prop_{i}"))
            .collect();

        if prop_sets.is_empty() {
            // Neptune doesn't have datetime(), use ISO string
            "SET e.updated_at = $updated_at".to_string()
        } else {
            format!(
                "SET {}, e.updated_at = $updated_at",
                prop_sets.join(", ")
            )
        }
    }

    /// Build the Cypher SET clause for relation properties.
    fn build_relation_set_clause(relation: &GraphRelation) -> String {
        let prop_sets: Vec<String> = relation
            .properties
            .iter()
            .enumerate()
            .map(|(i, (k, _))| format!("r.`{k}` = $prop_{i}"))
            .collect();

        if prop_sets.is_empty() {
            "SET r.updated_at = $updated_at".to_string()
        } else {
            format!(
                "SET {}, r.updated_at = $updated_at",
                prop_sets.join(", ")
            )
        }
    }

    /// Build parameters JSON for entity properties.
    fn build_entity_params(entity: &GraphEntity) -> Value {
        let mut params = json!({
            "name": entity.name,
            "updated_at": SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs()
                .to_string(),
        });

        for (i, (_, v)) in entity.properties.iter().enumerate() {
            params[format!("prop_{i}")] = json!(v);
        }

        params
    }

    /// Build parameters JSON for relation properties.
    fn build_relation_params(relation: &GraphRelation) -> Value {
        let mut params = json!({
            "source": relation.source,
            "target": relation.target,
            "updated_at": SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs()
                .to_string(),
        });

        for (i, (_, v)) in relation.properties.iter().enumerate() {
            params[format!("prop_{i}")] = json!(v);
        }

        params
    }

    /// Parse a Neptune result row into a GraphEntity.
    fn parse_entity(row: &Value) -> Option<GraphEntity> {
        let name = row.get("name")?.as_str()?.to_string();
        let entity_type = row
            .get("entity_type")
            .or_else(|| row.get("label"))
            .and_then(|v| v.as_str())
            .unwrap_or("Unknown")
            .to_string();

        let mut properties = HashMap::new();
        if let Some(props) = row.get("properties").and_then(|v| v.as_object()) {
            for (k, v) in props {
                if k != "name" && k != "updated_at" {
                    if let Some(s) = v.as_str() {
                        properties.insert(k.clone(), s.to_string());
                    } else {
                        properties.insert(k.clone(), v.to_string());
                    }
                }
            }
        }

        Some(GraphEntity {
            name,
            entity_type,
            properties,
        })
    }
}

#[async_trait]
impl GraphStore for NeptuneGraphStore {
    async fn add_entity(&self, entity: &GraphEntity) -> Result<()> {
        let set_clause = Self::build_entity_set_clause(entity);
        let cypher = format!(
            "MERGE (e:`{}` {{name: $name}}) {}",
            entity.entity_type, set_clause
        );
        let params = Self::build_entity_params(entity);

        self.execute_cypher(&cypher, &params).await?;
        debug!(
            "Neptune graph: added entity '{}' (type={})",
            entity.name, entity.entity_type
        );
        Ok(())
    }

    async fn add_relation(&self, relation: &GraphRelation) -> Result<()> {
        let set_clause = Self::build_relation_set_clause(relation);
        let cypher = format!(
            "MATCH (s {{name: $source}}), (t {{name: $target}}) \
             MERGE (s)-[r:`{}`]->(t) {}",
            relation.relation_type, set_clause
        );
        let params = Self::build_relation_params(relation);

        self.execute_cypher(&cypher, &params).await?;
        debug!(
            "Neptune graph: added relation '{}' -[{}]-> '{}'",
            relation.source, relation.relation_type, relation.target
        );
        Ok(())
    }

    async fn search(&self, query: &str, depth: usize) -> Result<Vec<GraphSearchResult>> {
        let depth = depth.clamp(1, 3);

        // First find the start entity
        let start_cypher =
            "MATCH (e {name: $query}) RETURN e.name AS name, labels(e)[0] AS entity_type LIMIT 1";
        let start_result = self
            .execute_cypher(start_cypher, &json!({"query": query}))
            .await?;

        let start_rows = start_result["results"].as_array();
        let start_entity = start_rows
            .and_then(|arr| arr.first())
            .and_then(|row| {
                let name = row.get("name")?.as_str()?.to_string();
                let entity_type = row
                    .get("entity_type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Unknown")
                    .to_string();
                Some(GraphEntity {
                    name,
                    entity_type,
                    properties: HashMap::new(),
                })
            });

        let start_entity = match start_entity {
            Some(e) => e,
            None => return Ok(Vec::new()),
        };

        let mut results = vec![GraphSearchResult {
            entity: start_entity,
            relations: Vec::new(),
            depth: 0,
        }];
        let mut seen: HashMap<String, usize> = HashMap::new();
        seen.insert(query.to_string(), 0);

        // Find related entities via variable-length paths
        let search_cypher = format!(
            "MATCH (start {{name: $query}})-[*1..{depth}]-(related) \
             WITH DISTINCT related, \
                  length(shortestPath((start)-[*]-(related))) AS dist \
             WHERE start <> related \
             RETURN related.name AS name, labels(related)[0] AS entity_type, dist \
             ORDER BY dist ASC \
             LIMIT 50"
        );
        let search_result = self
            .execute_cypher(&search_cypher, &json!({"query": query}))
            .await?;

        if let Some(rows) = search_result["results"].as_array() {
            for row in rows {
                let name = match row.get("name").and_then(|v| v.as_str()) {
                    Some(n) => n.to_string(),
                    None => continue,
                };
                if seen.contains_key(&name) {
                    continue;
                }

                let entity_type = row
                    .get("entity_type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Unknown")
                    .to_string();
                let dist = row.get("dist").and_then(|v| v.as_u64()).unwrap_or(1) as usize;

                seen.insert(name.clone(), results.len());
                results.push(GraphSearchResult {
                    entity: GraphEntity {
                        name,
                        entity_type,
                        properties: HashMap::new(),
                    },
                    relations: Vec::new(),
                    depth: dist,
                });
            }
        }

        // Fetch relations for all found entities
        if !results.is_empty() {
            let names: Vec<String> = results.iter().map(|r| r.entity.name.clone()).collect();
            let rel_cypher =
                "MATCH (e)-[r]-(other) \
                 WHERE e.name IN $names \
                 RETURN type(r) AS rel_type, \
                        startNode(r).name AS src, \
                        endNode(r).name AS tgt";
            let rel_result = self
                .execute_cypher(rel_cypher, &json!({"names": names}))
                .await?;

            if let Some(rows) = rel_result["results"].as_array() {
                for row in rows {
                    let rel_type = match row.get("rel_type").and_then(|v| v.as_str()) {
                        Some(t) => t.to_string(),
                        None => continue,
                    };
                    let src = match row.get("src").and_then(|v| v.as_str()) {
                        Some(s) => s.to_string(),
                        None => continue,
                    };
                    let tgt = match row.get("tgt").and_then(|v| v.as_str()) {
                        Some(t) => t.to_string(),
                        None => continue,
                    };

                    let relation = GraphRelation {
                        source: src.clone(),
                        relation_type: rel_type,
                        target: tgt,
                        properties: HashMap::new(),
                    };

                    if let Some(&idx) = seen.get(&src) {
                        results[idx].relations.push(relation);
                    }
                }
            }
        }

        Ok(results)
    }

    async fn delete_entity(&self, name: &str) -> Result<()> {
        let cypher = "MATCH (e {name: $name}) DETACH DELETE e";
        self.execute_cypher(cypher, &json!({"name": name})).await?;
        debug!("Neptune graph: deleted entity '{name}'");
        Ok(())
    }

    async fn delete_relation(
        &self,
        source: &str,
        relation_type: &str,
        target: &str,
    ) -> Result<()> {
        let cypher = format!(
            "MATCH (s {{name: $source}})-[r:`{relation_type}`]->(t {{name: $target}}) DELETE r"
        );
        self.execute_cypher(
            &cypher,
            &json!({"source": source, "target": target}),
        )
        .await?;
        debug!("Neptune graph: deleted relation '{source}' -[{relation_type}]-> '{target}'");
        Ok(())
    }

    async fn get_entity(&self, name: &str) -> Result<Option<GraphEntity>> {
        let cypher =
            "MATCH (e {name: $name}) RETURN e.name AS name, labels(e)[0] AS entity_type LIMIT 1";
        let result = self
            .execute_cypher(cypher, &json!({"name": name}))
            .await?;

        let entity = result["results"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(Self::parse_entity);

        Ok(entity)
    }

    async fn get_relations(&self, entity_name: &str) -> Result<Vec<GraphRelation>> {
        let cypher = "MATCH (e {name: $name})-[r]-(other) \
                      RETURN type(r) AS rel_type, \
                             startNode(r).name AS src, \
                             endNode(r).name AS tgt";
        let result = self
            .execute_cypher(cypher, &json!({"name": entity_name}))
            .await?;

        let mut relations = Vec::new();
        if let Some(rows) = result["results"].as_array() {
            for row in rows {
                let rel_type = match row.get("rel_type").and_then(|v| v.as_str()) {
                    Some(t) => t.to_string(),
                    None => continue,
                };
                let source = match row.get("src").and_then(|v| v.as_str()) {
                    Some(s) => s.to_string(),
                    None => continue,
                };
                let target = match row.get("tgt").and_then(|v| v.as_str()) {
                    Some(t) => t.to_string(),
                    None => continue,
                };
                relations.push(GraphRelation {
                    source,
                    relation_type: rel_type,
                    target,
                    properties: HashMap::new(),
                });
            }
        }

        Ok(relations)
    }

    async fn reset(&self) -> Result<()> {
        let cypher = "MATCH (n) DETACH DELETE n";
        self.execute_cypher(cypher, &json!({})).await?;
        debug!("Neptune graph: reset all nodes and relations");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn _assert_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<NeptuneGraphStore>();
        assert_sync::<NeptuneGraphStore>();
    }

    fn make_test_config() -> GraphStoreConfig {
        let mut extra = HashMap::new();
        extra.insert(
            "access_key_id".to_string(),
            Value::String("AKIAIOSFODNN7EXAMPLE".to_string()),
        );
        extra.insert(
            "secret_access_key".to_string(),
            Value::String("wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".to_string()),
        );
        extra.insert(
            "region".to_string(),
            Value::String("us-west-2".to_string()),
        );
        extra.insert(
            "graph_id".to_string(),
            Value::String("g-12345".to_string()),
        );

        GraphStoreConfig {
            provider: "neptune".to_string(),
            url: "https://graph-123.us-west-2.neptune-graph.amazonaws.com".to_string(),
            extra,
            ..Default::default()
        }
    }

    #[test]
    fn test_neptune_graph_new_success() {
        let config = make_test_config();
        let store = NeptuneGraphStore::new(&config).unwrap();
        assert_eq!(store.region, "us-west-2");
        assert_eq!(store.graph_id, "g-12345");
        assert_eq!(
            store.base_url,
            "https://graph-123.us-west-2.neptune-graph.amazonaws.com"
        );
    }

    #[test]
    fn test_neptune_graph_new_empty_url() {
        let mut config = make_test_config();
        config.url = String::new();
        let result = NeptuneGraphStore::new(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_neptune_graph_new_missing_credentials() {
        // Save and clear env vars
        let had_key = std::env::var("AWS_ACCESS_KEY_ID").ok();
        let had_secret = std::env::var("AWS_SECRET_ACCESS_KEY").ok();
        unsafe {
            std::env::remove_var("AWS_ACCESS_KEY_ID");
            std::env::remove_var("AWS_SECRET_ACCESS_KEY");
        }

        let config = GraphStoreConfig {
            provider: "neptune".to_string(),
            url: "https://graph-123.us-east-1.neptune-graph.amazonaws.com".to_string(),
            ..Default::default()
        };
        let result = NeptuneGraphStore::new(&config);
        assert!(result.is_err());

        // Restore env vars
        unsafe {
            if let Some(k) = had_key {
                std::env::set_var("AWS_ACCESS_KEY_ID", k);
            }
            if let Some(s) = had_secret {
                std::env::set_var("AWS_SECRET_ACCESS_KEY", s);
            }
        }
    }

    #[test]
    fn test_neptune_graph_default_region() {
        let mut config = make_test_config();
        config.extra.remove("region");
        // Remove env vars too
        let had_region = std::env::var("AWS_REGION").ok();
        let had_default_region = std::env::var("AWS_DEFAULT_REGION").ok();
        unsafe {
            std::env::remove_var("AWS_REGION");
            std::env::remove_var("AWS_DEFAULT_REGION");
        }

        let store = NeptuneGraphStore::new(&config).unwrap();
        assert_eq!(store.region, "us-east-1");

        // Restore
        unsafe {
            if let Some(r) = had_region {
                std::env::set_var("AWS_REGION", r);
            }
            if let Some(r) = had_default_region {
                std::env::set_var("AWS_DEFAULT_REGION", r);
            }
        }
    }

    #[test]
    fn test_neptune_graph_default_graph_id() {
        let mut config = make_test_config();
        config.extra.remove("graph_id");
        let store = NeptuneGraphStore::new(&config).unwrap();
        assert_eq!(store.graph_id, "default");
    }

    #[test]
    fn test_build_entity_set_clause_with_properties() {
        let entity = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: {
                let mut m = HashMap::new();
                m.insert("role".to_string(), "engineer".to_string());
                m
            },
        };
        let clause = NeptuneGraphStore::build_entity_set_clause(&entity);
        assert!(clause.contains("e.`role` = $prop_0"));
        assert!(clause.contains("e.updated_at = $updated_at"));
    }

    #[test]
    fn test_build_entity_set_clause_empty_properties() {
        let entity = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: HashMap::new(),
        };
        let clause = NeptuneGraphStore::build_entity_set_clause(&entity);
        assert_eq!(clause, "SET e.updated_at = $updated_at");
    }

    #[test]
    fn test_build_relation_set_clause_with_properties() {
        let relation = GraphRelation {
            source: "A".to_string(),
            relation_type: "KNOWS".to_string(),
            target: "B".to_string(),
            properties: {
                let mut m = HashMap::new();
                m.insert("since".to_string(), "2024".to_string());
                m
            },
        };
        let clause = NeptuneGraphStore::build_relation_set_clause(&relation);
        assert!(clause.contains("r.`since` = $prop_0"));
        assert!(clause.contains("r.updated_at = $updated_at"));
    }

    #[test]
    fn test_build_entity_params() {
        let entity = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: {
                let mut m = HashMap::new();
                m.insert("role".to_string(), "engineer".to_string());
                m
            },
        };
        let params = NeptuneGraphStore::build_entity_params(&entity);
        assert_eq!(params["name"], "Alice");
        assert!(params["updated_at"].is_string());
        assert_eq!(params["prop_0"], "engineer");
    }

    #[test]
    fn test_build_relation_params() {
        let relation = GraphRelation {
            source: "A".to_string(),
            relation_type: "KNOWS".to_string(),
            target: "B".to_string(),
            properties: HashMap::new(),
        };
        let params = NeptuneGraphStore::build_relation_params(&relation);
        assert_eq!(params["source"], "A");
        assert_eq!(params["target"], "B");
        assert!(params["updated_at"].is_string());
    }

    #[test]
    fn test_parse_entity_valid() {
        let row = json!({
            "name": "Alice",
            "entity_type": "Person",
            "properties": {
                "role": "engineer"
            }
        });
        let entity = NeptuneGraphStore::parse_entity(&row).unwrap();
        assert_eq!(entity.name, "Alice");
        assert_eq!(entity.entity_type, "Person");
        assert_eq!(entity.properties.get("role").unwrap(), "engineer");
    }

    #[test]
    fn test_parse_entity_missing_name() {
        let row = json!({"entity_type": "Person"});
        assert!(NeptuneGraphStore::parse_entity(&row).is_none());
    }

    #[test]
    fn test_parse_entity_label_fallback() {
        let row = json!({
            "name": "Bob",
            "label": "Project"
        });
        let entity = NeptuneGraphStore::parse_entity(&row).unwrap();
        assert_eq!(entity.entity_type, "Project");
    }

    #[test]
    fn test_parse_entity_unknown_type() {
        let row = json!({"name": "X"});
        let entity = NeptuneGraphStore::parse_entity(&row).unwrap();
        assert_eq!(entity.entity_type, "Unknown");
    }

    /// Integration test: requires a real Neptune Analytics instance.
    #[tokio::test]
    #[ignore]
    async fn test_neptune_graph_integration() {
        let config = make_test_config();
        let store = NeptuneGraphStore::new(&config).unwrap();
        store.reset().await.unwrap();

        let alice = GraphEntity {
            name: "Alice".to_string(),
            entity_type: "Person".to_string(),
            properties: {
                let mut m = HashMap::new();
                m.insert("role".to_string(), "engineer".to_string());
                m
            },
        };
        store.add_entity(&alice).await.unwrap();

        let project = GraphEntity {
            name: "ProjectX".to_string(),
            entity_type: "Project".to_string(),
            properties: HashMap::new(),
        };
        store.add_entity(&project).await.unwrap();

        let rel = GraphRelation {
            source: "Alice".to_string(),
            relation_type: "WORKS_ON".to_string(),
            target: "ProjectX".to_string(),
            properties: HashMap::new(),
        };
        store.add_relation(&rel).await.unwrap();

        let found = store.get_entity("Alice").await.unwrap();
        assert!(found.is_some());

        let rels = store.get_relations("Alice").await.unwrap();
        assert!(!rels.is_empty());

        let results = store.search("Alice", 2).await.unwrap();
        assert!(!results.is_empty());

        store
            .delete_relation("Alice", "WORKS_ON", "ProjectX")
            .await
            .unwrap();
        store.delete_entity("Alice").await.unwrap();
        store.reset().await.unwrap();
    }
}
