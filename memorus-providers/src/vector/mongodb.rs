//! MongoDB VectorStore implementation via Atlas Vector Search.
//!
//! Uses the official `mongodb` Rust driver to connect to a MongoDB instance.
//! Vector search leverages `$vectorSearch` aggregation pipeline (requires
//! MongoDB Atlas with Vector Search index or compatible setup).
//!
//! # Document Schema
//!
//! Each document contains:
//! - `_id` — String UUID primary key
//! - `vector` — Array of f64 (stored as BSON doubles)
//! - `payload` — Embedded BSON document with metadata
//! - `dimension` — Integer storing the vector dimension (for col_info)

use async_trait::async_trait;
use mongodb::bson::{doc, Bson, Document};
use mongodb::options::ClientOptions;
use mongodb::{Client, Collection};
use serde_json::Value;
use tokio_stream::StreamExt;
use tracing::{debug, warn};

use memorus_core::config::VectorStoreConfig;
use memorus_core::error::{MemoryError, Result};
use memorus_core::filter::{CompareOp, FilterExpression};
use memorus_core::traits::vector_store::{
    CollectionInfo, Payload, VectorRecord, VectorSearchResult, VectorStore,
};

const DEFAULT_MONGO_URL: &str = "mongodb://localhost:27017";
const DEFAULT_DATABASE: &str = "memorus";

/// MongoDB-backed VectorStore using Atlas Vector Search.
pub struct MongoVectorStore {
    client: Client,
    database: String,
}

impl MongoVectorStore {
    /// Create a new MongoVectorStore from the given config.
    ///
    /// Config fields used:
    /// - `url`: MongoDB connection string (default `mongodb://localhost:27017`)
    /// - `extra["database"]`: database name (default `"memorus"`)
    pub fn new(config: &VectorStoreConfig) -> Result<Self> {
        let url = config
            .url
            .as_deref()
            .unwrap_or(DEFAULT_MONGO_URL)
            .to_string();

        let database = config
            .extra
            .get("database")
            .and_then(|v| v.as_str())
            .unwrap_or(DEFAULT_DATABASE)
            .to_string();

        // Build client options from the URL synchronously.
        // mongodb v3 ClientOptions::parse is async; we use block_in_place
        // for the synchronous factory constructor.
        let options = tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(async {
                ClientOptions::parse(&url).await
            })
        })
        .map_err(|e| MemoryError::ConfigError {
            message: format!("Failed to parse MongoDB URL: {e}"),
        })?;

        let client = Client::with_options(options).map_err(|e| MemoryError::ConfigError {
            message: format!("Failed to create MongoDB client: {e}"),
        })?;

        Ok(Self { client, database })
    }

    /// Get a typed collection handle.
    fn collection(&self, name: &str) -> Collection<Document> {
        self.client.database(&self.database).collection(name)
    }

    /// Convert a Payload (HashMap<String, Value>) to a BSON Document.
    fn payload_to_doc(payload: &Payload) -> Document {
        let mut doc = Document::new();
        for (k, v) in payload {
            doc.insert(k.clone(), json_to_bson(v));
        }
        doc
    }

    /// Convert a BSON Document back to a Payload.
    fn doc_to_payload(doc: &Document) -> Payload {
        let mut payload = Payload::new();
        for (k, v) in doc {
            payload.insert(k.clone(), bson_to_json(v));
        }
        payload
    }

    /// Build the vector search index name for a collection.
    fn index_name(col: &str) -> String {
        format!("{col}_vector_index")
    }
}

// ======================================================================
// JSON <-> BSON conversion helpers
// ======================================================================

/// Convert serde_json::Value to BSON.
fn json_to_bson(value: &Value) -> Bson {
    match value {
        Value::Null => Bson::Null,
        Value::Bool(b) => Bson::Boolean(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Bson::Int64(i)
            } else if let Some(f) = n.as_f64() {
                Bson::Double(f)
            } else {
                Bson::String(n.to_string())
            }
        }
        Value::String(s) => Bson::String(s.clone()),
        Value::Array(arr) => {
            Bson::Array(arr.iter().map(json_to_bson).collect())
        }
        Value::Object(map) => {
            let mut doc = Document::new();
            for (k, v) in map {
                doc.insert(k.clone(), json_to_bson(v));
            }
            Bson::Document(doc)
        }
    }
}

/// Convert BSON to serde_json::Value.
fn bson_to_json(bson: &Bson) -> Value {
    match bson {
        Bson::Null => Value::Null,
        Bson::Boolean(b) => Value::Bool(*b),
        Bson::Int32(i) => Value::Number((*i as i64).into()),
        Bson::Int64(i) => Value::Number((*i).into()),
        Bson::Double(f) => serde_json::Number::from_f64(*f)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        Bson::String(s) => Value::String(s.clone()),
        Bson::Array(arr) => Value::Array(arr.iter().map(bson_to_json).collect()),
        Bson::Document(doc) => {
            let map: serde_json::Map<String, Value> = doc
                .iter()
                .map(|(k, v)| (k.clone(), bson_to_json(v)))
                .collect();
            Value::Object(map)
        }
        // For other BSON types, convert to string
        other => Value::String(other.to_string()),
    }
}

// ======================================================================
// FilterExpression -> MongoDB doc!{} translation
// ======================================================================

/// Translate a `FilterExpression` tree into a MongoDB query document.
pub fn filter_to_mongo(filter: &FilterExpression) -> Result<Document> {
    match filter {
        FilterExpression::And(exprs) => {
            if exprs.is_empty() {
                return Ok(Document::new());
            }
            let parts: Vec<Bson> = exprs
                .iter()
                .map(|e| filter_to_mongo(e).map(Bson::Document))
                .collect::<Result<_>>()?;
            Ok(doc! { "$and": parts })
        }
        FilterExpression::Or(exprs) => {
            if exprs.is_empty() {
                return Ok(Document::new());
            }
            let parts: Vec<Bson> = exprs
                .iter()
                .map(|e| filter_to_mongo(e).map(Bson::Document))
                .collect::<Result<_>>()?;
            Ok(doc! { "$or": parts })
        }
        FilterExpression::Not(expr) => {
            let inner = filter_to_mongo(expr)?;
            Ok(doc! { "$nor": [inner] })
        }
        FilterExpression::Comparison { field, op, value } => {
            comparison_to_mongo(field, op, value)
        }
    }
}

/// Translate a single comparison to a MongoDB query document fragment.
fn comparison_to_mongo(field: &str, op: &CompareOp, value: &Value) -> Result<Document> {
    let field_path = format!("payload.{field}");
    let bson_val = json_to_bson(value);

    match op {
        CompareOp::Eq => Ok(doc! { &field_path: bson_val }),
        CompareOp::Ne => Ok(doc! { &field_path: { "$ne": bson_val } }),
        CompareOp::Gt => Ok(doc! { &field_path: { "$gt": bson_val } }),
        CompareOp::Gte => Ok(doc! { &field_path: { "$gte": bson_val } }),
        CompareOp::Lt => Ok(doc! { &field_path: { "$lt": bson_val } }),
        CompareOp::Lte => Ok(doc! { &field_path: { "$lte": bson_val } }),
        CompareOp::In => {
            let arr = match value {
                Value::Array(a) => a.iter().map(json_to_bson).collect::<Vec<_>>(),
                _ => {
                    return Err(MemoryError::FilterError {
                        message: format!("Expected array for In operator, got: {value}"),
                    })
                }
            };
            Ok(doc! { &field_path: { "$in": arr } })
        }
        CompareOp::Nin => {
            let arr = match value {
                Value::Array(a) => a.iter().map(json_to_bson).collect::<Vec<_>>(),
                _ => {
                    return Err(MemoryError::FilterError {
                        message: format!("Expected array for Nin operator, got: {value}"),
                    })
                }
            };
            Ok(doc! { &field_path: { "$nin": arr } })
        }
        CompareOp::Contains => {
            let pattern = match value {
                Value::String(s) => regex_escape(s),
                other => regex_escape(&other.to_string()),
            };
            Ok(doc! { &field_path: { "$regex": pattern } })
        }
        CompareOp::IContains => {
            let pattern = match value {
                Value::String(s) => regex_escape(s),
                other => regex_escape(&other.to_string()),
            };
            Ok(doc! { &field_path: { "$regex": pattern, "$options": "i" } })
        }
    }
}

/// Escape special regex characters in a string.
fn regex_escape(s: &str) -> String {
    let special = r"\.+*?^${}()|[]";
    let mut escaped = String::with_capacity(s.len());
    for c in s.chars() {
        if special.contains(c) {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    escaped
}

// ======================================================================
// VectorStore trait implementation
// ======================================================================

#[async_trait]
impl VectorStore for MongoVectorStore {
    async fn create_col(&self, name: &str, dimension: usize) -> Result<()> {
        let db = self.client.database(&self.database);

        // Create the collection (no-op if exists)
        db.create_collection(name).await.map_err(|e| {
            // Ignore "NamespaceExists" error
            if e.to_string().contains("NamespaceExists") || e.to_string().contains("already exists")
            {
                return MemoryError::StorageError {
                    message: String::new(),
                    source: Box::new(std::io::Error::other("already exists")),
                };
            }
            MemoryError::StorageError {
                message: format!("MongoDB create collection '{name}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            }
        }).or_else(|e| {
            if e.to_string().is_empty() || e.to_string().contains("already exists") {
                Ok(())
            } else {
                Err(e)
            }
        })?;

        // Create Atlas Vector Search index via command
        // Note: This requires Atlas M10+ or a compatible environment.
        // On community edition, this will fail silently.
        let index_name = Self::index_name(name);
        let create_index_cmd = doc! {
            "createSearchIndexes": name,
            "indexes": [{
                "name": &index_name,
                "type": "vectorSearch",
                "definition": {
                    "fields": [{
                        "type": "vector",
                        "path": "vector",
                        "numDimensions": dimension as i32,
                        "similarity": "cosine"
                    }]
                }
            }]
        };

        match db.run_command(create_index_cmd).await {
            Ok(_) => {
                debug!("MongoDB: created vector search index '{index_name}' on '{name}'");
            }
            Err(e) => {
                // Vector search index creation may fail on community edition
                // or if the index already exists. Log and continue.
                warn!(
                    "MongoDB: vector search index creation for '{name}' returned: {e} \
                     (may require Atlas or index already exists)"
                );
            }
        }

        // Store dimension metadata as a special document
        let col = self.collection(name);
        let meta_doc = doc! {
            "_id": "__memorus_meta__",
            "dimension": dimension as i64,
        };
        // Upsert metadata
        col.replace_one(doc! { "_id": "__memorus_meta__" }, &meta_doc)
            .upsert(true)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("MongoDB: failed to store dimension metadata: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        debug!("MongoDB: created collection '{name}' with dimension {dimension}");
        Ok(())
    }

    async fn insert(
        &self,
        col: &str,
        vectors: &[Vec<f32>],
        payloads: &[Payload],
    ) -> Result<Vec<String>> {
        if vectors.is_empty() {
            return Ok(vec![]);
        }

        let collection = self.collection(col);
        let mut docs = Vec::with_capacity(vectors.len());
        let mut ids = Vec::with_capacity(vectors.len());

        for (vec, payload) in vectors.iter().zip(payloads.iter()) {
            let id = uuid::Uuid::new_v4().to_string();
            let vector_bson: Vec<Bson> = vec.iter().map(|f| Bson::Double(*f as f64)).collect();
            let payload_doc = Self::payload_to_doc(payload);

            let doc = doc! {
                "_id": &id,
                "vector": vector_bson,
                "payload": payload_doc,
            };
            docs.push(doc);
            ids.push(id);
        }

        collection
            .insert_many(docs)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("MongoDB insert into '{col}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        debug!("MongoDB: inserted {} vectors into '{col}'", ids.len());
        Ok(ids)
    }

    async fn search(
        &self,
        col: &str,
        query: &[f32],
        limit: usize,
        filters: Option<&FilterExpression>,
    ) -> Result<Vec<VectorSearchResult>> {
        let collection = self.collection(col);
        let query_vec: Vec<f64> = query.iter().map(|f| *f as f64).collect();
        let index_name = Self::index_name(col);

        // Build $vectorSearch stage
        let mut vector_search_doc = doc! {
            "index": &index_name,
            "path": "vector",
            "queryVector": &query_vec,
            "numCandidates": (limit * 10) as i64,
            "limit": limit as i64,
        };

        // Add filter if present
        if let Some(filter) = filters {
            let filter_doc = filter_to_mongo(filter)?;
            if !filter_doc.is_empty() {
                vector_search_doc.insert("filter", filter_doc);
            }
        }

        let pipeline = vec![
            doc! { "$vectorSearch": vector_search_doc },
            doc! { "$addFields": { "score": { "$meta": "vectorSearchScore" } } },
            doc! { "$project": { "_id": 1, "score": 1, "payload": 1 } },
        ];

        let mut cursor = collection
            .aggregate(pipeline)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("MongoDB search in '{col}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        let mut results = Vec::new();
        while let Some(doc_result) = cursor.next().await {
            let doc = doc_result.map_err(|e| MemoryError::StorageError {
                message: format!("MongoDB cursor error: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

            let id = doc
                .get_str("_id")
                .unwrap_or_default()
                .to_string();
            let score = doc.get_f64("score").unwrap_or(0.0);
            let payload = doc
                .get_document("payload")
                .map(Self::doc_to_payload)
                .unwrap_or_default();

            results.push(VectorSearchResult {
                id,
                score,
                payload,
            });
        }

        Ok(results)
    }

    async fn delete(&self, col: &str, ids: &[String]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }

        let collection = self.collection(col);
        let id_bson: Vec<Bson> = ids.iter().map(|id| Bson::String(id.clone())).collect();
        let filter = doc! { "_id": { "$in": id_bson } };

        collection
            .delete_many(filter)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("MongoDB delete from '{col}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        debug!("MongoDB: deleted {} vectors from '{col}'", ids.len());
        Ok(())
    }

    async fn update(
        &self,
        col: &str,
        id: &str,
        vector: Option<&[f32]>,
        payload: Option<&Payload>,
    ) -> Result<()> {
        let collection = self.collection(col);
        let filter = doc! { "_id": id };

        let mut update_doc = Document::new();
        if let Some(vec) = vector {
            let vector_bson: Vec<Bson> = vec.iter().map(|f| Bson::Double(*f as f64)).collect();
            update_doc.insert("vector", vector_bson);
        }
        if let Some(p) = payload {
            update_doc.insert("payload", Self::payload_to_doc(p));
        }

        if update_doc.is_empty() {
            return Ok(());
        }

        collection
            .update_one(filter, doc! { "$set": update_doc })
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("MongoDB update '{id}' in '{col}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        debug!("MongoDB: updated vector '{id}' in '{col}'");
        Ok(())
    }

    async fn get(&self, col: &str, id: &str) -> Result<Option<VectorRecord>> {
        let collection = self.collection(col);
        let filter = doc! { "_id": id };

        let doc = collection
            .find_one(filter)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("MongoDB get '{id}' from '{col}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        Ok(doc.map(|d| doc_to_vector_record(&d)))
    }

    async fn list(
        &self,
        col: &str,
        filters: Option<&FilterExpression>,
        limit: Option<usize>,
    ) -> Result<Vec<VectorRecord>> {
        let collection = self.collection(col);

        let query = match filters {
            Some(f) => {
                let mut q = filter_to_mongo(f)?;
                // Exclude metadata document
                q.insert("_id", doc! { "$ne": "__memorus_meta__" });
                q
            }
            None => doc! { "_id": { "$ne": "__memorus_meta__" } },
        };

        let effective_limit = limit.unwrap_or(1000) as i64;

        let mut cursor = collection
            .find(query)
            .limit(effective_limit)
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("MongoDB list from '{col}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        let mut records = Vec::new();
        while let Some(doc_result) = cursor.next().await {
            let doc = doc_result.map_err(|e| MemoryError::StorageError {
                message: format!("MongoDB cursor error: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;
            records.push(doc_to_vector_record(&doc));
        }

        Ok(records)
    }

    async fn list_cols(&self) -> Result<Vec<String>> {
        let db = self.client.database(&self.database);
        let names = db
            .list_collection_names()
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("MongoDB list collections: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;
        Ok(names)
    }

    async fn delete_col(&self, name: &str) -> Result<()> {
        let collection = self.collection(name);
        collection.drop().await.map_err(|e| {
            warn!("MongoDB: drop collection '{name}' error: {e}");
            MemoryError::StorageError {
                message: format!("MongoDB drop collection '{name}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            }
        })?;
        debug!("MongoDB: dropped collection '{name}'");
        Ok(())
    }

    async fn col_info(&self, name: &str) -> Result<CollectionInfo> {
        let collection = self.collection(name);

        // Get dimension from metadata document
        let meta = collection
            .find_one(doc! { "_id": "__memorus_meta__" })
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("MongoDB col_info '{name}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        let dimension = meta
            .as_ref()
            .and_then(|d| d.get_i64("dimension").ok())
            .unwrap_or(0) as usize;

        // Count documents (excluding metadata doc)
        let count = collection
            .count_documents(doc! { "_id": { "$ne": "__memorus_meta__" } })
            .await
            .map_err(|e| MemoryError::StorageError {
                message: format!("MongoDB count '{name}': {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;

        Ok(CollectionInfo {
            name: name.to_string(),
            dimension,
            count,
        })
    }

    async fn reset(&self) -> Result<()> {
        let cols = self.list_cols().await?;
        for col in &cols {
            self.delete_col(col).await?;
        }
        debug!("MongoDB: reset - dropped {} collections", cols.len());
        Ok(())
    }
}

/// Convert a MongoDB Document to a VectorRecord.
fn doc_to_vector_record(doc: &Document) -> VectorRecord {
    let id = doc
        .get_str("_id")
        .unwrap_or_default()
        .to_string();

    let vector = doc.get_array("vector").ok().map(|arr| {
        arr.iter()
            .filter_map(|b| match b {
                Bson::Double(f) => Some(*f as f32),
                Bson::Int32(i) => Some(*i as f32),
                Bson::Int64(i) => Some(*i as f32),
                _ => None,
            })
            .collect()
    });

    let payload = doc
        .get_document("payload")
        .map(MongoVectorStore::doc_to_payload)
        .unwrap_or_default();

    VectorRecord {
        id,
        vector,
        payload,
    }
}

// ======================================================================
// Unit tests for filter translation
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_eq_string() {
        let f = FilterExpression::Comparison {
            field: "user_id".to_string(),
            op: CompareOp::Eq,
            value: Value::String("u1".to_string()),
        };
        let doc = filter_to_mongo(&f).unwrap();
        assert_eq!(doc, doc! { "payload.user_id": "u1" });
    }

    #[test]
    fn test_eq_number() {
        let f = FilterExpression::Comparison {
            field: "score".to_string(),
            op: CompareOp::Eq,
            value: json!(42),
        };
        let doc = filter_to_mongo(&f).unwrap();
        assert_eq!(doc, doc! { "payload.score": 42_i64 });
    }

    #[test]
    fn test_ne() {
        let f = FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::Ne,
            value: Value::String("deleted".to_string()),
        };
        let doc = filter_to_mongo(&f).unwrap();
        assert_eq!(doc, doc! { "payload.status": { "$ne": "deleted" } });
    }

    #[test]
    fn test_gt() {
        let f = FilterExpression::Comparison {
            field: "age".to_string(),
            op: CompareOp::Gt,
            value: json!(18),
        };
        let doc = filter_to_mongo(&f).unwrap();
        assert_eq!(doc, doc! { "payload.age": { "$gt": 18_i64 } });
    }

    #[test]
    fn test_gte() {
        let f = FilterExpression::Comparison {
            field: "age".to_string(),
            op: CompareOp::Gte,
            value: json!(18),
        };
        let doc = filter_to_mongo(&f).unwrap();
        assert_eq!(doc, doc! { "payload.age": { "$gte": 18_i64 } });
    }

    #[test]
    fn test_lt() {
        let f = FilterExpression::Comparison {
            field: "age".to_string(),
            op: CompareOp::Lt,
            value: json!(18),
        };
        let doc = filter_to_mongo(&f).unwrap();
        assert_eq!(doc, doc! { "payload.age": { "$lt": 18_i64 } });
    }

    #[test]
    fn test_lte() {
        let f = FilterExpression::Comparison {
            field: "age".to_string(),
            op: CompareOp::Lte,
            value: json!(18),
        };
        let doc = filter_to_mongo(&f).unwrap();
        assert_eq!(doc, doc! { "payload.age": { "$lte": 18_i64 } });
    }

    #[test]
    fn test_in() {
        let f = FilterExpression::Comparison {
            field: "status".to_string(),
            op: CompareOp::In,
            value: json!(["active", "pending"]),
        };
        let doc = filter_to_mongo(&f).unwrap();
        assert_eq!(
            doc,
            doc! { "payload.status": { "$in": ["active", "pending"] } }
        );
    }

    #[test]
    fn test_nin() {
        let f = FilterExpression::Comparison {
            field: "id".to_string(),
            op: CompareOp::Nin,
            value: json!([1, 2, 3]),
        };
        let doc = filter_to_mongo(&f).unwrap();
        assert_eq!(
            doc,
            doc! { "payload.id": { "$nin": [1_i64, 2_i64, 3_i64] } }
        );
    }

    #[test]
    fn test_contains_regex() {
        let f = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::Contains,
            value: Value::String("test".to_string()),
        };
        let doc = filter_to_mongo(&f).unwrap();
        assert_eq!(doc, doc! { "payload.name": { "$regex": "test" } });
    }

    #[test]
    fn test_icontains_regex() {
        let f = FilterExpression::Comparison {
            field: "name".to_string(),
            op: CompareOp::IContains,
            value: Value::String("TEST".to_string()),
        };
        let doc = filter_to_mongo(&f).unwrap();
        assert_eq!(
            doc,
            doc! { "payload.name": { "$regex": "TEST", "$options": "i" } }
        );
    }

    #[test]
    fn test_and() {
        let f = FilterExpression::And(vec![
            FilterExpression::Comparison {
                field: "a".to_string(),
                op: CompareOp::Eq,
                value: json!(1),
            },
            FilterExpression::Comparison {
                field: "b".to_string(),
                op: CompareOp::Gt,
                value: json!(2),
            },
        ]);
        let doc = filter_to_mongo(&f).unwrap();
        assert!(doc.contains_key("$and"));
    }

    #[test]
    fn test_or() {
        let f = FilterExpression::Or(vec![
            FilterExpression::Comparison {
                field: "x".to_string(),
                op: CompareOp::Eq,
                value: json!(1),
            },
            FilterExpression::Comparison {
                field: "y".to_string(),
                op: CompareOp::Eq,
                value: json!(2),
            },
        ]);
        let doc = filter_to_mongo(&f).unwrap();
        assert!(doc.contains_key("$or"));
    }

    #[test]
    fn test_not() {
        let f = FilterExpression::Not(Box::new(FilterExpression::Comparison {
            field: "active".to_string(),
            op: CompareOp::Eq,
            value: json!(true),
        }));
        let doc = filter_to_mongo(&f).unwrap();
        assert!(doc.contains_key("$nor"));
    }

    #[test]
    fn test_nested() {
        let f = FilterExpression::And(vec![
            FilterExpression::Or(vec![
                FilterExpression::Comparison {
                    field: "score".to_string(),
                    op: CompareOp::Gte,
                    value: json!(80),
                },
                FilterExpression::Comparison {
                    field: "vip".to_string(),
                    op: CompareOp::Eq,
                    value: json!(true),
                },
            ]),
            FilterExpression::Not(Box::new(FilterExpression::Comparison {
                field: "banned".to_string(),
                op: CompareOp::Eq,
                value: json!(true),
            })),
        ]);
        let doc = filter_to_mongo(&f).unwrap();
        assert!(doc.contains_key("$and"));
    }

    #[test]
    fn test_empty_and() {
        let f = FilterExpression::And(vec![]);
        let doc = filter_to_mongo(&f).unwrap();
        assert!(doc.is_empty());
    }

    #[test]
    fn test_empty_or() {
        let f = FilterExpression::Or(vec![]);
        let doc = filter_to_mongo(&f).unwrap();
        assert!(doc.is_empty());
    }

    #[test]
    fn test_in_with_non_array_error() {
        let f = FilterExpression::Comparison {
            field: "x".to_string(),
            op: CompareOp::In,
            value: json!(42),
        };
        let result = filter_to_mongo(&f);
        assert!(result.is_err());
    }

    #[test]
    fn test_json_to_bson_roundtrip() {
        let val = json!({
            "name": "test",
            "count": 42,
            "active": true,
            "tags": ["a", "b"],
            "nested": { "key": "value" }
        });
        let bson = json_to_bson(&val);
        let back = bson_to_json(&bson);
        assert_eq!(val, back);
    }

    #[test]
    fn test_regex_escape() {
        assert_eq!(regex_escape("hello"), "hello");
        assert_eq!(regex_escape("a.b"), "a\\.b");
        assert_eq!(regex_escape("a+b*c"), "a\\+b\\*c");
    }
}

// ======================================================================
// Integration tests (require running MongoDB instance)
// ======================================================================

#[cfg(test)]
mod integration_tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;

    fn make_test_store() -> Option<MongoVectorStore> {
        let url = std::env::var("MONGODB_URL").ok()?;
        let config = VectorStoreConfig {
            provider: "mongodb".to_string(),
            url: Some(url),
            api_key: None,
            collection_name: "test".to_string(),
            embedding_dims: None,
            path: None,
            extra: {
                let mut m = HashMap::new();
                m.insert(
                    "database".to_string(),
                    Value::String("memorus_test".to_string()),
                );
                m
            },
        };
        MongoVectorStore::new(&config).ok()
    }

    fn test_col() -> String {
        format!(
            "test_{}",
            uuid::Uuid::new_v4().to_string().replace('-', "")
        )
    }

    #[tokio::test]
    #[ignore = "requires running MongoDB instance (set MONGODB_URL)"]
    async fn test_mongo_crud() {
        let store = make_test_store().expect("MONGODB_URL not set");
        let col = test_col();

        // Create
        store.create_col(&col, 3).await.unwrap();

        // Insert
        let vecs = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let payloads = vec![
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), Value::String("red".to_string()));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), Value::String("blue".to_string()));
                p
            },
        ];
        let ids = store.insert(&col, &vecs, &payloads).await.unwrap();
        assert_eq!(ids.len(), 2);

        // Get
        let record = store.get(&col, &ids[0]).await.unwrap();
        assert!(record.is_some());
        let rec = record.unwrap();
        assert_eq!(
            rec.payload.get("color"),
            Some(&Value::String("red".to_string()))
        );

        // Update payload
        let mut new_payload = Payload::new();
        new_payload.insert("color".to_string(), Value::String("green".to_string()));
        store
            .update(&col, &ids[0], None, Some(&new_payload))
            .await
            .unwrap();
        let updated = store.get(&col, &ids[0]).await.unwrap().unwrap();
        assert_eq!(
            updated.payload.get("color"),
            Some(&Value::String("green".to_string()))
        );

        // Delete
        store
            .delete(&col, &ids[0..1].to_vec())
            .await
            .unwrap();
        let deleted = store.get(&col, &ids[0]).await.unwrap();
        assert!(deleted.is_none());

        // Cleanup
        store.delete_col(&col).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires running MongoDB instance (set MONGODB_URL)"]
    async fn test_mongo_list_and_col_info() {
        let store = make_test_store().expect("MONGODB_URL not set");
        let col = test_col();

        store.create_col(&col, 4).await.unwrap();

        let vecs = vec![vec![1.0, 0.0, 0.0, 0.0]];
        let payloads = vec![Payload::new()];
        store.insert(&col, &vecs, &payloads).await.unwrap();

        // Col info
        let info = store.col_info(&col).await.unwrap();
        assert_eq!(info.name, col);
        assert_eq!(info.dimension, 4);
        assert_eq!(info.count, 1);

        // List cols
        let cols = store.list_cols().await.unwrap();
        assert!(cols.contains(&col));

        // List records
        let records = store.list(&col, None, None).await.unwrap();
        assert_eq!(records.len(), 1);

        // Cleanup
        store.delete_col(&col).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires running MongoDB instance (set MONGODB_URL)"]
    async fn test_mongo_empty_insert() {
        let store = make_test_store().expect("MONGODB_URL not set");
        let col = test_col();
        store.create_col(&col, 3).await.unwrap();

        let ids = store.insert(&col, &[], &[]).await.unwrap();
        assert!(ids.is_empty());

        store.delete_col(&col).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires running MongoDB instance (set MONGODB_URL)"]
    async fn test_mongo_reset() {
        let store = make_test_store().expect("MONGODB_URL not set");
        let col1 = test_col();
        let col2 = test_col();

        store.create_col(&col1, 3).await.unwrap();
        store.create_col(&col2, 3).await.unwrap();

        store.reset().await.unwrap();

        let cols = store.list_cols().await.unwrap();
        assert!(!cols.contains(&col1));
        assert!(!cols.contains(&col2));
    }

    #[tokio::test]
    #[ignore = "requires running MongoDB instance (set MONGODB_URL)"]
    async fn test_mongo_filter_list() {
        let store = make_test_store().expect("MONGODB_URL not set");
        let col = test_col();

        store.create_col(&col, 3).await.unwrap();

        let vecs = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let payloads = vec![
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), Value::String("red".to_string()));
                p.insert("score".to_string(), json!(90));
                p
            },
            {
                let mut p = Payload::new();
                p.insert("color".to_string(), Value::String("blue".to_string()));
                p.insert("score".to_string(), json!(70));
                p
            },
        ];
        store.insert(&col, &vecs, &payloads).await.unwrap();

        // Filter by color
        let filter = FilterExpression::Comparison {
            field: "color".to_string(),
            op: CompareOp::Eq,
            value: Value::String("red".to_string()),
        };
        let records = store.list(&col, Some(&filter), None).await.unwrap();
        assert_eq!(records.len(), 1);

        // Cleanup
        store.delete_col(&col).await.unwrap();
    }
}
