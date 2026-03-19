use std::collections::HashMap;
use std::sync::RwLock;

use memorus_core::config::VectorStoreConfig;
use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::VectorStore;

type Constructor = Box<dyn Fn(&VectorStoreConfig) -> Result<Box<dyn VectorStore>> + Send + Sync>;

pub struct VectorStoreFactory {
    registry: RwLock<HashMap<String, Constructor>>,
}

impl VectorStoreFactory {
    pub fn new() -> Self {
        let factory = Self {
            registry: RwLock::new(HashMap::new()),
        };
        #[cfg(feature = "sqlite")]
        factory.register("sqlite", |config| {
            Ok(Box::new(
                crate::vector::sqlite::SqliteVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "qdrant")]
        factory.register("qdrant", |config| {
            Ok(Box::new(
                crate::vector::qdrant::QdrantVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "chroma")]
        factory.register("chroma", |config| {
            Ok(Box::new(
                crate::vector::chroma::ChromaVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "pinecone")]
        factory.register("pinecone", |config| {
            Ok(Box::new(
                crate::vector::pinecone::PineconeVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "weaviate")]
        factory.register("weaviate", |config| {
            Ok(Box::new(
                crate::vector::weaviate::WeaviateVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "pgvector")]
        factory.register("pgvector", |config| {
            Ok(Box::new(
                crate::vector::pgvector::PgVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "azure-mysql")]
        factory.register("azure-mysql", |config| {
            Ok(Box::new(
                crate::vector::azure_mysql::AzureMysqlVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "milvus")]
        factory.register("milvus", |config| {
            Ok(Box::new(
                crate::vector::milvus::MilvusVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "mongodb")]
        factory.register("mongodb", |config| {
            Ok(Box::new(
                crate::vector::mongodb::MongoVectorStore::new(config)?,
            ))
        });
        #[cfg(any(feature = "redis", feature = "valkey"))]
        factory.register("redis", |config| {
            Ok(Box::new(
                crate::vector::redis::RedisVectorStore::new_sync(config)?,
            ))
        });
        #[cfg(feature = "valkey")]
        factory.register("valkey", |config| {
            Ok(Box::new(
                crate::vector::redis::RedisVectorStore::new_sync(config)?,
            ))
        });
        #[cfg(feature = "elasticsearch")]
        factory.register("elasticsearch", |config| {
            Ok(Box::new(
                crate::vector::elasticsearch::ElasticsearchVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "opensearch")]
        factory.register("opensearch", |config| {
            Ok(Box::new(
                crate::vector::opensearch::OpenSearchVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "supabase")]
        factory.register("supabase", |config| {
            Ok(Box::new(
                crate::vector::supabase::SupabaseVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "azure-ai-search")]
        factory.register("azure-ai-search", |config| {
            Ok(Box::new(
                crate::vector::azure_ai_search::AzureAiSearchVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "databricks")]
        factory.register("databricks", |config| {
            Ok(Box::new(
                crate::vector::databricks::DatabricksVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "upstash")]
        factory.register("upstash", |config| {
            Ok(Box::new(
                crate::vector::upstash::UpstashVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "neptune")]
        factory.register("neptune", |config| {
            Ok(Box::new(
                crate::vector::neptune::NeptuneVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "vertex-ai")]
        factory.register("vertex-ai", |config| {
            Ok(Box::new(
                crate::vector::vertex_ai::VertexAiVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "baidu")]
        factory.register("baidu", |config| {
            Ok(Box::new(
                crate::vector::baidu::BaiduVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "s3-vectors")]
        factory.register("s3-vectors", |config| {
            Ok(Box::new(
                crate::vector::s3_vectors::S3VectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "faiss")]
        factory.register("faiss", |config| {
            Ok(Box::new(
                crate::vector::faiss_store::FaissVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "lancedb")]
        factory.register("lancedb", |config| {
            Ok(Box::new(
                crate::vector::lancedb_store::LanceDbVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "hnsw")]
        factory.register("hnsw", |config| {
            Ok(Box::new(
                crate::vector::hnsw_store::HnswVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "cassandra")]
        factory.register("cassandra", |config| {
            Ok(Box::new(
                crate::vector::cassandra::CassandraVectorStore::new(config)?,
            ))
        });
        #[cfg(feature = "cassandra")]
        factory.register("scylladb", |config| {
            Ok(Box::new(
                crate::vector::cassandra::CassandraVectorStore::new(config)?,
            ))
        });
        factory
    }

    pub fn create(
        &self,
        provider: &str,
        config: &VectorStoreConfig,
    ) -> Result<Box<dyn VectorStore>> {
        let registry = self
            .registry
            .read()
            .map_err(|e| MemoryError::StorageError {
                message: format!("Failed to read registry: {e}"),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;
        let constructor =
            registry
                .get(provider)
                .ok_or_else(|| MemoryError::ConfigError {
                    message: format!(
                        "Unknown vector store provider: '{}'. Available: {:?}",
                        provider,
                        registry.keys().collect::<Vec<_>>()
                    ),
                })?;
        constructor(config)
    }

    pub fn register<F>(&self, name: &str, constructor: F)
    where
        F: Fn(&VectorStoreConfig) -> Result<Box<dyn VectorStore>> + Send + Sync + 'static,
    {
        self.registry
            .write()
            .expect("Failed to write to registry")
            .insert(name.to_string(), Box::new(constructor));
    }

    pub fn available_providers(&self) -> Vec<String> {
        self.registry
            .read()
            .expect("Failed to read registry")
            .keys()
            .cloned()
            .collect()
    }
}

impl Default for VectorStoreFactory {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_factory_new() {
        let factory = VectorStoreFactory::new();
        #[cfg(feature = "sqlite")]
        assert!(factory.available_providers().contains(&"sqlite".to_string()));
        #[cfg(not(feature = "sqlite"))]
        assert!(factory.available_providers().is_empty());
    }

    #[test]
    fn test_factory_unknown_provider() {
        let factory = VectorStoreFactory::new();
        let config = VectorStoreConfig {
            provider: "nonexistent".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: HashMap::new(),
        };
        let result = factory.create("nonexistent", &config);
        assert!(result.is_err());
    }

    #[test]
    fn test_factory_register_and_create() {
        // This test verifies the registration mechanism works
        let factory = VectorStoreFactory::new();
        #[cfg(feature = "sqlite")]
        assert!(!factory.available_providers().is_empty());
        #[cfg(not(feature = "sqlite"))]
        assert!(factory.available_providers().is_empty());

        // Verify unknown provider returns error
        let config = VectorStoreConfig {
            provider: "test".to_string(),
            collection_name: "test".to_string(),
            url: None,
            api_key: None,
            path: None,
            embedding_dims: None,
            extra: HashMap::new(),
        };
        assert!(factory.create("test", &config).is_err());
    }
}
