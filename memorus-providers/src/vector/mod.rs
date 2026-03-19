pub mod factory;
pub use factory::VectorStoreFactory;

#[cfg(feature = "sqlite")]
pub mod sqlite;
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteVectorStore;

#[cfg(feature = "qdrant")]
pub mod qdrant;
#[cfg(feature = "qdrant")]
pub use self::qdrant::QdrantVectorStore;

#[cfg(any(feature = "pgvector", feature = "azure-mysql"))]
pub(crate) mod sql_utils;

#[cfg(feature = "pgvector")]
pub mod pgvector;
#[cfg(feature = "pgvector")]
pub use pgvector::PgVectorStore;

#[cfg(feature = "azure-mysql")]
pub mod azure_mysql;
#[cfg(feature = "azure-mysql")]
pub use azure_mysql::AzureMysqlVectorStore;

#[cfg(any(
    feature = "chroma",
    feature = "pinecone",
    feature = "weaviate",
    feature = "milvus",
    feature = "supabase",
    feature = "azure-ai-search",
    feature = "databricks",
    feature = "upstash",
    feature = "vertex-ai",
    feature = "baidu",
))]
pub(crate) mod rest_utils;

#[cfg(feature = "chroma")]
pub mod chroma;
#[cfg(feature = "chroma")]
pub use chroma::ChromaVectorStore;

#[cfg(feature = "pinecone")]
pub mod pinecone;
#[cfg(feature = "pinecone")]
pub use pinecone::PineconeVectorStore;

#[cfg(feature = "weaviate")]
pub mod weaviate;
#[cfg(feature = "weaviate")]
pub use weaviate::WeaviateVectorStore;

#[cfg(feature = "milvus")]
pub mod milvus;
#[cfg(feature = "milvus")]
pub use milvus::MilvusVectorStore;

#[cfg(feature = "elasticsearch")]
pub mod elasticsearch;
#[cfg(feature = "elasticsearch")]
pub use elasticsearch::ElasticsearchVectorStore;

#[cfg(feature = "opensearch")]
pub mod opensearch;
#[cfg(feature = "opensearch")]
pub use opensearch::OpenSearchVectorStore;

#[cfg(feature = "mongodb")]
pub mod mongodb;
#[cfg(feature = "mongodb")]
pub use self::mongodb::MongoVectorStore;

#[cfg(any(feature = "redis", feature = "valkey"))]
pub mod redis;
#[cfg(any(feature = "redis", feature = "valkey"))]
pub use self::redis::RedisVectorStore;
#[cfg(feature = "valkey")]
pub use self::redis::ValkeyVectorStore;

#[cfg(feature = "supabase")]
pub mod supabase;
#[cfg(feature = "supabase")]
pub use supabase::SupabaseVectorStore;

#[cfg(feature = "azure-ai-search")]
pub mod azure_ai_search;
#[cfg(feature = "azure-ai-search")]
pub use azure_ai_search::AzureAiSearchVectorStore;

#[cfg(feature = "databricks")]
pub mod databricks;
#[cfg(feature = "databricks")]
pub use databricks::DatabricksVectorStore;

#[cfg(feature = "upstash")]
pub mod upstash;
#[cfg(feature = "upstash")]
pub use upstash::UpstashVectorStore;

#[cfg(feature = "neptune")]
pub mod neptune;
#[cfg(feature = "neptune")]
pub use neptune::NeptuneVectorStore;

#[cfg(feature = "vertex-ai")]
pub mod vertex_ai;
#[cfg(feature = "vertex-ai")]
pub use vertex_ai::VertexAiVectorStore;

#[cfg(feature = "baidu")]
pub mod baidu;
#[cfg(feature = "baidu")]
pub use baidu::BaiduVectorStore;

#[cfg(feature = "s3-vectors")]
pub mod s3_vectors;
#[cfg(feature = "s3-vectors")]
pub use s3_vectors::S3VectorStore;

#[cfg(feature = "faiss")]
pub mod faiss_store;
#[cfg(feature = "faiss")]
pub use faiss_store::FaissVectorStore;

#[cfg(feature = "lancedb")]
pub mod lancedb_store;
#[cfg(feature = "lancedb")]
pub use lancedb_store::LanceDbVectorStore;

#[cfg(feature = "hnsw")]
pub mod hnsw_store;
#[cfg(feature = "hnsw")]
pub use hnsw_store::HnswVectorStore;

#[cfg(feature = "cassandra")]
pub mod cassandra;
#[cfg(feature = "cassandra")]
pub use cassandra::CassandraVectorStore;
