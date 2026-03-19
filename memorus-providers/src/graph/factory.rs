//! Factory for creating GraphStore instances from configuration.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::RwLock;

use memorus_core::error::{MemoryError, Result};
use memorus_core::traits::{GraphStore, GraphStoreConfig};

type AsyncConstructor = Box<
    dyn Fn(
            &GraphStoreConfig,
        ) -> Pin<Box<dyn Future<Output = Result<Box<dyn GraphStore>>> + Send + '_>>
        + Send
        + Sync,
>;

/// Factory for creating `GraphStore` instances by provider name.
pub struct GraphStoreFactory {
    registry: RwLock<HashMap<String, AsyncConstructor>>,
}

impl GraphStoreFactory {
    /// Create a new factory with built-in providers registered.
    pub fn new() -> Self {
        let factory = Self {
            registry: RwLock::new(HashMap::new()),
        };

        #[cfg(feature = "neo4j")]
        factory.register("neo4j", |config| {
            Box::pin(async move {
                let store = crate::graph::neo4j::Neo4jGraphStore::new(config).await?;
                Ok(Box::new(store) as Box<dyn GraphStore>)
            })
        });

        #[cfg(feature = "memgraph")]
        factory.register("memgraph", |config| {
            Box::pin(async move {
                let store = crate::graph::memgraph::MemgraphGraphStore::new(config).await?;
                Ok(Box::new(store) as Box<dyn GraphStore>)
            })
        });

        #[cfg(feature = "neptune-graph")]
        factory.register("neptune", |config| {
            Box::pin(async move {
                let store = crate::graph::neptune::NeptuneGraphStore::new(config)?;
                Ok(Box::new(store) as Box<dyn GraphStore>)
            })
        });

        #[cfg(feature = "kuzu")]
        factory.register("kuzu", |config| {
            Box::pin(async move {
                let store = crate::graph::kuzu::KuzuGraphStore::new(config).await?;
                Ok(Box::new(store) as Box<dyn GraphStore>)
            })
        });

        factory
    }

    /// Create a graph store instance for the given provider.
    pub async fn create(
        &self,
        provider: &str,
        config: &GraphStoreConfig,
    ) -> Result<Box<dyn GraphStore>> {
        // Build the future while holding the lock, then drop the lock
        // before awaiting to avoid holding a MutexGuard across an await.
        let future = {
            let registry = self
                .registry
                .read()
                .map_err(|e| MemoryError::GraphError {
                    source: None,
                    message: format!("Failed to read registry: {e}"),
                })?;

            let constructor =
                registry
                    .get(provider)
                    .ok_or_else(|| MemoryError::ConfigError {
                        message: format!(
                            "Unknown graph store provider: '{}'. Available: {:?}",
                            provider,
                            registry.keys().collect::<Vec<_>>()
                        ),
                    })?;

            constructor(config)
            // registry (RwLockReadGuard) is dropped here
        };

        future.await
    }

    /// Register a new graph store provider.
    pub fn register<F>(&self, name: &str, constructor: F)
    where
        F: Fn(
                &GraphStoreConfig,
            ) -> Pin<Box<dyn Future<Output = Result<Box<dyn GraphStore>>> + Send + '_>>
            + Send
            + Sync
            + 'static,
    {
        self.registry
            .write()
            .expect("Failed to write to registry")
            .insert(name.to_string(), Box::new(constructor));
    }

    /// List all registered provider names.
    pub fn available_providers(&self) -> Vec<String> {
        self.registry
            .read()
            .expect("Failed to read registry")
            .keys()
            .cloned()
            .collect()
    }
}

impl Default for GraphStoreFactory {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_factory_new() {
        let factory = GraphStoreFactory::new();
        let providers = factory.available_providers();
        #[cfg(feature = "neo4j")]
        assert!(providers.contains(&"neo4j".to_string()));
        #[cfg(feature = "memgraph")]
        assert!(providers.contains(&"memgraph".to_string()));
        #[cfg(feature = "neptune-graph")]
        assert!(providers.contains(&"neptune".to_string()));
        #[cfg(feature = "kuzu")]
        assert!(providers.contains(&"kuzu".to_string()));
        #[cfg(not(any(feature = "neo4j", feature = "memgraph", feature = "neptune-graph", feature = "kuzu")))]
        assert!(providers.is_empty());
    }

    #[tokio::test]
    async fn test_factory_unknown_provider() {
        let factory = GraphStoreFactory::new();
        let config = GraphStoreConfig::default();
        let result = factory.create("nonexistent", &config).await;
        assert!(result.is_err());
    }

    #[test]
    fn test_factory_available_providers() {
        let factory = GraphStoreFactory::new();
        let providers = factory.available_providers();
        // providers list depends on features, but the factory should be valid
        let _ = providers;
    }
}
