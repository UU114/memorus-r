//! PreInferenceHook: recalled-memory injection before LLM inference.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;

use crate::error::Result;
use crate::hooks::context_format::{estimate_tokens, format_context};
use crate::hooks::{PreInferenceConfig, RecallContext};
use crate::models::bullet::BulletMetadata;

/// Type alias for an async search function that retrieves bullets matching a query.
///
/// The function receives `(query, max_results, min_score)` and returns matching bullets.
pub type SearchFn = Arc<
    dyn Fn(
            String,
            Option<usize>,
            Option<f64>,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<BulletMetadata>>> + Send>>
        + Send
        + Sync,
>;

/// Trait for hooks that inject recalled memories before LLM inference.
///
/// Implementations search the memory store, format the results, and return
/// a `RecallContext` that can be prepended to the LLM system prompt.
#[async_trait]
pub trait PreInferenceHook: Send + Sync {
    /// Retrieve and format relevant memories for a given query.
    async fn pre_inference(
        &self,
        query: &str,
        config: &PreInferenceConfig,
    ) -> Result<RecallContext>;
}

/// Default implementation that delegates search to an injected callback.
pub struct DefaultPreInference {
    search_fn: SearchFn,
}

impl DefaultPreInference {
    /// Create a new `DefaultPreInference` with the given search callback.
    pub fn new(search_fn: SearchFn) -> Self {
        Self { search_fn }
    }
}

#[async_trait]
impl PreInferenceHook for DefaultPreInference {
    async fn pre_inference(
        &self,
        query: &str,
        config: &PreInferenceConfig,
    ) -> Result<RecallContext> {
        let bullets = (self.search_fn)(
            query.to_string(),
            config.max_results,
            config.min_score,
        )
        .await?;

        let formatted = format_context(&bullets, &config.format, config.max_tokens);
        let token_count = estimate_tokens(&formatted);

        Ok(RecallContext {
            formatted,
            bullets,
            token_count,
            format: config.format.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hooks::context_format::ContextFormat;

    fn mock_search_fn(bullets: Vec<BulletMetadata>) -> SearchFn {
        Arc::new(move |_query, _max, _min| {
            let bullets = bullets.clone();
            Box::pin(async move { Ok(bullets) })
        })
    }

    fn make_bullet(content: &str, score: u8) -> BulletMetadata {
        BulletMetadata {
            content: content.to_string(),
            instructivity_score: score,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn test_pre_inference_markdown() {
        let bullets = vec![
            make_bullet("Use cargo test --quiet", 90),
            make_bullet("Always check clippy warnings", 80),
        ];
        let hook = DefaultPreInference::new(mock_search_fn(bullets));
        let config = PreInferenceConfig {
            max_results: Some(10),
            min_score: None,
            max_tokens: None,
            format: ContextFormat::Markdown,
        };

        let ctx = hook.pre_inference("testing tips", &config).await.unwrap();
        assert_eq!(ctx.bullets.len(), 2);
        assert!(ctx.formatted.contains("## Recalled Memories"));
        assert!(ctx.formatted.contains("cargo test"));
        assert!(ctx.formatted.contains("clippy"));
        assert!(ctx.token_count > 0);
        assert_eq!(ctx.format, ContextFormat::Markdown);
    }

    #[tokio::test]
    async fn test_pre_inference_xml() {
        let bullets = vec![make_bullet("XML bullet", 70)];
        let hook = DefaultPreInference::new(mock_search_fn(bullets));
        let config = PreInferenceConfig {
            max_results: Some(5),
            min_score: Some(0.5),
            max_tokens: None,
            format: ContextFormat::Xml,
        };

        let ctx = hook.pre_inference("query", &config).await.unwrap();
        assert!(ctx.formatted.contains("<memories>"));
        assert!(ctx.formatted.contains("XML bullet"));
        assert_eq!(ctx.format, ContextFormat::Xml);
    }

    #[tokio::test]
    async fn test_pre_inference_plain() {
        let bullets = vec![make_bullet("Plain bullet", 60)];
        let hook = DefaultPreInference::new(mock_search_fn(bullets));
        let config = PreInferenceConfig {
            max_results: None,
            min_score: None,
            max_tokens: None,
            format: ContextFormat::Plain,
        };

        let ctx = hook.pre_inference("query", &config).await.unwrap();
        assert!(ctx.formatted.contains("[60] Plain bullet"));
        assert_eq!(ctx.format, ContextFormat::Plain);
    }

    #[tokio::test]
    async fn test_pre_inference_empty() {
        let hook = DefaultPreInference::new(mock_search_fn(vec![]));
        let config = PreInferenceConfig::default();

        let ctx = hook.pre_inference("query", &config).await.unwrap();
        assert!(ctx.bullets.is_empty());
        assert!(ctx.token_count > 0); // Header text still has tokens
    }

    #[tokio::test]
    async fn test_pre_inference_with_max_tokens() {
        let bullets = vec![
            make_bullet("Short", 90),
            make_bullet("This is a much longer memory that takes up lots of tokens in the output and might be truncated if we have a very small token budget", 80),
        ];
        let hook = DefaultPreInference::new(mock_search_fn(bullets));
        let config = PreInferenceConfig {
            max_results: None,
            min_score: None,
            max_tokens: Some(15),
            format: ContextFormat::Plain,
        };

        let ctx = hook.pre_inference("query", &config).await.unwrap();
        // With a tight token budget, only a subset of bullets should be included
        assert!(ctx.token_count <= 15);
    }
}
