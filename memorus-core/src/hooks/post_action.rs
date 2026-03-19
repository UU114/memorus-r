//! PostActionHook: async non-blocking memory ingestion after LLM actions.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use tokio::sync::Mutex;

use crate::error::Result;

/// A buffered content item waiting to be flushed.
#[derive(Debug, Clone)]
pub struct BufferedItem {
    /// The textual content to be memorized.
    pub content: String,
    /// Associated metadata key-value pairs.
    pub metadata: HashMap<String, serde_json::Value>,
}

/// Type alias for a batch processing callback.
///
/// Receives a batch of buffered items and processes them (e.g., stores into memory).
pub type BatchProcessFn = Arc<
    dyn Fn(Vec<BufferedItem>) -> Pin<Box<dyn Future<Output = Result<()>> + Send>> + Send + Sync,
>;

/// Trait for hooks that run after each LLM action to capture new memories.
///
/// Implementations buffer incoming content and flush in batches to avoid
/// blocking the main inference loop.
#[async_trait]
pub trait PostActionHook: Send + Sync {
    /// Record a new piece of content with metadata. Implementations should buffer
    /// and batch-process to avoid latency on the critical path.
    async fn post_action(
        &self,
        content: &str,
        metadata: &HashMap<String, serde_json::Value>,
    ) -> Result<()>;

    /// Flush any remaining buffered items. Called during session teardown.
    async fn flush(&self) -> Result<()>;
}

/// Default implementation that buffers items and spawns batch processing.
pub struct DefaultPostAction {
    buffer: Arc<Mutex<Vec<BufferedItem>>>,
    batch_size: usize,
    process_fn: BatchProcessFn,
}

impl DefaultPostAction {
    /// Create a new `DefaultPostAction` with the given batch size and processing callback.
    pub fn new(batch_size: usize, process_fn: BatchProcessFn) -> Self {
        Self {
            buffer: Arc::new(Mutex::new(Vec::new())),
            batch_size,
            process_fn,
        }
    }

    /// Return a reference to the internal buffer for session-end inspection.
    pub fn buffer(&self) -> Arc<Mutex<Vec<BufferedItem>>> {
        Arc::clone(&self.buffer)
    }

    /// Spawn batch processing in the background. Errors are logged, not propagated.
    fn spawn_batch(&self, batch: Vec<BufferedItem>) {
        let process_fn = Arc::clone(&self.process_fn);
        tokio::spawn(async move {
            if let Err(e) = process_fn(batch).await {
                tracing::error!("PostActionHook batch processing failed: {}", e);
            }
        });
    }
}

#[async_trait]
impl PostActionHook for DefaultPostAction {
    async fn post_action(
        &self,
        content: &str,
        metadata: &HashMap<String, serde_json::Value>,
    ) -> Result<()> {
        let item = BufferedItem {
            content: content.to_string(),
            metadata: metadata.clone(),
        };

        let batch_to_process = {
            let mut buf = self.buffer.lock().await;
            buf.push(item);
            if buf.len() >= self.batch_size {
                Some(buf.drain(..).collect::<Vec<_>>())
            } else {
                None
            }
        };

        if let Some(batch) = batch_to_process {
            self.spawn_batch(batch);
        }

        Ok(())
    }

    async fn flush(&self) -> Result<()> {
        let remaining = {
            let mut buf = self.buffer.lock().await;
            if buf.is_empty() {
                return Ok(());
            }
            buf.drain(..).collect::<Vec<_>>()
        };

        // Flush synchronously (await) instead of spawning, to ensure completion
        (self.process_fn)(remaining).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counting_process_fn(
        counter: Arc<std::sync::atomic::AtomicUsize>,
    ) -> BatchProcessFn {
        Arc::new(move |batch: Vec<BufferedItem>| {
            let counter = Arc::clone(&counter);
            Box::pin(async move {
                counter.fetch_add(batch.len(), std::sync::atomic::Ordering::SeqCst);
                Ok(())
            })
        })
    }

    #[tokio::test]
    async fn test_post_action_buffer_accumulation() {
        let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hook = DefaultPostAction::new(3, counting_process_fn(Arc::clone(&counter)));

        // Add 2 items (below batch_size=3), should NOT trigger batch
        hook.post_action("first", &HashMap::new()).await.unwrap();
        hook.post_action("second", &HashMap::new()).await.unwrap();

        // Give spawned tasks a moment (though none should have spawned)
        tokio::task::yield_now().await;

        let buf = hook.buffer.lock().await;
        assert_eq!(buf.len(), 2);
        drop(buf);

        assert_eq!(
            counter.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "No batch should have been processed yet"
        );
    }

    #[tokio::test]
    async fn test_post_action_batch_trigger() {
        let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hook = DefaultPostAction::new(2, counting_process_fn(Arc::clone(&counter)));

        hook.post_action("first", &HashMap::new()).await.unwrap();
        hook.post_action("second", &HashMap::new()).await.unwrap();

        // Yield to let the spawned task run
        tokio::task::yield_now().await;
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        assert_eq!(
            counter.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "Batch of 2 should have been processed"
        );

        let buf = hook.buffer.lock().await;
        assert!(buf.is_empty(), "Buffer should be drained after batch");
    }

    #[tokio::test]
    async fn test_flush_remaining() {
        let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hook = DefaultPostAction::new(10, counting_process_fn(Arc::clone(&counter)));

        hook.post_action("a", &HashMap::new()).await.unwrap();
        hook.post_action("b", &HashMap::new()).await.unwrap();
        hook.post_action("c", &HashMap::new()).await.unwrap();

        // Buffer should have 3 items (batch_size=10, not reached)
        let buf = hook.buffer.lock().await;
        assert_eq!(buf.len(), 3);
        drop(buf);

        // Flush remaining
        hook.flush().await.unwrap();

        assert_eq!(
            counter.load(std::sync::atomic::Ordering::SeqCst),
            3,
            "All 3 items should be flushed"
        );

        let buf = hook.buffer.lock().await;
        assert!(buf.is_empty());
    }

    #[tokio::test]
    async fn test_flush_empty_buffer() {
        let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hook = DefaultPostAction::new(5, counting_process_fn(Arc::clone(&counter)));

        // Flush on empty buffer should be a no-op
        hook.flush().await.unwrap();
        assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn test_post_action_metadata_preserved() {
        let collected = Arc::new(Mutex::new(Vec::new()));
        let collected_clone = Arc::clone(&collected);

        let process_fn: BatchProcessFn = Arc::new(move |batch: Vec<BufferedItem>| {
            let collected = Arc::clone(&collected_clone);
            Box::pin(async move {
                let mut c = collected.lock().await;
                c.extend(batch);
                Ok(())
            })
        });

        let hook = DefaultPostAction::new(1, process_fn);

        let mut meta = HashMap::new();
        meta.insert(
            "source".to_string(),
            serde_json::Value::String("test".to_string()),
        );

        hook.post_action("content with meta", &meta).await.unwrap();

        // Yield to let spawned task complete
        tokio::task::yield_now().await;
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        let items = collected.lock().await;
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].content, "content with meta");
        assert_eq!(
            items[0].metadata.get("source"),
            Some(&serde_json::Value::String("test".to_string()))
        );
    }
}
