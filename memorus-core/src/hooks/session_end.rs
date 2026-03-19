//! SessionEndHook: session teardown with buffer flush, decay sweep, and reporting.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use tokio::sync::Mutex;

use crate::error::Result;
use crate::hooks::post_action::BufferedItem;
use crate::hooks::SessionEndReport;

/// Type alias for a decay sweep callback that returns the number of bullets swept.
pub type DecaySweepFn =
    Arc<dyn Fn() -> Pin<Box<dyn Future<Output = Result<usize>> + Send>> + Send + Sync>;

/// Type alias for a distill callback that processes remaining buffer items
/// and returns the number of bullets distilled.
pub type DistillFn = Arc<
    dyn Fn(Vec<BufferedItem>) -> Pin<Box<dyn Future<Output = Result<usize>> + Send>> + Send + Sync,
>;

/// Trait for hooks that execute at session end.
///
/// Responsible for flushing remaining buffers, triggering decay sweeps,
/// and producing a summary report.
#[async_trait]
pub trait SessionEndHook: Send + Sync {
    /// Execute session-end processing and return a summary report.
    async fn session_end(&self) -> Result<SessionEndReport>;
}

/// Default implementation that flushes a shared buffer and runs a decay sweep.
pub struct DefaultSessionEnd {
    buffer: Arc<Mutex<Vec<BufferedItem>>>,
    distill_fn: DistillFn,
    sweep_fn: DecaySweepFn,
}

impl DefaultSessionEnd {
    /// Create a new `DefaultSessionEnd`.
    ///
    /// - `buffer`: Shared buffer from `DefaultPostAction` containing unflushed items.
    /// - `distill_fn`: Callback to process/distill remaining buffered items.
    /// - `sweep_fn`: Callback to run decay-based memory sweep.
    pub fn new(
        buffer: Arc<Mutex<Vec<BufferedItem>>>,
        distill_fn: DistillFn,
        sweep_fn: DecaySweepFn,
    ) -> Self {
        Self {
            buffer,
            distill_fn,
            sweep_fn,
        }
    }
}

#[async_trait]
impl SessionEndHook for DefaultSessionEnd {
    async fn session_end(&self) -> Result<SessionEndReport> {
        let start = Instant::now();

        // Flush remaining buffer items
        let remaining = {
            let mut buf = self.buffer.lock().await;
            buf.drain(..).collect::<Vec<_>>()
        };

        let bullets_distilled = if remaining.is_empty() {
            0
        } else {
            (self.distill_fn)(remaining).await?
        };

        // Run decay sweep
        let bullets_swept = (self.sweep_fn)().await?;

        let duration_ms = start.elapsed().as_millis() as u64;

        Ok(SessionEndReport {
            bullets_distilled,
            bullets_swept,
            duration_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noop_distill_fn(count: usize) -> DistillFn {
        Arc::new(move |items: Vec<BufferedItem>| {
            let _ = items;
            Box::pin(async move { Ok(count) })
        })
    }

    fn noop_sweep_fn(swept: usize) -> DecaySweepFn {
        Arc::new(move || Box::pin(async move { Ok(swept) }))
    }

    #[tokio::test]
    async fn test_session_end_empty_buffer() {
        let buffer = Arc::new(Mutex::new(Vec::new()));
        let hook = DefaultSessionEnd::new(buffer, noop_distill_fn(0), noop_sweep_fn(5));

        let report = hook.session_end().await.unwrap();
        assert_eq!(report.bullets_distilled, 0);
        assert_eq!(report.bullets_swept, 5);
        assert!(report.duration_ms < 1000); // Should be near-instant
    }

    #[tokio::test]
    async fn test_session_end_with_buffer() {
        let buffer = Arc::new(Mutex::new(vec![
            BufferedItem {
                content: "item 1".to_string(),
                metadata: Default::default(),
            },
            BufferedItem {
                content: "item 2".to_string(),
                metadata: Default::default(),
            },
        ]));

        let hook = DefaultSessionEnd::new(buffer.clone(), noop_distill_fn(2), noop_sweep_fn(3));

        let report = hook.session_end().await.unwrap();
        assert_eq!(report.bullets_distilled, 2);
        assert_eq!(report.bullets_swept, 3);

        // Buffer should be drained
        let buf = buffer.lock().await;
        assert!(buf.is_empty());
    }

    #[tokio::test]
    async fn test_session_end_report_duration() {
        let buffer = Arc::new(Mutex::new(Vec::new()));

        // Sweep function that introduces a small delay
        let sweep_fn: DecaySweepFn = Arc::new(|| {
            Box::pin(async {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                Ok(1)
            })
        });

        let hook = DefaultSessionEnd::new(buffer, noop_distill_fn(0), sweep_fn);

        let report = hook.session_end().await.unwrap();
        assert!(
            report.duration_ms >= 5,
            "Duration should reflect the sweep delay"
        );
    }

    #[tokio::test]
    async fn test_session_end_distill_receives_items() {
        let collected = Arc::new(Mutex::new(Vec::new()));
        let collected_clone = Arc::clone(&collected);

        let distill_fn: DistillFn = Arc::new(move |items: Vec<BufferedItem>| {
            let collected = Arc::clone(&collected_clone);
            Box::pin(async move {
                let count = items.len();
                let mut c = collected.lock().await;
                c.extend(items);
                Ok(count)
            })
        });

        let buffer = Arc::new(Mutex::new(vec![
            BufferedItem {
                content: "pending-1".to_string(),
                metadata: Default::default(),
            },
            BufferedItem {
                content: "pending-2".to_string(),
                metadata: Default::default(),
            },
            BufferedItem {
                content: "pending-3".to_string(),
                metadata: Default::default(),
            },
        ]));

        let hook = DefaultSessionEnd::new(buffer, distill_fn, noop_sweep_fn(0));

        let report = hook.session_end().await.unwrap();
        assert_eq!(report.bullets_distilled, 3);

        let items = collected.lock().await;
        assert_eq!(items.len(), 3);
        assert_eq!(items[0].content, "pending-1");
        assert_eq!(items[2].content, "pending-3");
    }
}
