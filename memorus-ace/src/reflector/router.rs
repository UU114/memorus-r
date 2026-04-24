//! ReflectorRouter — split incoming turns between realtime and inbox paths.
//!
//! Mirrors `memorus.core.engines.reflector.router` on the Python side.
//!
//! Decision tree (STORY-R095):
//!
//! * `is_correction == true`                -> realtime
//! * reflector `mode == "rules"`            -> realtime
//! * `batch.batch_enabled == false`         -> realtime
//! * otherwise                              -> enqueue to inbox

use std::sync::{Arc, OnceLock};

use memorus_core::config::ReflectorConfig;
use memorus_core::error::Result;
use regex::Regex;
use tracing::debug;

use super::inbox::{Inbox, InboxEntry};
use super::rules::InteractionEvent;

/// What the router decided.
#[derive(Debug, Clone)]
pub enum RouteDecision {
    /// Run the realtime reflector pipeline as usual.
    Realtime { reason: &'static str },
    /// Entry was enqueued to the inbox and caller should return AckPending.
    Inbox {
        reason: &'static str,
        entry_id: String,
    },
}

fn correction_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?i)\b(?:no,?\s+|actually|correction|wrong|mistake|that'?s\s+(?:not|wrong|incorrect)|don'?t\b|not\s+that|oops|sorry,?\s+(?:i\s+)?meant)\b"#,
        )
        .expect("router correction regex")
    })
}

pub struct ReflectorRouter {
    config: ReflectorConfig,
    inbox: Arc<Inbox>,
}

impl ReflectorRouter {
    pub fn new(config: ReflectorConfig, inbox: Arc<Inbox>) -> Self {
        Self { config, inbox }
    }

    pub fn inbox(&self) -> Arc<Inbox> {
        Arc::clone(&self.inbox)
    }

    pub fn route(&self, event: &InteractionEvent, is_correction: Option<bool>) -> Result<RouteDecision> {
        let corr = is_correction
            .unwrap_or_else(|| correction_regex().is_match(&event.user_message));
        if corr {
            debug!("Router: correction detected -> realtime");
            return Ok(RouteDecision::Realtime {
                reason: "correction",
            });
        }
        if self.config.mode.eq_ignore_ascii_case("rules") {
            debug!("Router: rules mode -> realtime");
            return Ok(RouteDecision::Realtime {
                reason: "rules_mode",
            });
        }
        if !self.config.batch.batch_enabled {
            debug!("Router: batch disabled -> realtime");
            return Ok(RouteDecision::Realtime {
                reason: "batch_disabled",
            });
        }

        let entry = InboxEntry::new(
            event.conversation_id.clone().unwrap_or_default(),
            event.turn_offset.unwrap_or(0),
            "user",
            event.user_message.clone(),
            event.assistant_response.clone(),
            false,
            Some(event.timestamp),
        );
        let entry_id = entry.id.clone();
        self.inbox.append(&entry)?;
        debug!(
            "Router: enqueued id={} conv={} offset={}",
            entry_id,
            entry.conversation_id,
            entry.turn_offset
        );
        Ok(RouteDecision::Inbox {
            reason: "enqueued",
            entry_id,
        })
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use tempfile::tempdir;

    fn make_event(user: &str) -> InteractionEvent {
        InteractionEvent {
            user_message: user.to_string(),
            assistant_response: "ok".to_string(),
            tool_calls: vec![],
            timestamp: Utc::now(),
            conversation_id: Some("c1".to_string()),
            turn_offset: Some(0),
        }
    }

    fn make_config(mode: &str, batch_enabled: bool) -> ReflectorConfig {
        let mut cfg = ReflectorConfig::default();
        cfg.mode = mode.to_string();
        cfg.batch.batch_enabled = batch_enabled;
        cfg
    }

    fn make_inbox(dir: &tempfile::TempDir) -> Arc<Inbox> {
        Arc::new(Inbox::new(dir.path().join("inbox.jsonl"), 7 * 24 * 3600).unwrap())
    }

    #[test]
    fn correction_flag_routes_realtime() {
        let dir = tempdir().unwrap();
        let r = ReflectorRouter::new(make_config("hybrid", true), make_inbox(&dir));
        let d = r.route(&make_event("hello"), Some(true)).unwrap();
        assert!(matches!(d, RouteDecision::Realtime { reason: "correction" }));
        assert_eq!(r.inbox().list_pending().unwrap().len(), 0);
    }

    #[test]
    fn rules_mode_routes_realtime() {
        let dir = tempdir().unwrap();
        let r = ReflectorRouter::new(make_config("rules", true), make_inbox(&dir));
        let d = r.route(&make_event("hello"), Some(false)).unwrap();
        assert!(matches!(d, RouteDecision::Realtime { reason: "rules_mode" }));
    }

    #[test]
    fn batch_disabled_routes_realtime() {
        let dir = tempdir().unwrap();
        let r = ReflectorRouter::new(make_config("hybrid", false), make_inbox(&dir));
        let d = r.route(&make_event("hello"), Some(false)).unwrap();
        assert!(matches!(d, RouteDecision::Realtime { reason: "batch_disabled" }));
    }

    #[test]
    fn normal_turn_routes_to_inbox() {
        let dir = tempdir().unwrap();
        let inbox = make_inbox(&dir);
        let r = ReflectorRouter::new(make_config("hybrid", true), Arc::clone(&inbox));
        let d = r.route(&make_event("please add CI"), Some(false)).unwrap();
        match d {
            RouteDecision::Inbox { entry_id, .. } => {
                let pending = inbox.list_pending().unwrap();
                assert_eq!(pending.len(), 1);
                assert_eq!(pending[0].id, entry_id);
            }
            _ => panic!("expected Inbox decision"),
        }
    }

    #[test]
    fn correction_regex_fallback() {
        let dir = tempdir().unwrap();
        let r = ReflectorRouter::new(make_config("hybrid", true), make_inbox(&dir));
        let d = r
            .route(&make_event("Actually, that command is wrong"), None)
            .unwrap();
        assert!(matches!(d, RouteDecision::Realtime { reason: "correction" }));
    }
}
