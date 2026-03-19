//! Configuration for Team Memory features.

use serde::{Deserialize, Serialize};

/// Configuration for Team Memory features.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeamConfig {
    /// ACE Server URL.
    pub server_url: String,
    /// Team identifier.
    pub team_id: String,
    /// Sync interval in seconds (default: 300 = 5 minutes).
    #[serde(default = "default_sync_interval")]
    pub sync_interval_secs: u64,
    /// Maximum cached bullets (default: 2000).
    #[serde(default = "default_cache_limit")]
    pub cache_limit: usize,
    /// Bearer token for authentication.
    #[serde(default)]
    pub auth_token: Option<String>,
    /// Tags to subscribe to for filtered sync.
    #[serde(default)]
    pub subscribed_tags: Option<Vec<String>>,
}

fn default_sync_interval() -> u64 {
    300
}

fn default_cache_limit() -> usize {
    2000
}

impl Default for TeamConfig {
    fn default() -> Self {
        Self {
            server_url: String::new(),
            team_id: String::new(),
            sync_interval_secs: 300,
            cache_limit: 2000,
            auth_token: None,
            subscribed_tags: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_values() {
        let config = TeamConfig::default();
        assert_eq!(config.server_url, "");
        assert_eq!(config.team_id, "");
        assert_eq!(config.sync_interval_secs, 300);
        assert_eq!(config.cache_limit, 2000);
        assert!(config.auth_token.is_none());
        assert!(config.subscribed_tags.is_none());
    }

    #[test]
    fn test_serde_roundtrip() {
        let config = TeamConfig {
            server_url: "https://ace.example.com".to_string(),
            team_id: "backend-team".to_string(),
            sync_interval_secs: 600,
            cache_limit: 5000,
            auth_token: Some("secret-token".to_string()),
            subscribed_tags: Some(vec!["rust".to_string(), "backend".to_string()]),
        };

        let json = serde_json::to_string(&config).expect("serialize");
        let deserialized: TeamConfig = serde_json::from_str(&json).expect("deserialize");

        assert_eq!(deserialized.server_url, "https://ace.example.com");
        assert_eq!(deserialized.team_id, "backend-team");
        assert_eq!(deserialized.sync_interval_secs, 600);
        assert_eq!(deserialized.cache_limit, 5000);
        assert_eq!(deserialized.auth_token, Some("secret-token".to_string()));
        assert_eq!(
            deserialized.subscribed_tags,
            Some(vec!["rust".to_string(), "backend".to_string()])
        );
    }

    #[test]
    fn test_serde_defaults_applied() {
        // Only required fields, defaults should fill in sync_interval and cache_limit.
        let json = r#"{
            "server_url": "https://ace.example.com",
            "team_id": "my-team"
        }"#;

        let config: TeamConfig = serde_json::from_str(json).expect("deserialize with defaults");
        assert_eq!(config.server_url, "https://ace.example.com");
        assert_eq!(config.team_id, "my-team");
        assert_eq!(config.sync_interval_secs, 300);
        assert_eq!(config.cache_limit, 2000);
        assert!(config.auth_token.is_none());
        assert!(config.subscribed_tags.is_none());
    }

    #[test]
    fn test_default_sync_interval_value() {
        assert_eq!(default_sync_interval(), 300);
    }

    #[test]
    fn test_default_cache_limit_value() {
        assert_eq!(default_cache_limit(), 2000);
    }
}
