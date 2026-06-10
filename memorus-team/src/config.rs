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
    /// Hex-encoded shared secret for HMAC verification of mandatory-enforcement
    /// classification (and the sync server MAC). When absent, only locally
    /// authored bullets may be honored as Mandatory; synced/external mandatory
    /// bullets are demoted to advisory (fail-closed).
    #[serde(default)]
    pub hmac_key: Option<String>,
    /// Allowlist of server identities whose `server_mac` may be trusted. Only
    /// meaningful with `hmac_key` set; an empty/absent list trusts none.
    #[serde(default)]
    pub trusted_server_ids: Option<Vec<String>>,
    /// Opt the git-fallback pool back into Mandatory eligibility. UNSAFE: a
    /// no-op unless `hmac_key` is set AND each git bullet carries a valid
    /// per-bullet HMAC — bare opt-in never blanket-promotes unsigned git lines.
    #[serde(default)]
    pub trust_git_fallback: bool,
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
            hmac_key: None,
            trusted_server_ids: None,
            trust_git_fallback: false,
        }
    }
}

impl TeamConfig {
    /// Decode the configured HMAC key from hex.
    ///
    /// Fail-closed semantics for the caller:
    /// - `Ok(None)`   — no key configured (legacy/no-crypto mode).
    /// - `Ok(Some(_))`— a valid key.
    /// - `Err(_)`     — a key is present but invalid hex; the caller MUST treat
    ///   this as a hard error (demote non-local mandatory bullets, reject the
    ///   sync path) rather than silently falling back to no-crypto behavior.
    pub fn hmac_key_bytes(&self) -> Result<Option<Vec<u8>>, String> {
        match self.hmac_key.as_deref() {
            None | Some("") => Ok(None),
            Some(s) => decode_hex(s)
                .map(Some)
                .map_err(|e| format!("invalid hmac_key hex: {e}")),
        }
    }
}

/// Decode a lowercase/uppercase hex string into bytes (no external crate).
pub(crate) fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
    if s.len() % 2 != 0 {
        return Err("odd-length hex string".to_string());
    }
    (0..s.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&s[i..i + 2], 16)
                .map_err(|_| format!("invalid hex byte at offset {i}"))
        })
        .collect()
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
            hmac_key: Some("00ff".to_string()),
            trusted_server_ids: Some(vec!["srv-1".to_string()]),
            trust_git_fallback: true,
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
        assert_eq!(deserialized.hmac_key, Some("00ff".to_string()));
        assert_eq!(deserialized.trusted_server_ids, Some(vec!["srv-1".to_string()]));
        assert!(deserialized.trust_git_fallback);
    }

    #[test]
    fn test_hmac_key_bytes_fail_closed() {
        // Absent → Ok(None) (legacy mode).
        assert!(matches!(TeamConfig::default().hmac_key_bytes(), Ok(None)));
        // Valid hex → Ok(Some).
        let cfg = TeamConfig {
            hmac_key: Some("00ffab".to_string()),
            ..Default::default()
        };
        assert_eq!(cfg.hmac_key_bytes().unwrap(), Some(vec![0x00, 0xff, 0xab]));
        // Present but invalid → Err (caller must fail closed, never panic).
        let cfg = TeamConfig {
            hmac_key: Some("zz".to_string()),
            ..Default::default()
        };
        assert!(cfg.hmac_key_bytes().is_err());
        let cfg = TeamConfig {
            hmac_key: Some("abc".to_string()), // odd length
            ..Default::default()
        };
        assert!(cfg.hmac_key_bytes().is_err());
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
