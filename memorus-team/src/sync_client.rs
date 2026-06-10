//! HTTP client for syncing team knowledge from ACE Server.
//!
//! `AceSyncClient` provides incremental pull-based synchronization
//! with tombstone support and periodic full sync checks.
//! The actual HTTP transport is deferred to the integration phase
//! (requires `reqwest` dependency and a running server).

use chrono::{DateTime, Utc};
use memorus_core::error::MemoryError;
use serde::{Deserialize, Serialize};

use crate::nominator::NominationPayload;
use crate::tombstone::Tombstone;
use crate::types::TeamBullet;

/// Default number of incremental syncs between full sync checks.
pub const FULL_SYNC_CHECK_INTERVAL: u32 = 10;

/// Response from the sync API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncResponse {
    /// Updated/new team bullets.
    pub updated: Vec<TeamBullet>,
    /// Hashes of deleted bullets (kept for backward compatibility).
    pub deleted: Vec<String>,
    /// Server timestamp for next incremental sync.
    pub server_time: DateTime<Utc>,
    /// Tombstones with deletion timestamps for proper lifecycle tracking.
    #[serde(default)]
    pub tombstones: Vec<Tombstone>,
    /// Server-computed checksum for full sync validation.
    #[serde(default)]
    pub checksum: Option<String>,
    // TRANSPORT-DEFERRED: server_mac / server_seq / server_id (for
    // `crypto::verify_server_mac` and the `Synced`→`Verified` upgrade) are added
    // alongside the real transport in the federation milestone. Until then the
    // stub never carries them, so `apply_sync` stamps every synced bullet
    // `Synced` — which the merge gate demotes from Mandatory in no-key mode (the
    // present-day fail-closed posture). Adding the fields now would only churn
    // ~25 stub-response literals for a code path that never executes.
}

/// A single tag entry in the taxonomy response from the server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaxonomyTag {
    /// Canonical tag name.
    pub name: String,
    /// Category this tag belongs to.
    pub category: String,
    /// Known aliases that resolve to this tag.
    #[serde(default)]
    pub aliases: Vec<String>,
}

/// Server response for the taxonomy endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaxonomyResponse {
    /// Schema version.
    pub version: u32,
    /// Tags with their categories and aliases.
    pub tags: Vec<TaxonomyTag>,
}

/// HTTP client for syncing with ACE Server.
///
/// Currently returns stub responses. Actual HTTP transport will be
/// implemented when `reqwest` is added as a dependency.
pub struct AceSyncClient {
    base_url: String,
    auth_token: Option<String>,
    /// Counter for incremental syncs since last full sync check.
    sync_count: std::sync::atomic::AtomicU32,
}

impl AceSyncClient {
    /// Create a new sync client pointing at the given ACE Server.
    pub fn new(base_url: String, auth_token: Option<String>) -> Self {
        Self {
            base_url,
            auth_token,
            sync_count: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// Pull incremental updates from the server.
    ///
    /// # Parameters
    /// - `team_id`: The team to sync for.
    /// - `since`: Only return changes after this timestamp.
    /// - `tags`: Optional tag filter; only return bullets matching these tags.
    ///
    /// In the actual implementation this would make HTTP requests.
    /// For now, returns an empty response (actual HTTP impl deferred
    /// until `reqwest` is added).
    pub async fn pull_incremental(
        &self,
        team_id: &str,
        since: Option<DateTime<Utc>>,
        tags: Option<&[String]>,
    ) -> Result<SyncResponse, MemoryError> {
        // Build URL: {base_url}/api/v1/teams/{team_id}/sync?since={timestamp}&tags={csv}
        tracing::debug!(
            team_id = team_id,
            since = ?since,
            tags = ?tags,
            url = %self.base_url,
            "pulling incremental sync"
        );

        // Increment sync counter.
        self.sync_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        // Return empty sync response -- actual HTTP transport is out of scope.
        Ok(SyncResponse {
            updated: Vec::new(),
            deleted: Vec::new(),
            server_time: Utc::now(),
            tombstones: Vec::new(),
            checksum: None,
        })
    }

    /// Perform a full sync check by comparing local and server checksums.
    ///
    /// Returns `true` if checksums match (cache is consistent), `false` if
    /// a full re-sync is needed. The server checksum is obtained from
    /// the sync response.
    ///
    /// # Parameters
    /// - `team_id`: The team to check.
    /// - `local_checksum`: Checksum computed from the local cache.
    pub async fn full_sync_check(
        &self,
        team_id: &str,
        local_checksum: &str,
    ) -> Result<bool, MemoryError> {
        tracing::debug!(
            team_id = team_id,
            local_checksum = local_checksum,
            url = %self.base_url,
            "performing full sync check"
        );

        // In the stub implementation, return a response with a checksum.
        // Actual HTTP call: GET {base_url}/api/v1/teams/{team_id}/checksum
        // For now, always return true (consistent) since there's no real server.
        Ok(true)
    }

    /// Check if a full sync check is due based on the incremental sync counter.
    pub fn is_full_sync_due(&self) -> bool {
        let count = self.sync_count.load(std::sync::atomic::Ordering::Relaxed);
        count > 0 && count % FULL_SYNC_CHECK_INTERVAL == 0
    }

    /// Reset the sync counter (e.g., after a full sync).
    pub fn reset_sync_count(&self) {
        self.sync_count
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    /// Get the current sync count.
    pub fn sync_count(&self) -> u32 {
        self.sync_count.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Get the base URL.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Whether an auth token is configured.
    pub fn has_auth(&self) -> bool {
        self.auth_token.is_some()
    }

    /// Push a nomination payload to the team pool.
    ///
    /// In the actual implementation this would POST to
    /// `{base_url}/api/v1/teams/{team_id}/nominations`.
    /// For now, returns `Ok(())` as a stub.
    pub async fn push_nomination(
        &self,
        team_id: &str,
        payload: &NominationPayload,
    ) -> Result<(), MemoryError> {
        tracing::debug!(
            team_id = team_id,
            category = %payload.category,
            score = payload.original_score,
            url = %self.base_url,
            "pushing nomination (stub)"
        );
        Ok(())
    }

    /// Submit a governance review decision to the server.
    ///
    /// POST {base_url}/api/v1/teams/{team_id}/reviews
    /// Stub implementation: logs and returns Ok(()).
    pub async fn submit_review(
        &self,
        team_id: &str,
        bullet_hash: &str,
        decision: &crate::governance::GovernanceDecision,
    ) -> Result<(), MemoryError> {
        tracing::debug!(
            team_id = team_id,
            hash = bullet_hash,
            decision = ?decision,
            url = %self.base_url,
            "submitting review (stub)"
        );
        Ok(())
    }

    /// Report a mandatory override deviation to the server for audit trail.
    ///
    /// POST {base_url}/api/v1/teams/{team_id}/deviations
    /// Stub implementation: logs and returns Ok(()).
    pub async fn report_deviation(
        &self,
        team_id: &str,
        bullet_id: &str,
        reason: &str,
        expires: DateTime<Utc>,
        author_id: &str,
    ) -> Result<(), MemoryError> {
        tracing::info!(
            team_id = team_id,
            bullet_id = bullet_id,
            reason = reason,
            expires = %expires,
            author_id = author_id,
            url = %self.base_url,
            "reporting mandatory override deviation (stub)"
        );
        Ok(())
    }

    /// Pull the team's tag taxonomy from the server.
    ///
    /// GET {base_url}/api/v1/teams/{team_id}/taxonomy
    /// Stub implementation: returns an empty `TagTaxonomy`.
    pub async fn pull_taxonomy(
        &self,
        team_id: &str,
    ) -> Result<crate::taxonomy::TagTaxonomy, MemoryError> {
        tracing::debug!(
            team_id = team_id,
            url = %self.base_url,
            "pulling taxonomy (stub)"
        );

        Ok(crate::taxonomy::TagTaxonomy::new(
            0,
            chrono::Utc::now(),
            std::collections::HashMap::new(),
            std::collections::HashMap::new(),
        ))
    }

    /// Fetch all pending bullets from the server for review.
    ///
    /// GET {base_url}/api/v1/teams/{team_id}/pending
    /// Stub implementation: returns empty Vec.
    pub async fn fetch_pending(
        &self,
        team_id: &str,
    ) -> Result<Vec<TeamBullet>, MemoryError> {
        tracing::debug!(
            team_id = team_id,
            url = %self.base_url,
            "fetching pending bullets (stub)"
        );
        Ok(Vec::new())
    }

    /// Push an urgent supersede proposal (immediate application).
    ///
    /// PUT {base_url}/api/v1/teams/{team_id}/supersede
    /// Stub implementation: logs and returns Ok(()).
    pub async fn push_supersede(
        &self,
        team_id: &str,
        proposal: &crate::supersede::SupersedeProposal,
    ) -> Result<(), MemoryError> {
        tracing::debug!(
            team_id = team_id,
            origin_id = %proposal.origin_id,
            author = %proposal.author_id,
            url = %self.base_url,
            "pushing supersede (stub)"
        );
        Ok(())
    }

    /// Submit a supersede proposal for governance review.
    ///
    /// POST {base_url}/api/v1/teams/{team_id}/supersede/review
    /// Stub implementation: logs and returns Ok(()).
    pub async fn push_supersede_for_review(
        &self,
        team_id: &str,
        proposal: &crate::supersede::SupersedeProposal,
    ) -> Result<(), MemoryError> {
        tracing::debug!(
            team_id = team_id,
            origin_id = %proposal.origin_id,
            author = %proposal.author_id,
            url = %self.base_url,
            "pushing supersede for review (stub)"
        );
        Ok(())
    }

    /// Notify the server to re-evaluate a team bullet after supersede.
    ///
    /// POST {base_url}/api/v1/teams/{team_id}/re-evaluate/{origin_id}
    /// Stub implementation: logs and returns Ok(()).
    pub async fn notify_re_evaluate(
        &self,
        team_id: &str,
        origin_id: &str,
    ) -> Result<(), MemoryError> {
        tracing::debug!(
            team_id = team_id,
            origin_id = origin_id,
            url = %self.base_url,
            "notifying re-evaluate (stub)"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sync_client_creation() {
        let client = AceSyncClient::new(
            "https://ace.example.com".to_string(),
            Some("my-token".to_string()),
        );
        assert_eq!(client.base_url(), "https://ace.example.com");
        assert!(client.has_auth());
    }

    #[test]
    fn test_sync_client_no_auth() {
        let client = AceSyncClient::new("https://ace.example.com".to_string(), None);
        assert_eq!(client.base_url(), "https://ace.example.com");
        assert!(!client.has_auth());
    }

    #[tokio::test]
    async fn test_pull_incremental_returns_empty() {
        let client = AceSyncClient::new("https://ace.example.com".to_string(), None);
        let response = client
            .pull_incremental("test-team", None, None)
            .await
            .expect("pull should succeed");

        assert!(response.updated.is_empty());
        assert!(response.deleted.is_empty());
        assert!(response.tombstones.is_empty());
        assert!(response.checksum.is_none());
    }

    #[tokio::test]
    async fn test_pull_incremental_with_since() {
        let client = AceSyncClient::new("https://ace.example.com".to_string(), None);
        let since = Utc::now();
        let response = client
            .pull_incremental("test-team", Some(since), None)
            .await
            .expect("pull should succeed");

        assert!(response.updated.is_empty());
        assert!(response.deleted.is_empty());
        // server_time should be close to now
        let elapsed = (Utc::now() - response.server_time)
            .num_seconds()
            .unsigned_abs();
        assert!(elapsed < 5);
    }

    #[tokio::test]
    async fn test_pull_incremental_with_tags() {
        let client = AceSyncClient::new("https://ace.example.com".to_string(), None);
        let tags = vec!["rust".to_string(), "backend".to_string()];
        let response = client
            .pull_incremental("test-team", None, Some(&tags))
            .await
            .expect("pull should succeed");

        assert!(response.updated.is_empty());
        assert!(response.tombstones.is_empty());
    }

    #[test]
    fn test_sync_response_serde_roundtrip() {
        let response = SyncResponse {
            updated: Vec::new(),
            deleted: vec!["hash1".to_string(), "hash2".to_string()],
            server_time: Utc::now(),
            tombstones: vec![Tombstone::new("hash3".to_string())],
            checksum: Some("abc123".to_string()),
        };

        let json = serde_json::to_string(&response).expect("serialize");
        let deserialized: SyncResponse = serde_json::from_str(&json).expect("deserialize");

        assert!(deserialized.updated.is_empty());
        assert_eq!(deserialized.deleted.len(), 2);
        assert_eq!(deserialized.deleted[0], "hash1");
        assert_eq!(deserialized.deleted[1], "hash2");
        assert_eq!(deserialized.tombstones.len(), 1);
        assert_eq!(deserialized.tombstones[0].hash, "hash3");
        assert_eq!(deserialized.checksum, Some("abc123".to_string()));
    }

    #[test]
    fn test_sync_response_backward_compat_no_tombstones() {
        // Old-format JSON without tombstones/checksum should deserialize correctly.
        let json = r#"{
            "updated": [],
            "deleted": ["hash1"],
            "server_time": "2026-03-16T00:00:00Z"
        }"#;

        let response: SyncResponse = serde_json::from_str(json).expect("deserialize");
        assert!(response.tombstones.is_empty());
        assert!(response.checksum.is_none());
        assert_eq!(response.deleted.len(), 1);
    }

    #[test]
    fn test_sync_count_and_full_sync_due() {
        let client = AceSyncClient::new("https://ace.example.com".to_string(), None);
        assert_eq!(client.sync_count(), 0);
        assert!(!client.is_full_sync_due());
    }

    #[tokio::test]
    async fn test_full_sync_due_after_interval() {
        let client = AceSyncClient::new("https://ace.example.com".to_string(), None);

        // Pull 10 times to trigger full sync check.
        for _ in 0..FULL_SYNC_CHECK_INTERVAL {
            client
                .pull_incremental("team", None, None)
                .await
                .expect("ok");
        }

        assert_eq!(client.sync_count(), FULL_SYNC_CHECK_INTERVAL);
        assert!(client.is_full_sync_due());
    }

    #[tokio::test]
    async fn test_full_sync_check_stub_returns_true() {
        let client = AceSyncClient::new("https://ace.example.com".to_string(), None);
        let result = client
            .full_sync_check("team", "some-checksum")
            .await
            .expect("ok");
        assert!(result);
    }

    #[test]
    fn test_reset_sync_count() {
        let client = AceSyncClient::new("https://ace.example.com".to_string(), None);
        client
            .sync_count
            .store(15, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(client.sync_count(), 15);

        client.reset_sync_count();
        assert_eq!(client.sync_count(), 0);
        assert!(!client.is_full_sync_due());
    }
}
