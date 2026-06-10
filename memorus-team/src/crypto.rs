//! HMAC-SHA256 signing/verification for mandatory-enforcement attestations.
//!
//! # Threat model
//!
//! A team bullet may be honored as `Mandatory` (prepended into the agent's
//! context at top score) only when its provenance is trusted. For network-/
//! file-sourced bullets, trust means a valid HMAC over a canonical, injective
//! input that BINDS the things an attacker would otherwise swap:
//!
//! * `content_hash`  — the immutable identity of the rule text. Binding this
//!   (not the mutable bullet UUID) stops transplanting a captured signature
//!   onto attacker-chosen content.
//! * `enforcement`   — anti-downgrade/upgrade: a tag for `Suggested` cannot be
//!   replayed as `Mandatory`.
//! * `team_id`       — anti cross-scope replay (a `team:X` tag into `team:Y`).
//! * `server_id`     — anti-transplant across servers; pairs with the
//!   `trusted_server_ids` allowlist.
//! * `not_after`     — anti-replay: an expired attestation is rejected.
//!
//! The canonical input is **length-framed** (each field is `le32(len) || bytes`)
//! under a domain-separation prefix, so it is injective: no two distinct field
//! tuples can produce the same bytes (which a printable separator like `|`
//! would allow when the separator can appear inside a field).
//!
//! # Known limitation (documented, not fixed here)
//!
//! HMAC is symmetric: any holder of the shared key can MINT a valid tag. This
//! is acceptable for the present-day local/git-fallback gate, but the federated
//! transport phase MUST migrate to an asymmetric scheme (ed25519) where clients
//! hold only a verify-only public key. That migration is the #1 transport task.

use hmac::{Hmac, Mac};
use sha2::Sha256;

use crate::types::Enforcement;

type HmacSha256 = Hmac<Sha256>;

const DOMAIN_MANDATORY: &[u8] = b"memorus-mandatory-v1";
const DOMAIN_SERVER_MAC: &[u8] = b"memorus-server-mac-v1";

/// The canonical wire tag for an [`Enforcement`] level — the SINGLE source of
/// truth for both signing and verification, and for cross-language parity.
///
/// Lowercase ASCII, matching the Python team layer's wire strings. This is
/// deliberately independent of serde's PascalCase representation so the MAC
/// bytes are identical across Rust and Python signers/verifiers.
pub fn enforcement_tag(enforcement: &Enforcement) -> &'static [u8] {
    match enforcement {
        Enforcement::Suggested => b"suggested",
        Enforcement::Recommended => b"recommended",
        Enforcement::Mandatory => b"mandatory",
    }
}

/// Append `field` to `buf` framed as `le32(len) || field`.
fn frame(buf: &mut Vec<u8>, field: &[u8]) {
    buf.extend_from_slice(&(field.len() as u32).to_le_bytes());
    buf.extend_from_slice(field);
}

/// Build the injective, length-framed canonical input for a mandatory
/// attestation. See the module docs for the binding rationale.
pub fn canonical_mandatory_input(
    content_hash: &str,
    enforcement: &Enforcement,
    team_id: &str,
    server_id: &str,
    not_after_unix: i64,
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(96);
    buf.extend_from_slice(DOMAIN_MANDATORY);
    frame(&mut buf, content_hash.as_bytes());
    frame(&mut buf, enforcement_tag(enforcement));
    frame(&mut buf, team_id.as_bytes());
    frame(&mut buf, server_id.as_bytes());
    buf.extend_from_slice(&not_after_unix.to_le_bytes());
    buf
}

/// Lowercase-hex encode bytes (no external crate; matches `format!("{:02x}")`).
pub fn encode_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn decode_hex(s: &str) -> Option<Vec<u8>> {
    crate::config::decode_hex(s).ok()
}

/// Sign a mandatory attestation, returning a lowercase-hex tag.
pub fn sign_mandatory(
    key: &[u8],
    content_hash: &str,
    enforcement: &Enforcement,
    team_id: &str,
    server_id: &str,
    not_after_unix: i64,
) -> String {
    let input = canonical_mandatory_input(content_hash, enforcement, team_id, server_id, not_after_unix);
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts any key length");
    mac.update(&input);
    encode_hex(&mac.finalize().into_bytes())
}

/// Verify a mandatory attestation. Fails closed (returns `false`) on an expired
/// attestation, a bad-hex tag, a length mismatch, or any verification error.
/// The comparison is constant-time (`Mac::verify_slice`).
#[allow(clippy::too_many_arguments)]
pub fn verify_mandatory(
    key: &[u8],
    content_hash: &str,
    enforcement: &Enforcement,
    team_id: &str,
    server_id: &str,
    not_after_unix: i64,
    now_unix: i64,
    tag_hex: &str,
) -> bool {
    if now_unix > not_after_unix {
        return false; // expired
    }
    let Some(tag) = decode_hex(tag_hex) else {
        return false;
    };
    let input = canonical_mandatory_input(content_hash, enforcement, team_id, server_id, not_after_unix);
    let mut mac = match HmacSha256::new_from_slice(key) {
        Ok(m) => m,
        Err(_) => return false,
    };
    mac.update(&input);
    mac.verify_slice(&tag).is_ok()
}

/// Canonical input for a sync-server MAC over a response. Binds the sorted
/// bullet hashes, a server timestamp, a monotonic sequence (anti-rollback),
/// the team id, and the server identity (so `trusted_server_ids` is meaningful).
pub fn canonical_server_mac_input(
    sorted_hashes: &[String],
    server_time_unix: i64,
    seq: u64,
    team_id: &str,
    server_id: &str,
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(128);
    buf.extend_from_slice(DOMAIN_SERVER_MAC);
    buf.extend_from_slice(&(sorted_hashes.len() as u32).to_le_bytes());
    for h in sorted_hashes {
        frame(&mut buf, h.as_bytes());
    }
    buf.extend_from_slice(&server_time_unix.to_le_bytes());
    buf.extend_from_slice(&seq.to_le_bytes());
    frame(&mut buf, team_id.as_bytes());
    frame(&mut buf, server_id.as_bytes());
    buf
}

/// Sign a server MAC, returning a lowercase-hex tag.
pub fn sign_server_mac(
    key: &[u8],
    sorted_hashes: &[String],
    server_time_unix: i64,
    seq: u64,
    team_id: &str,
    server_id: &str,
) -> String {
    let input = canonical_server_mac_input(sorted_hashes, server_time_unix, seq, team_id, server_id);
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts any key length");
    mac.update(&input);
    encode_hex(&mac.finalize().into_bytes())
}

/// Verify a server MAC with anti-rollback and identity checks. Fails closed on:
/// a non-monotonic `seq` (`<= last_seq`), a `server_time` outside the freshness
/// window, a `server_id` not in `trusted_server_ids`, or a MAC mismatch.
#[allow(clippy::too_many_arguments)]
pub fn verify_server_mac(
    key: &[u8],
    sorted_hashes: &[String],
    server_time_unix: i64,
    seq: u64,
    team_id: &str,
    server_id: &str,
    tag_hex: &str,
    last_seq: u64,
    now_unix: i64,
    window_secs: i64,
    trusted_server_ids: &Option<Vec<String>>,
) -> bool {
    if seq <= last_seq {
        return false; // rollback / replay
    }
    if (now_unix - server_time_unix).abs() > window_secs {
        return false; // stale / future-dated
    }
    match trusted_server_ids {
        Some(ids) if ids.iter().any(|s| s == server_id) => {}
        _ => return false, // server identity not allowlisted
    }
    let Some(tag) = decode_hex(tag_hex) else {
        return false;
    };
    let input = canonical_server_mac_input(sorted_hashes, server_time_unix, seq, team_id, server_id);
    let mut mac = match HmacSha256::new_from_slice(key) {
        Ok(m) => m,
        Err(_) => return false,
    };
    mac.update(&input);
    mac.verify_slice(&tag).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &[u8] = b"test-shared-secret-key";
    const FAR: i64 = 9_000_000_000; // far-future not_after
    const NOW: i64 = 1_000_000_000;

    #[test]
    fn test_mandatory_round_trip() {
        let tag = sign_mandatory(KEY, "hashA", &Enforcement::Mandatory, "team1", "srv1", FAR);
        assert!(verify_mandatory(KEY, "hashA", &Enforcement::Mandatory, "team1", "srv1", FAR, NOW, &tag));
    }

    #[test]
    fn test_tamper_content_rejected() {
        let tag = sign_mandatory(KEY, "hashA", &Enforcement::Mandatory, "team1", "srv1", FAR);
        // Swap content → must fail (content binding).
        assert!(!verify_mandatory(KEY, "hashB", &Enforcement::Mandatory, "team1", "srv1", FAR, NOW, &tag));
    }

    #[test]
    fn test_downgrade_rejected() {
        // A tag minted for Suggested cannot be replayed as Mandatory.
        let tag = sign_mandatory(KEY, "hashA", &Enforcement::Suggested, "team1", "srv1", FAR);
        assert!(!verify_mandatory(KEY, "hashA", &Enforcement::Mandatory, "team1", "srv1", FAR, NOW, &tag));
    }

    #[test]
    fn test_cross_scope_rejected() {
        let tag = sign_mandatory(KEY, "hashA", &Enforcement::Mandatory, "teamX", "srv1", FAR);
        assert!(!verify_mandatory(KEY, "hashA", &Enforcement::Mandatory, "teamY", "srv1", FAR, NOW, &tag));
    }

    #[test]
    fn test_transplant_server_rejected() {
        let tag = sign_mandatory(KEY, "hashA", &Enforcement::Mandatory, "team1", "srvA", FAR);
        assert!(!verify_mandatory(KEY, "hashA", &Enforcement::Mandatory, "team1", "srvB", FAR, NOW, &tag));
    }

    #[test]
    fn test_wrong_key_rejected() {
        let tag = sign_mandatory(KEY, "hashA", &Enforcement::Mandatory, "team1", "srv1", FAR);
        assert!(!verify_mandatory(b"other-key", "hashA", &Enforcement::Mandatory, "team1", "srv1", FAR, NOW, &tag));
    }

    #[test]
    fn test_expired_rejected() {
        let tag = sign_mandatory(KEY, "hashA", &Enforcement::Mandatory, "team1", "srv1", NOW - 1);
        assert!(!verify_mandatory(KEY, "hashA", &Enforcement::Mandatory, "team1", "srv1", NOW - 1, NOW, &tag));
    }

    #[test]
    fn test_bad_and_empty_hex_rejected() {
        assert!(!verify_mandatory(KEY, "h", &Enforcement::Mandatory, "t", "s", FAR, NOW, "zz"));
        assert!(!verify_mandatory(KEY, "h", &Enforcement::Mandatory, "t", "s", FAR, NOW, ""));
    }

    #[test]
    fn test_canonical_input_is_injective() {
        // A separator-shifting attack: with a '|' join these two tuples would
        // collide; with length framing they must not.
        let a = canonical_mandatory_input("a", &Enforcement::Mandatory, "srv1", "x", FAR);
        let b = canonical_mandatory_input("a|mandatory|srv1", &Enforcement::Suggested, "", "x", FAR);
        assert_ne!(a, b);
    }

    #[test]
    fn test_enforcement_tag_lowercase_parity() {
        assert_eq!(enforcement_tag(&Enforcement::Mandatory), b"mandatory");
        assert_eq!(enforcement_tag(&Enforcement::Suggested), b"suggested");
        assert_eq!(enforcement_tag(&Enforcement::Recommended), b"recommended");
    }

    #[test]
    fn test_domain_separation() {
        // The mandatory and server-mac domains must never collide even with
        // matching field bytes.
        let m = canonical_mandatory_input("h", &Enforcement::Mandatory, "t", "s", 0);
        let s = canonical_server_mac_input(&["h".to_string()], 0, 1, "t", "s");
        assert_ne!(m, s);
    }

    #[test]
    fn test_server_mac_round_trip_and_rollback() {
        let hashes = vec!["h1".to_string(), "h2".to_string()];
        let trusted = Some(vec!["srv1".to_string()]);
        let tag = sign_server_mac(KEY, &hashes, NOW, 5, "team1", "srv1");
        // Valid: seq > last_seq, in window, allowlisted.
        assert!(verify_server_mac(KEY, &hashes, NOW, 5, "team1", "srv1", &tag, 4, NOW, 300, &trusted));
        // Rollback: seq <= last_seq.
        assert!(!verify_server_mac(KEY, &hashes, NOW, 5, "team1", "srv1", &tag, 5, NOW, 300, &trusted));
        // Stale: outside window.
        assert!(!verify_server_mac(KEY, &hashes, NOW, 5, "team1", "srv1", &tag, 4, NOW + 10_000, 300, &trusted));
        // Untrusted server identity.
        let untrusted = Some(vec!["srvOther".to_string()]);
        assert!(!verify_server_mac(KEY, &hashes, NOW, 5, "team1", "srv1", &tag, 4, NOW, 300, &untrusted));
        // No allowlist → trust none.
        assert!(!verify_server_mac(KEY, &hashes, NOW, 5, "team1", "srv1", &tag, 4, NOW, 300, &None));
    }
}
