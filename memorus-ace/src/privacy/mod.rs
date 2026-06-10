//! Privacy sanitization engine with 13 built-in PII layers and support for
//! custom patterns.
//!
//! [`PrivacyEngine`] is designed to be reusable across any module that needs
//! text sanitization. It is independent of the reflector pipeline.

pub mod patterns;
pub mod types;

use types::{
    CompiledCustomPattern, CustomPattern, FilteredItem, InvalidCustomPattern, SanitizeResult,
};

use crate::privacy::patterns::builtin_layers;

/// Privacy sanitization engine.
///
/// Applies 13 built-in PII detection layers plus any user-supplied custom
/// patterns. Built-in layers cannot be disabled or removed.
pub struct PrivacyEngine {
    custom_patterns: Vec<CompiledCustomPattern>,
}

impl Default for PrivacyEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl PrivacyEngine {
    /// Create a new engine with only the 13 built-in PII layers.
    pub fn new() -> Self {
        Self {
            custom_patterns: Vec::new(),
        }
    }

    /// Create a new engine with built-in layers plus a set of custom patterns.
    ///
    /// Any pattern whose regex fails to compile is silently skipped (logged at
    /// warn level). Use [`try_with_custom_patterns`](Self::try_with_custom_patterns)
    /// when invalid user-supplied patterns must fail loudly instead.
    pub fn with_custom_patterns(patterns: Vec<CustomPattern>) -> Self {
        let compiled = patterns
            .into_iter()
            .filter_map(compile_custom_pattern)
            .collect();
        Self {
            custom_patterns: compiled,
        }
    }

    /// Fail-closed sibling of [`with_custom_patterns`](Self::with_custom_patterns):
    /// any custom pattern whose regex fails to compile aborts construction with
    /// the offending pattern name + regex error. Used when patterns come from
    /// user config, where a bad regex is a configuration error that must surface
    /// loudly rather than silently disable PII redaction.
    pub fn try_with_custom_patterns(
        patterns: Vec<CustomPattern>,
    ) -> Result<Self, InvalidCustomPattern> {
        let mut compiled = Vec::with_capacity(patterns.len());
        for p in patterns {
            match regex::Regex::new(&p.regex_str) {
                Ok(re) => compiled.push(CompiledCustomPattern {
                    name: p.name,
                    compiled: re,
                    replacement: p.replacement,
                }),
                Err(e) => {
                    return Err(InvalidCustomPattern {
                        name: p.name,
                        regex: p.regex_str,
                        source: e,
                    })
                }
            }
        }
        Ok(Self {
            custom_patterns: compiled,
        })
    }

    /// Add a single custom pattern at runtime. If the regex fails to compile
    /// it is silently skipped (logged at warn level).
    pub fn add_pattern(&mut self, pattern: CustomPattern) {
        if let Some(compiled) = compile_custom_pattern(pattern) {
            self.custom_patterns.push(compiled);
        }
    }

    /// Sanitize `text` by running all built-in and custom PII layers.
    ///
    /// Each layer is applied sequentially. The `FilteredItem::position` field
    /// records byte offsets in the text *as it existed before that layer's
    /// replacements were applied* (i.e., positions are relative to the input of
    /// that specific layer, not the original input).
    pub fn sanitize(&self, text: &str) -> SanitizeResult {
        let mut current = text.to_string();
        let mut all_filtered: Vec<FilteredItem> = Vec::new();

        // Phase 1: built-in 13 layers
        for (re, layer) in builtin_layers() {
            let (replaced, items) =
                apply_layer(&current, re, layer.name, layer.replacement);
            all_filtered.extend(items);
            current = replaced;
        }

        // Phase 2: custom patterns
        for cp in &self.custom_patterns {
            let (replaced, items) =
                apply_layer(&current, &cp.compiled, &cp.name, &cp.replacement);
            all_filtered.extend(items);
            current = replaced;
        }

        SanitizeResult {
            clean: current,
            filtered: all_filtered,
        }
    }
}

/// Apply a single regex layer to `text`, returning the replaced text and a
/// list of [`FilteredItem`]s describing each match.
fn apply_layer(
    text: &str,
    re: &regex::Regex,
    layer_name: &str,
    replacement: &str,
) -> (String, Vec<FilteredItem>) {
    let mut items: Vec<FilteredItem> = Vec::new();

    // Collect all matches first (to record positions in the pre-replacement text).
    let matches: Vec<regex::Match<'_>> = re.find_iter(text).collect();
    if matches.is_empty() {
        return (text.to_string(), items);
    }

    for m in &matches {
        items.push(FilteredItem {
            layer: layer_name.to_string(),
            original: m.as_str().to_string(),
            replacement: replacement.to_string(),
            position: (m.start(), m.end()),
        });
    }

    let replaced = re.replace_all(text, replacement).into_owned();
    (replaced, items)
}

/// Try to compile a [`CustomPattern`] into a [`CompiledCustomPattern`].
/// Returns `None` (and logs a warning) if the regex is invalid.
fn compile_custom_pattern(p: CustomPattern) -> Option<CompiledCustomPattern> {
    match regex::Regex::new(&p.regex_str) {
        Ok(compiled) => Some(CompiledCustomPattern {
            name: p.name,
            compiled,
            replacement: p.replacement,
        }),
        Err(e) => {
            tracing::warn!(
                pattern_name = %p.name,
                error = %e,
                "Failed to compile custom privacy pattern; skipping"
            );
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- Layer 1: API Keys ---------------------------------------------------

    #[test]
    fn test_api_key_openai() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("key is sk-abc123def456ghi789jkl012mno345pqr678");
        assert!(r.clean.contains("[REDACTED:API_KEY]"));
        assert!(!r.clean.contains("sk-abc123"));
        assert_eq!(r.filtered.len(), 1);
        assert_eq!(r.filtered[0].layer, "api_key");
    }

    #[test]
    fn test_api_key_openai_proj_and_underscore() {
        // Widened to match the modern `sk-proj-` prefix and `_`/`-` in the body
        // (was `[a-zA-Z0-9]`, which missed these). Mirrors Python `openai_key`.
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("key=sk-proj-abc_def-ghi123jkl456mno789pqr");
        assert!(r.clean.contains("[REDACTED:API_KEY]"));
        assert!(!r.clean.contains("sk-proj-"), "openai token leaked: {}", r.clean);
    }

    #[test]
    fn test_api_key_github() {
        // Bare token (no keyword label): the api_key layer is the attribution.
        // A `token:`-labelled github key is still redacted, but the secrets
        // layer (which now includes the `token` keyword) wins the final token —
        // see `test_labelled_github_token_still_redacted`. Either way the body
        // never survives, which is the security contract.
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghij");
        assert!(r.clean.contains("[REDACTED:API_KEY]"));
        assert_eq!(r.filtered[0].layer, "api_key");
    }

    #[test]
    fn test_labelled_github_token_still_redacted() {
        // `token: ghp_...` — api_key fires first (so the body is gone), then the
        // secrets layer re-wraps the placeholder. The secret body must NOT
        // survive regardless of which sentinel wins.
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("token: ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghij");
        assert!(
            !r.clean.contains("ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghij"),
            "github token body leaked: {}",
            r.clean
        );
        assert_eq!(r.filtered[0].layer, "api_key");
    }

    #[test]
    fn test_api_key_github_oauth() {
        // gho_ OAuth app token (previously missed; only ghp_ was covered).
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("auth: gho_ABCDEFGHIJKLMNOPQRSTUVWX");
        assert!(r.clean.contains("[REDACTED:API_KEY]"));
        assert!(!r.clean.contains("gho_"), "github oauth token leaked: {}", r.clean);
    }

    #[test]
    fn test_api_key_github_app_install() {
        // ghs_ GitHub App installation token (previously missed).
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("ghs_ABCDEFGHIJKLMNOPQRSTUVWX");
        assert!(r.clean.contains("[REDACTED:API_KEY]"));
        assert!(!r.clean.contains("ghs_"), "github app token leaked: {}", r.clean);
    }

    #[test]
    fn test_api_key_github_refresh() {
        // ghr_ refresh token (previously missed).
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("ghr_ABCDEFGHIJKLMNOPQRSTUVWX");
        assert!(r.clean.contains("[REDACTED:API_KEY]"));
        assert!(!r.clean.contains("ghr_"), "github refresh token leaked: {}", r.clean);
    }

    #[test]
    fn test_api_key_github_fine_grained_pat() {
        // github_pat_ fine-grained PAT (previously missed).
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("github_pat_ABCDEFGHIJKLMNOPQRSTUVWX1234");
        assert!(r.clean.contains("[REDACTED:API_KEY]"));
        assert!(
            !r.clean.contains("github_pat_"),
            "github fine-grained PAT leaked: {}",
            r.clean
        );
    }

    #[test]
    fn test_api_key_anthropic() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("sk-ant-api03-abcdefghijklmnopqrstu");
        assert!(r.clean.contains("[REDACTED:API_KEY]"));
    }

    #[test]
    fn test_api_key_groq() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("gsk_abcdefghijklmnopqrstuvwx");
        assert!(r.clean.contains("[REDACTED:API_KEY]"));
    }

    // -- Layer 2: OAuth Tokens -----------------------------------------------

    #[test]
    fn test_oauth_bearer() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("Header: bearer=eyAbcDefGhiJklMnoPqrS");
        assert!(r.clean.contains("[REDACTED:OAUTH_TOKEN]"));
        assert_eq!(r.filtered.iter().filter(|f| f.layer == "oauth_token").count(), 1);
    }

    #[test]
    fn test_oauth_token_equals() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("token=abcdefghijklmnopqrstuvwxyz");
        assert!(r.clean.contains("[REDACTED:OAUTH_TOKEN]"));
    }

    #[test]
    fn test_oauth_token_colon() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("oauth: abcdefghijklmnopqrstuvwxyz");
        assert!(r.clean.contains("[REDACTED:OAUTH_TOKEN]"));
    }

    // -- Layer 3: JWT --------------------------------------------------------

    #[test]
    fn test_jwt_token() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c");
        assert!(r.clean.contains("[REDACTED:JWT]"));
        assert!(!r.clean.contains("eyJhbGci"));
    }

    #[test]
    fn test_jwt_minimal() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("eyJ0123456789.eyJ0123456789.sig0123456789");
        assert!(r.clean.contains("[REDACTED:JWT]"));
    }

    // -- Layer 3b: Generic API-key parameters --------------------------------

    #[test]
    fn test_api_key_param_apikey() {
        // `apikey=` is NOT caught by the oauth_token layer (no bearer/oauth/token
        // keyword); the dedicated api_key_param layer redacts it. Mirrors Python.
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("apikey=xyz789_secret_value");
        assert!(r.clean.contains("[REDACTED:API_KEY_PARAM]"));
        assert!(!r.clean.contains("xyz789_secret_value"), "api key value leaked: {}", r.clean);
    }

    #[test]
    fn test_api_key_param_dashed() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("api-key: my-secret-value-123");
        assert!(r.clean.contains("[REDACTED:API_KEY_PARAM]"));
        assert!(!r.clean.contains("my-secret-value-123"), "api key value leaked: {}", r.clean);
    }

    // -- Layer 4: AWS Credentials --------------------------------------------

    #[test]
    fn test_aws_access_key_id() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("AKIAIOSFODNN7EXAMPLE");
        assert!(r.clean.contains("[REDACTED:AWS_CREDENTIALS]"));
    }

    #[test]
    fn test_aws_secret_key() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY12");
        assert!(r.clean.contains("[REDACTED:AWS_CREDENTIALS]"));
    }

    // -- Layer 5: Email ------------------------------------------------------

    #[test]
    fn test_email_basic() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("contact user@example.com for info");
        assert!(r.clean.contains("[REDACTED:EMAIL]"));
        assert!(!r.clean.contains("user@example.com"));
    }

    #[test]
    fn test_email_complex() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("send to first.last+tag@sub.domain.org");
        assert!(r.clean.contains("[REDACTED:EMAIL]"));
    }

    // -- Layer 6: Phone ------------------------------------------------------

    #[test]
    fn test_phone_international() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("call +1-555-123-4567 now");
        assert!(r.clean.contains("[REDACTED:PHONE]"));
    }

    #[test]
    fn test_phone_dots() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("phone: +44.7911123456");
        assert!(r.clean.contains("[REDACTED:PHONE]"));
    }

    // -- Layer 7: Credit Card ------------------------------------------------

    #[test]
    fn test_credit_card_dashes() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("card: 4111-1111-1111-1111");
        assert!(r.clean.contains("[REDACTED:CREDIT_CARD]"));
    }

    #[test]
    fn test_credit_card_spaces() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("card: 4111 1111 1111 1111");
        assert!(r.clean.contains("[REDACTED:CREDIT_CARD]"));
    }

    // -- Layer 8: SSN --------------------------------------------------------

    #[test]
    fn test_ssn_basic() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("SSN: 123-45-6789");
        assert!(r.clean.contains("[REDACTED:SSN]"));
    }

    #[test]
    fn test_ssn_another() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("ssn is 987-65-4321");
        assert!(r.clean.contains("[REDACTED:SSN]"));
    }

    // -- Layer 9: Private Key ------------------------------------------------

    #[test]
    fn test_private_key_rsa() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize(
            "-----BEGIN RSA PRIVATE KEY-----\n\
             MIIEowIBAAKCAQEAabc123secretbodymaterial\n\
             -----END RSA PRIVATE KEY-----",
        );
        assert!(r.clean.contains("[REDACTED:PRIVATE_KEY]"));
        // The base64 key body must be removed, not just the header.
        assert!(
            !r.clean.contains("MIIEow"),
            "key body leaked: {}",
            r.clean
        );
        assert!(!r.clean.contains("secretbodymaterial"), "key body leaked: {}", r.clean);
    }

    #[test]
    fn test_private_key_generic() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize(
            "-----BEGIN PRIVATE KEY-----\n\
             MIIBVwIBADANBgkqhkiG9w0BsecretdataXYZ\n\
             -----END PRIVATE KEY-----",
        );
        assert!(r.clean.contains("[REDACTED:PRIVATE_KEY]"));
        assert!(!r.clean.contains("secretdataXYZ"), "key body leaked: {}", r.clean);
    }

    #[test]
    fn test_private_key_ec() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize(
            "-----BEGIN EC PRIVATE KEY-----\n\
             MHcCAQEEIecprivatekeybytes\n\
             -----END EC PRIVATE KEY-----",
        );
        assert!(r.clean.contains("[REDACTED:PRIVATE_KEY]"));
        assert!(!r.clean.contains("ecprivatekeybytes"), "key body leaked: {}", r.clean);
    }

    #[test]
    fn test_private_key_openssh_body_redacted() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize(
            "-----BEGIN OPENSSH PRIVATE KEY-----\n\
             b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQopenSSHsecret\n\
             -----END OPENSSH PRIVATE KEY-----",
        );
        assert!(r.clean.contains("[REDACTED:PRIVATE_KEY]"));
        assert!(!r.clean.contains("openSSHsecret"), "key body leaked: {}", r.clean);
    }

    // -- Layer 10: DB Connection ---------------------------------------------

    #[test]
    fn test_db_connection_postgres() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("url: postgres://user:pass@host:5432/db");
        assert!(r.clean.contains("[REDACTED:DB_CONNECTION]"));
    }

    #[test]
    fn test_db_connection_redis() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("cache: redis://localhost:6379");
        assert!(r.clean.contains("[REDACTED:DB_CONNECTION]"));
    }

    #[test]
    fn test_db_connection_mongodb() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("mongodb://admin:secret@cluster.example.com/mydb");
        assert!(r.clean.contains("[REDACTED:DB_CONNECTION]"));
    }

    #[test]
    fn test_db_connection_postgresql_long_form() {
        // `postgresql://` (the `ql` long form) was previously missed. Mirrors Python.
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("url: postgresql://user:pass@host:5432/db");
        assert!(r.clean.contains("[REDACTED:DB_CONNECTION]"));
        assert!(!r.clean.contains("user:pass"), "db creds leaked: {}", r.clean);
    }

    #[test]
    fn test_db_connection_amqp() {
        // `amqp://` (RabbitMQ) was previously missed. Mirrors Python.
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("broker: amqp://guest:guest@rabbit.host/vhost");
        assert!(r.clean.contains("[REDACTED:DB_CONNECTION]"));
        assert!(!r.clean.contains("guest:guest"), "amqp creds leaked: {}", r.clean);
    }

    // -- Layer 11: Secrets ---------------------------------------------------

    #[test]
    fn test_secrets_password() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("password=mysecretpass123");
        assert!(r.clean.contains("[REDACTED:SECRET]"));
        assert!(!r.clean.contains("mysecretpass123"));
    }

    #[test]
    fn test_secrets_secret_colon() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("SECRET: verysecretvalue");
        assert!(r.clean.contains("[REDACTED:SECRET]"));
    }

    #[test]
    fn test_secrets_pwd() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("pwd = hunter2");
        assert!(r.clean.contains("[REDACTED:SECRET]"));
    }

    #[test]
    fn test_secrets_token_short_value() {
        // A SHORT `token=` value (< 20 chars) is below the oauth_token length
        // floor, so it must be caught by the secrets layer (Python parity).
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("token=abc123");
        assert!(r.clean.contains("[REDACTED"), "short token leaked: {}", r.clean);
        assert!(!r.clean.contains("abc123"), "short token value leaked: {}", r.clean);
    }

    #[test]
    fn test_secrets_credential_any_value() {
        // `credential=` has no dedicated layer; the secrets layer must redact it
        // regardless of value length (Python `password_field` parity).
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("credential=xy");
        assert!(r.clean.contains("[REDACTED:SECRET]"), "credential leaked: {}", r.clean);
        assert!(!r.clean.contains("=xy"), "credential value leaked: {}", r.clean);
    }

    #[test]
    fn test_secrets_credential_colon() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("credential: s3cr3t-value");
        assert!(r.clean.contains("[REDACTED:SECRET]"));
        assert!(!r.clean.contains("s3cr3t-value"), "credential value leaked: {}", r.clean);
    }

    // -- Layer 12: File Paths ------------------------------------------------

    #[test]
    fn test_file_path_windows() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize(r"file at C:\Users\JohnDoe");
        assert!(r.clean.contains("[USER_PATH]"));
        assert!(!r.clean.contains("JohnDoe"));
    }

    #[test]
    fn test_file_path_windows_other_drive() {
        // Any drive letter, not just C:, is redacted (was `C:\Users\`). Mirrors Python.
        let engine = PrivacyEngine::new();
        let r = engine.sanitize(r"file at D:\Users\JaneDoe\config");
        assert!(r.clean.contains("[USER_PATH]"));
        assert!(!r.clean.contains("JaneDoe"), "username leaked: {}", r.clean);
    }

    #[test]
    fn test_file_path_linux() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("file at /home/johndoe");
        assert!(r.clean.contains("[USER_PATH]"));
        assert!(!r.clean.contains("johndoe"));
    }

    #[test]
    fn test_file_path_mac() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("path: /Users/janedoe");
        assert!(r.clean.contains("[USER_PATH]"));
        assert!(!r.clean.contains("janedoe"));
    }

    // -- Normal text is not filtered -----------------------------------------

    #[test]
    fn test_normal_text_not_filtered() {
        let engine = PrivacyEngine::new();
        let text = "This is a perfectly normal sentence about Rust programming.";
        let r = engine.sanitize(text);
        assert_eq!(r.clean, text);
        assert!(r.filtered.is_empty());
    }

    #[test]
    fn test_code_not_filtered() {
        let engine = PrivacyEngine::new();
        let text = "fn main() { let x = 42; println!(\"{x}\"); }";
        let r = engine.sanitize(text);
        assert_eq!(r.clean, text);
        assert!(r.filtered.is_empty());
    }

    // -- Mixed PII -----------------------------------------------------------

    #[test]
    fn test_mixed_pii() {
        let engine = PrivacyEngine::new();
        let text = "Contact user@example.com or call +1-555-1234567. \
                    Key: sk-abc123def456ghi789jkl012mno345pqr678";
        let r = engine.sanitize(text);
        assert!(r.clean.contains("[REDACTED:EMAIL]"));
        assert!(r.clean.contains("[REDACTED:PHONE]"));
        assert!(r.clean.contains("[REDACTED:API_KEY]"));
        assert!(r.filtered.len() >= 3);
    }

    #[test]
    fn test_mixed_secrets_and_db() {
        let engine = PrivacyEngine::new();
        let text = "Connect to postgres://admin:secret@localhost/db with password=hunter2";
        let r = engine.sanitize(text);
        assert!(r.clean.contains("[REDACTED:DB_CONNECTION]"));
        assert!(r.clean.contains("[REDACTED:SECRET]"));
    }

    // -- Custom patterns -----------------------------------------------------

    #[test]
    fn test_custom_pattern_via_constructor() {
        let custom = CustomPattern {
            name: "internal_id".to_string(),
            regex_str: r"INT-\d{6}".to_string(),
            replacement: "[REDACTED:INTERNAL_ID]".to_string(),
        };
        let engine = PrivacyEngine::with_custom_patterns(vec![custom]);
        let r = engine.sanitize("Reference: INT-123456");
        assert!(r.clean.contains("[REDACTED:INTERNAL_ID]"));
    }

    #[test]
    fn test_custom_pattern_via_add() {
        let mut engine = PrivacyEngine::new();
        engine.add_pattern(CustomPattern {
            name: "company_code".to_string(),
            regex_str: r"CORP-[A-Z]{4}".to_string(),
            replacement: "[REDACTED:COMPANY]".to_string(),
        });
        let r = engine.sanitize("Code is CORP-ABCD here");
        assert!(r.clean.contains("[REDACTED:COMPANY]"));
        assert_eq!(r.filtered[0].layer, "company_code");
    }

    #[test]
    fn test_invalid_custom_pattern_is_skipped() {
        let bad = CustomPattern {
            name: "broken".to_string(),
            regex_str: r"(unclosed".to_string(),
            replacement: "[GONE]".to_string(),
        };
        let engine = PrivacyEngine::with_custom_patterns(vec![bad]);
        // Engine should still work fine, just without the broken pattern.
        let r = engine.sanitize("test text");
        assert_eq!(r.clean, "test text");
        assert!(r.filtered.is_empty());
    }

    #[test]
    fn test_try_with_custom_patterns_ok() {
        let good = CustomPattern {
            name: "internal_id".to_string(),
            regex_str: r"INT-\d{6}".to_string(),
            replacement: "[REDACTED:INTERNAL_ID]".to_string(),
        };
        let engine = PrivacyEngine::try_with_custom_patterns(vec![good])
            .expect("valid pattern must compile");
        let r = engine.sanitize("Reference: INT-123456");
        assert!(r.clean.contains("[REDACTED:INTERNAL_ID]"));
    }

    #[test]
    fn test_try_with_custom_patterns_fails_loudly_on_invalid_regex() {
        // Fail-closed: an invalid user regex must abort construction, not be
        // silently dropped (which would leave the target data exposed).
        let bad = CustomPattern {
            name: "broken".to_string(),
            regex_str: r"(unclosed".to_string(),
            replacement: "[GONE]".to_string(),
        };
        let err = match PrivacyEngine::try_with_custom_patterns(vec![bad]) {
            Ok(_) => panic!("invalid regex must fail loudly"),
            Err(e) => e,
        };
        assert_eq!(err.name, "broken");
        assert!(err.to_string().contains("broken"));
    }

    // -- Edge cases ----------------------------------------------------------

    #[test]
    fn test_empty_input() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("");
        assert_eq!(r.clean, "");
        assert!(r.filtered.is_empty());
    }

    #[test]
    fn test_no_pii_input() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("Hello, World! Just some plain text here.");
        assert_eq!(r.clean, "Hello, World! Just some plain text here.");
        assert!(r.filtered.is_empty());
    }

    #[test]
    fn test_long_input() {
        let engine = PrivacyEngine::new();
        // Build a long text with an email buried in it.
        let padding = "word ".repeat(5000);
        let text = format!("{padding}user@example.com{padding}");
        let r = engine.sanitize(&text);
        assert!(r.clean.contains("[REDACTED:EMAIL]"));
        assert!(!r.clean.contains("user@example.com"));
        assert_eq!(r.filtered.len(), 1);
    }

    // -- PrivacyEngine standalone usage --------------------------------------

    #[test]
    fn test_engine_standalone() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("Send report to admin@corp.io");
        assert_eq!(r.clean, "Send report to [REDACTED:EMAIL]");
        assert_eq!(r.filtered.len(), 1);
        assert_eq!(r.filtered[0].layer, "email");
        assert_eq!(r.filtered[0].original, "admin@corp.io");
        assert_eq!(r.filtered[0].replacement, "[REDACTED:EMAIL]");
    }

    #[test]
    fn test_engine_position_tracking() {
        let engine = PrivacyEngine::new();
        let text = "email: user@test.com ok";
        let r = engine.sanitize(text);
        assert_eq!(r.filtered.len(), 1);
        let item = &r.filtered[0];
        // The email starts at byte 7 in the original text.
        assert_eq!(item.position.0, 7);
        assert_eq!(&text[item.position.0..item.position.1], "user@test.com");
    }

    #[test]
    fn test_engine_default_trait() {
        let engine = PrivacyEngine::default();
        let r = engine.sanitize("test");
        assert_eq!(r.clean, "test");
    }

    #[test]
    fn test_multiple_same_layer_matches() {
        let engine = PrivacyEngine::new();
        let r = engine.sanitize("a@b.com and c@d.com");
        assert_eq!(r.filtered.iter().filter(|f| f.layer == "email").count(), 2);
        assert!(!r.clean.contains("a@b.com"));
        assert!(!r.clean.contains("c@d.com"));
    }
}
