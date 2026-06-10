//! 13-layer PII regex definitions.
//!
//! Each layer uses `std::sync::LazyLock<Regex>` for one-time compilation.
//! Layers are ordered from most specific (API keys) to most general (file
//! paths) so that more specific patterns take priority when applied
//! sequentially.

use std::sync::LazyLock;

use regex::Regex;

/// Metadata for a single PII detection layer.
pub(crate) struct PiiLayer {
    /// Layer identifier (e.g. "api_key", "email").
    pub name: &'static str,
    /// The replacement text to insert when this layer matches.
    pub replacement: &'static str,
}

// ---------------------------------------------------------------------------
// Layer 1: API Keys
// ---------------------------------------------------------------------------

// UNION with Python `openai_key`/`anthropic_key`/`github_token`/`groq_key`:
// - `sk-(?:proj-)?[a-zA-Z0-9_\-]{20,}` widens the OpenAI class to include `_`
//   and `-` and the modern `sk-proj-` prefix (was `[a-zA-Z0-9]`, too narrow).
// - All four extra GitHub token prefixes (`gho_`/`ghs_`/`ghr_`/`github_pat_`)
//   are live credential types and were previously missed (only `ghp_`).
// - GitHub prefixes use `{20,}` (not the hard-coded 36) so longer tokens match.
pub(crate) static API_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(sk-ant-[a-zA-Z0-9\-]{20,}|sk-(?:proj-)?[a-zA-Z0-9_\-]{20,}|ghp_[a-zA-Z0-9]{20,}|gho_[a-zA-Z0-9]{20,}|ghs_[a-zA-Z0-9]{20,}|ghr_[a-zA-Z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|gsk_[a-zA-Z0-9]{20,})",
    )
    .expect("api_key regex must compile")
});

pub(crate) static API_KEY_LAYER: PiiLayer = PiiLayer {
    name: "api_key",
    replacement: "[REDACTED:API_KEY]",
};

// ---------------------------------------------------------------------------
// Layer 2: OAuth Tokens
// ---------------------------------------------------------------------------

pub(crate) static OAUTH_TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(bearer|oauth|token)\s*[:=]\s*[a-zA-Z0-9._\-]{20,}")
        .expect("oauth_token regex must compile")
});

pub(crate) static OAUTH_TOKEN_LAYER: PiiLayer = PiiLayer {
    name: "oauth_token",
    replacement: "[REDACTED:OAUTH_TOKEN]",
};

// ---------------------------------------------------------------------------
// Layer 3: JWT
// ---------------------------------------------------------------------------

pub(crate) static JWT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"eyJ[a-zA-Z0-9_\-]{10,}\.[a-zA-Z0-9_\-]{10,}\.[a-zA-Z0-9_\-]{10,}")
        .expect("jwt regex must compile")
});

pub(crate) static JWT_LAYER: PiiLayer = PiiLayer {
    name: "jwt",
    replacement: "[REDACTED:JWT]",
};

// ---------------------------------------------------------------------------
// Layer 3b: Generic API-key parameters (api_key=, access_token=, ...)
// ---------------------------------------------------------------------------

// UNION with Python `api_key_param`. Catches keyword-prefixed credentials
// (`api_key=`, `apikey=`, `api-key=`, `access_token=`, `auth_token=`) that are
// not bare provider tokens. Stops at whitespace/quote/comma/semicolon so only
// the value is consumed.
pub(crate) static API_KEY_PARAM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(api_key|apikey|api-key|access_token|auth_token)\s*[=:]\s*[^\s,;"']+"#)
        .expect("api_key_param regex must compile")
});

pub(crate) static API_KEY_PARAM_LAYER: PiiLayer = PiiLayer {
    name: "api_key_param",
    replacement: "[REDACTED:API_KEY_PARAM]",
};

// ---------------------------------------------------------------------------
// Layer 4: AWS Credentials
// ---------------------------------------------------------------------------

pub(crate) static AWS_CREDENTIALS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(AKIA[0-9A-Z]{16}|(?i)aws_secret_access_key\s*=\s*[A-Za-z0-9/+=]{40})")
        .expect("aws_credentials regex must compile")
});

pub(crate) static AWS_CREDENTIALS_LAYER: PiiLayer = PiiLayer {
    name: "aws_credentials",
    replacement: "[REDACTED:AWS_CREDENTIALS]",
};

// ---------------------------------------------------------------------------
// Layer 5: Email
// ---------------------------------------------------------------------------

pub(crate) static EMAIL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
        .expect("email regex must compile")
});

pub(crate) static EMAIL_LAYER: PiiLayer = PiiLayer {
    name: "email",
    replacement: "[REDACTED:EMAIL]",
};

// ---------------------------------------------------------------------------
// Layer 6: Phone
// ---------------------------------------------------------------------------

pub(crate) static PHONE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\+\d{1,3}[\-.\s]?\d{3,14}")
        .expect("phone regex must compile")
});

pub(crate) static PHONE_LAYER: PiiLayer = PiiLayer {
    name: "phone",
    replacement: "[REDACTED:PHONE]",
};

// ---------------------------------------------------------------------------
// Layer 7: Credit Card
// ---------------------------------------------------------------------------

pub(crate) static CREDIT_CARD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\d{4}[\-\s]?\d{4}[\-\s]?\d{4}[\-\s]?\d{4}")
        .expect("credit_card regex must compile")
});

pub(crate) static CREDIT_CARD_LAYER: PiiLayer = PiiLayer {
    name: "credit_card",
    replacement: "[REDACTED:CREDIT_CARD]",
};

// ---------------------------------------------------------------------------
// Layer 8: SSN
// ---------------------------------------------------------------------------

pub(crate) static SSN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\d{3}\-\d{2}\-\d{4}")
        .expect("ssn regex must compile")
});

pub(crate) static SSN_LAYER: PiiLayer = PiiLayer {
    name: "ssn",
    replacement: "[REDACTED:SSN]",
};

// ---------------------------------------------------------------------------
// Layer 9: Private Key
// ---------------------------------------------------------------------------

// `(?s)` enables dot-matches-newline so the body (base64 key material spanning
// many lines) is captured. The `[A-Z ]*` header/footer class covers OPENSSH,
// PGP, EC, DSA, RSA and plain PRIVATE KEY variants. The non-greedy `.*?` stops
// at the first matching END line so adjacent blocks are not merged.
pub(crate) static PRIVATE_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)-----BEGIN[A-Z ]*PRIVATE KEY-----.*?-----END[A-Z ]*PRIVATE KEY-----")
        .expect("private_key regex must compile")
});

pub(crate) static PRIVATE_KEY_LAYER: PiiLayer = PiiLayer {
    name: "private_key",
    replacement: "[REDACTED:PRIVATE_KEY]",
};

// ---------------------------------------------------------------------------
// Layer 10: Database Connection Strings
// ---------------------------------------------------------------------------

// UNION with Python `db_url_creds`: add `postgresql` (the `ql` long form) and
// `amqp` (RabbitMQ) schemes that were previously missed.
pub(crate) static DB_CONNECTION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(postgres(?:ql)?|mysql|mongodb|redis|amqp)://[^\s]+")
        .expect("db_connection regex must compile")
});

pub(crate) static DB_CONNECTION_LAYER: PiiLayer = PiiLayer {
    name: "db_connection",
    replacement: "[REDACTED:DB_CONNECTION]",
};

// ---------------------------------------------------------------------------
// Layer 11: Generic Secrets
// ---------------------------------------------------------------------------

// UNION with Python `password_field`: add `token` and `credential` keywords.
// Python redacts `token=<any value>` and `credential=<any value>`; the Rust
// `oauth_token` layer only catches `token` values of length >= 20, so SHORT
// `token=<value>` and ALL `credential=<value>` previously slipped through. The
// keyword is added here (the most general keyword-anchored secret layer) so the
// cross-language union holds. Long `token=` values are still redacted earlier
// by `oauth_token`; this layer mops up the short ones the length floor misses.
pub(crate) static SECRETS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(password|secret|passwd|pwd|token|credential)\s*[:=]\s*\S+")
        .expect("secrets regex must compile")
});

pub(crate) static SECRETS_LAYER: PiiLayer = PiiLayer {
    name: "secrets",
    replacement: "[REDACTED:SECRET]",
};

// ---------------------------------------------------------------------------
// Layer 12: File Paths (user home directories)
// ---------------------------------------------------------------------------

// UNION with Python `win_user_path`: match any drive letter `[A-Z]:\Users\`,
// not just `C:` (was `C:\\Users\\`).
pub(crate) static FILE_PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"([A-Z]:\\Users\\|/home/|/Users/)[^\s/\\]+")
        .expect("file_path regex must compile")
});

pub(crate) static FILE_PATH_LAYER: PiiLayer = PiiLayer {
    name: "file_path",
    replacement: "[USER_PATH]",
};

// ---------------------------------------------------------------------------
// All layers in order (for iteration)
// ---------------------------------------------------------------------------

/// Returns the 13 built-in PII layers as `(regex, layer_info)` pairs,
/// ordered from most specific to most general.
pub(crate) fn builtin_layers() -> Vec<(&'static Regex, &'static PiiLayer)> {
    vec![
        (&*API_KEY_RE, &API_KEY_LAYER),
        (&*OAUTH_TOKEN_RE, &OAUTH_TOKEN_LAYER),
        (&*JWT_RE, &JWT_LAYER),
        (&*API_KEY_PARAM_RE, &API_KEY_PARAM_LAYER),
        (&*AWS_CREDENTIALS_RE, &AWS_CREDENTIALS_LAYER),
        (&*EMAIL_RE, &EMAIL_LAYER),
        (&*PHONE_RE, &PHONE_LAYER),
        (&*CREDIT_CARD_RE, &CREDIT_CARD_LAYER),
        (&*SSN_RE, &SSN_LAYER),
        (&*PRIVATE_KEY_RE, &PRIVATE_KEY_LAYER),
        (&*DB_CONNECTION_RE, &DB_CONNECTION_LAYER),
        (&*SECRETS_RE, &SECRETS_LAYER),
        (&*FILE_PATH_RE, &FILE_PATH_LAYER),
    ]
}
