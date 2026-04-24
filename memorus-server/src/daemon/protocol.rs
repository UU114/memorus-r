//! JSON-RPC 2.0 protocol types and method routing for daemon IPC.

use serde::{Deserialize, Serialize};

/// JSON-RPC 2.0 request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcRequest {
    pub jsonrpc: String,
    pub id: u64,
    pub method: String,
    #[serde(default = "default_params")]
    pub params: serde_json::Value,
}

fn default_params() -> serde_json::Value {
    serde_json::Value::Null
}

/// JSON-RPC 2.0 response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcResponse {
    pub jsonrpc: String,
    pub id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
}

/// JSON-RPC 2.0 error object.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcError {
    pub code: i32,
    pub message: String,
}

// Standard JSON-RPC error codes
pub const PARSE_ERROR: i32 = -32700;
pub const INVALID_REQUEST: i32 = -32600;
pub const METHOD_NOT_FOUND: i32 = -32601;
pub const INTERNAL_ERROR: i32 = -32603;

/// All supported RPC method names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RpcMethod {
    Ping,
    Recall,
    Curate,
    SessionRegister,
    SessionUnregister,
    ConsolidateNow,
    Shutdown,
}

impl RpcMethod {
    /// Parse a method name string into an RpcMethod enum.
    pub fn parse(s: &str) -> Option<RpcMethod> {
        match s {
            "ping" => Some(RpcMethod::Ping),
            "recall" => Some(RpcMethod::Recall),
            "curate" => Some(RpcMethod::Curate),
            "session_register" => Some(RpcMethod::SessionRegister),
            "session_unregister" => Some(RpcMethod::SessionUnregister),
            "consolidate_now" => Some(RpcMethod::ConsolidateNow),
            "shutdown" => Some(RpcMethod::Shutdown),
            _ => None,
        }
    }

    /// Return the method name as a string.
    pub fn as_str(&self) -> &'static str {
        match self {
            RpcMethod::Ping => "ping",
            RpcMethod::Recall => "recall",
            RpcMethod::Curate => "curate",
            RpcMethod::SessionRegister => "session_register",
            RpcMethod::SessionUnregister => "session_unregister",
            RpcMethod::ConsolidateNow => "consolidate_now",
            RpcMethod::Shutdown => "shutdown",
        }
    }
}

impl RpcRequest {
    /// Create a new RPC request.
    pub fn new(id: u64, method: &str, params: serde_json::Value) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            method: method.to_string(),
            params,
        }
    }

    /// Resolve the method enum for this request.
    pub fn resolve_method(&self) -> Option<RpcMethod> {
        RpcMethod::parse(&self.method)
    }
}

impl RpcResponse {
    /// Create a successful response.
    pub fn ok(id: u64, result: serde_json::Value) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(result),
            error: None,
        }
    }

    /// Create an error response.
    pub fn error(id: u64, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(RpcError {
                code,
                message: message.into(),
            }),
        }
    }

    /// Create a method-not-found error response.
    pub fn method_not_found(id: u64, method: &str) -> Self {
        Self::error(id, METHOD_NOT_FOUND, format!("Unknown method: {method}"))
    }

    /// Create an internal error response.
    pub fn internal_error(id: u64, message: impl Into<String>) -> Self {
        Self::error(id, INTERNAL_ERROR, message)
    }

    /// Check if this is a success response.
    pub fn is_ok(&self) -> bool {
        self.error.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rpc_request_serialization() {
        let req = RpcRequest::new(1, "ping", serde_json::Value::Null);
        let json = serde_json::to_string(&req).unwrap();
        let parsed: RpcRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.jsonrpc, "2.0");
        assert_eq!(parsed.id, 1);
        assert_eq!(parsed.method, "ping");
    }

    #[test]
    fn test_rpc_request_with_params() {
        let params = serde_json::json!({"query": "test", "top_k": 5});
        let req = RpcRequest::new(42, "recall", params.clone());
        let json = serde_json::to_string(&req).unwrap();
        let parsed: RpcRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.params, params);
    }

    #[test]
    fn test_rpc_response_ok_serialization() {
        let resp = RpcResponse::ok(1, serde_json::json!("pong"));
        let json = serde_json::to_string(&resp).unwrap();
        assert!(!json.contains("error"));
        let parsed: RpcResponse = serde_json::from_str(&json).unwrap();
        assert!(parsed.is_ok());
        assert_eq!(parsed.result, Some(serde_json::json!("pong")));
    }

    #[test]
    fn test_rpc_response_error_serialization() {
        let resp = RpcResponse::method_not_found(2, "unknown_method");
        let json = serde_json::to_string(&resp).unwrap();
        assert!(!json.contains("result"));
        let parsed: RpcResponse = serde_json::from_str(&json).unwrap();
        assert!(!parsed.is_ok());
        assert_eq!(parsed.error.as_ref().unwrap().code, METHOD_NOT_FOUND);
    }

    #[test]
    fn test_method_routing() {
        assert_eq!(RpcMethod::parse("ping"), Some(RpcMethod::Ping));
        assert_eq!(RpcMethod::parse("recall"), Some(RpcMethod::Recall));
        assert_eq!(RpcMethod::parse("curate"), Some(RpcMethod::Curate));
        assert_eq!(
            RpcMethod::parse("session_register"),
            Some(RpcMethod::SessionRegister)
        );
        assert_eq!(
            RpcMethod::parse("session_unregister"),
            Some(RpcMethod::SessionUnregister)
        );
        assert_eq!(
            RpcMethod::parse("consolidate_now"),
            Some(RpcMethod::ConsolidateNow)
        );
        assert_eq!(RpcMethod::parse("shutdown"), Some(RpcMethod::Shutdown));
        assert_eq!(RpcMethod::parse("nonexistent"), None);
    }

    #[test]
    fn test_method_roundtrip() {
        let methods = [
            RpcMethod::Ping,
            RpcMethod::Recall,
            RpcMethod::Curate,
            RpcMethod::SessionRegister,
            RpcMethod::SessionUnregister,
            RpcMethod::ConsolidateNow,
            RpcMethod::Shutdown,
        ];
        for m in &methods {
            assert_eq!(RpcMethod::parse(m.as_str()), Some(*m));
        }
    }

    #[test]
    fn test_resolve_method() {
        let req = RpcRequest::new(1, "ping", serde_json::Value::Null);
        assert_eq!(req.resolve_method(), Some(RpcMethod::Ping));

        let req = RpcRequest::new(2, "bad", serde_json::Value::Null);
        assert_eq!(req.resolve_method(), None);
    }

    #[test]
    fn test_rpc_request_default_params() {
        let json = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        let req: RpcRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.params, serde_json::Value::Null);
    }

    #[test]
    fn test_internal_error() {
        let resp = RpcResponse::internal_error(5, "something broke");
        assert!(!resp.is_ok());
        assert_eq!(resp.error.as_ref().unwrap().code, INTERNAL_ERROR);
        assert_eq!(resp.error.as_ref().unwrap().message, "something broke");
    }
}
