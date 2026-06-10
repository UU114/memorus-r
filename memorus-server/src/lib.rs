//! memorus-server library: Daemon, REST API, and MCP Server for Memorus.
//!
//! This library exposes the daemon infrastructure and REST API for use by
//! the binary and integration tests.

pub mod daemon;
pub mod daemon_client;
pub mod mcp;
pub mod memory_factory;
pub mod rest;
