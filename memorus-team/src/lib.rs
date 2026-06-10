//! memorus-team: Team Memory extension layer for Memorus.
//!
//! This crate provides Team Memory functionality including:
//! - StorageBackend trait for pluggable team storage
//! - MultiPoolRetriever for multi-source retrieval
//! - GitFallbackStorage for zero-config team knowledge
//! - TeamCacheStorage for server-synced team knowledge
//! - Shadow Merge for transparent result merging
//! - Redactor for three-layer sanitization pipeline

pub mod cache_storage;
pub mod config;
pub mod crypto;
pub mod export;
pub mod git_fallback;
pub mod governance;
pub mod mandatory_override;
pub mod multi_pool;
pub mod nominator;
pub mod redactor;
pub mod shadow_merge;
pub mod storage_backend;
pub mod subscription;
pub mod supersede;
pub mod sync_client;
pub mod taxonomy;
pub mod tombstone;
pub mod types;
