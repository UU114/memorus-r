//! Model download, caching, and integrity verification for ONNX embedding models.
//!
//! Downloads model files from HuggingFace Hub into a local cache directory
//! (`~/.memorus-r/models/<model_name>/`) and verifies SHA-256 checksums.

use std::path::{Path, PathBuf};

use memorus_core::error::{MemoryError, Result};
use sha2::{Digest, Sha256};
use tracing::{debug, info};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const MODELS_DIR: &str = ".memorus-r/models";

/// HuggingFace Hub base URL for raw file downloads.
const HF_BASE_URL: &str = "https://huggingface.co";

/// Files required for a complete model.
const REQUIRED_FILES: &[&str] = &["model.onnx", "tokenizer.json"];

/// Optional files that are nice to have.
#[allow(dead_code)]
const OPTIONAL_FILES: &[&str] = &["config.json"];

// ---------------------------------------------------------------------------
// Known models registry
// ---------------------------------------------------------------------------

/// Metadata for a known ONNX embedding model.
struct KnownModel {
    /// HuggingFace repo path (e.g., "sentence-transformers/all-MiniLM-L6-v2").
    hf_repo: &'static str,
    /// Revision (branch/tag) on HuggingFace.
    revision: &'static str,
    /// File mapping: (local_name, remote_path_in_repo).
    files: &'static [(&'static str, &'static str)],
    /// SHA-256 checksum for model.onnx (None if unknown).
    model_onnx_sha256: Option<&'static str>,
}

/// Look up metadata for a known model name.
fn known_model(name: &str) -> Option<KnownModel> {
    match name {
        "all-MiniLM-L6-v2" => Some(KnownModel {
            hf_repo: "sentence-transformers/all-MiniLM-L6-v2",
            revision: "main",
            files: &[
                ("model.onnx", "onnx/model.onnx"),
                ("tokenizer.json", "tokenizer.json"),
                ("config.json", "config.json"),
            ],
            model_onnx_sha256: None, // checksum verified at runtime if available
        }),
        "BAAI/bge-small-en-v1.5" => Some(KnownModel {
            hf_repo: "BAAI/bge-small-en-v1.5",
            revision: "main",
            files: &[
                ("model.onnx", "onnx/model.onnx"),
                ("tokenizer.json", "tokenizer.json"),
                ("config.json", "config.json"),
            ],
            model_onnx_sha256: None,
        }),
        "BAAI/bge-base-en-v1.5" => Some(KnownModel {
            hf_repo: "BAAI/bge-base-en-v1.5",
            revision: "main",
            files: &[
                ("model.onnx", "onnx/model.onnx"),
                ("tokenizer.json", "tokenizer.json"),
                ("config.json", "config.json"),
            ],
            model_onnx_sha256: None,
        }),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// ModelManager
// ---------------------------------------------------------------------------

/// Manages downloading, caching, and verifying ONNX embedding models.
pub struct ModelManager;

impl ModelManager {
    /// Ensure the model exists locally; download if missing.
    ///
    /// Returns the path to the model directory containing `model.onnx`,
    /// `tokenizer.json`, etc.
    pub async fn ensure_model(
        model_name: &str,
        cache_dir: Option<&Path>,
    ) -> Result<PathBuf> {
        let model_dir = Self::model_path(model_name, cache_dir);

        // Check if model is already cached and complete.
        if Self::is_model_complete(&model_dir) {
            debug!(model = model_name, path = %model_dir.display(), "Model already cached");
            return Ok(model_dir);
        }

        // Download the model.
        info!(
            model = model_name,
            path = %model_dir.display(),
            "Downloading model (first-time setup)"
        );
        Self::download_model(model_name, &model_dir).await?;

        // Verify integrity.
        Self::verify_sha256(&model_dir, model_name)?;

        Ok(model_dir)
    }

    /// Compute the local filesystem path for a given model.
    pub fn model_path(model_name: &str, cache_dir: Option<&Path>) -> PathBuf {
        let base = if let Some(dir) = cache_dir {
            dir.to_path_buf()
        } else {
            dirs::home_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(MODELS_DIR)
        };
        // Sanitize model name for filesystem (replace '/' with '--').
        let safe_name = model_name.replace('/', "--");
        base.join(safe_name)
    }

    /// Check if all required model files exist.
    fn is_model_complete(model_dir: &Path) -> bool {
        REQUIRED_FILES
            .iter()
            .all(|f| model_dir.join(f).exists())
    }

    /// Download model files from HuggingFace Hub.
    async fn download_model(model_name: &str, dest: &Path) -> Result<()> {
        let model_info = known_model(model_name).ok_or_else(|| MemoryError::ConfigError {
            message: format!(
                "Unknown model '{}'. Known models: all-MiniLM-L6-v2, \
                 BAAI/bge-small-en-v1.5, BAAI/bge-base-en-v1.5. \
                 For custom models, place model.onnx and tokenizer.json \
                 in the cache directory manually.",
                model_name
            ),
        })?;

        // Create destination directory.
        tokio::fs::create_dir_all(dest).await.map_err(|e| {
            MemoryError::EmbeddingError {
                message: format!(
                    "Failed to create model directory '{}': {}",
                    dest.display(),
                    e
                ),
                source: Some(Box::new(e)),
            }
        })?;

        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(300))
            .build()
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("Failed to create HTTP client for model download: {e}"),
                source: Some(Box::new(e)),
            })?;

        for &(local_name, remote_path) in model_info.files {
            let url = format!(
                "{}/{}/resolve/{}/{}",
                HF_BASE_URL, model_info.hf_repo, model_info.revision, remote_path
            );
            let dest_file = dest.join(local_name);

            info!(
                file = local_name,
                url = %url,
                "Downloading model file"
            );

            Self::download_file(&client, &url, &dest_file).await?;
        }

        Ok(())
    }

    /// Download a single file from a URL to the given path.
    async fn download_file(
        client: &reqwest::Client,
        url: &str,
        dest: &Path,
    ) -> Result<()> {
        let response = client
            .get(url)
            .send()
            .await
            .map_err(|e| MemoryError::EmbeddingError {
                message: format!("Failed to download '{}': {}", url, e),
                source: Some(Box::new(e)),
            })?;

        let status = response.status();
        if !status.is_success() {
            return Err(MemoryError::EmbeddingError {
                message: format!(
                    "HTTP {} when downloading '{}'. \
                     Ensure the model name is correct and you have internet access.",
                    status.as_u16(),
                    url
                ),
                source: None,
            });
        }

        let bytes = response.bytes().await.map_err(|e| {
            MemoryError::EmbeddingError {
                message: format!("Failed to read response body from '{}': {}", url, e),
                source: Some(Box::new(e)),
            }
        })?;

        tokio::fs::write(dest, &bytes).await.map_err(|e| {
            MemoryError::EmbeddingError {
                message: format!(
                    "Failed to write file '{}': {}",
                    dest.display(),
                    e
                ),
                source: Some(Box::new(e)),
            }
        })?;

        debug!(
            path = %dest.display(),
            size = bytes.len(),
            "Downloaded model file"
        );

        Ok(())
    }

    /// Verify SHA-256 checksum of model.onnx if a known checksum exists.
    fn verify_sha256(model_dir: &Path, model_name: &str) -> Result<()> {
        let model_info = known_model(model_name);
        let expected = model_info.and_then(|m| m.model_onnx_sha256);

        let Some(expected_hash) = expected else {
            debug!(
                model = model_name,
                "No known SHA-256 checksum; skipping verification"
            );
            return Ok(());
        };

        let model_path = model_dir.join("model.onnx");
        let data = std::fs::read(&model_path).map_err(|e| MemoryError::EmbeddingError {
            message: format!(
                "Failed to read '{}' for checksum verification: {}",
                model_path.display(),
                e
            ),
            source: Some(Box::new(e)),
        })?;

        let mut hasher = Sha256::new();
        hasher.update(&data);
        let actual_hash = format!("{:x}", hasher.finalize());

        if actual_hash != expected_hash {
            return Err(MemoryError::EmbeddingError {
                message: format!(
                    "SHA-256 mismatch for '{}': expected {}, got {}. \
                     The model file may be corrupted. Delete '{}' and retry.",
                    model_path.display(),
                    expected_hash,
                    actual_hash,
                    model_dir.display()
                ),
                source: None,
            });
        }

        debug!(
            model = model_name,
            hash = %actual_hash,
            "SHA-256 checksum verified"
        );

        Ok(())
    }

    /// Compute SHA-256 of a file (utility for diagnostics).
    #[allow(dead_code)]
    pub fn compute_sha256(path: &Path) -> Result<String> {
        let data = std::fs::read(path).map_err(|e| MemoryError::EmbeddingError {
            message: format!("Failed to read '{}': {}", path.display(), e),
            source: Some(Box::new(e)),
        })?;
        let mut hasher = Sha256::new();
        hasher.update(&data);
        Ok(format!("{:x}", hasher.finalize()))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_path_default() {
        let path = ModelManager::model_path("all-MiniLM-L6-v2", None);
        // Should be under home directory.
        let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
        assert_eq!(
            path,
            home.join(MODELS_DIR).join("all-MiniLM-L6-v2")
        );
    }

    #[test]
    fn test_model_path_custom_cache() {
        let cache = PathBuf::from("/tmp/my-models");
        let path = ModelManager::model_path("all-MiniLM-L6-v2", Some(&cache));
        assert_eq!(path, PathBuf::from("/tmp/my-models/all-MiniLM-L6-v2"));
    }

    #[test]
    fn test_model_path_sanitizes_slashes() {
        let path = ModelManager::model_path("BAAI/bge-small-en-v1.5", None);
        let name = path.file_name().unwrap().to_str().unwrap();
        assert_eq!(name, "BAAI--bge-small-en-v1.5");
        assert!(!name.contains('/'));
    }

    #[test]
    fn test_known_model_lookup() {
        assert!(known_model("all-MiniLM-L6-v2").is_some());
        assert!(known_model("BAAI/bge-small-en-v1.5").is_some());
        assert!(known_model("BAAI/bge-base-en-v1.5").is_some());
        assert!(known_model("nonexistent-model").is_none());
    }

    #[test]
    fn test_is_model_complete_false_for_nonexistent() {
        let dir = PathBuf::from("/nonexistent/path/model");
        assert!(!ModelManager::is_model_complete(&dir));
    }

    #[test]
    fn test_is_model_complete_true() {
        let dir = tempfile::tempdir().unwrap();
        for f in REQUIRED_FILES {
            std::fs::write(dir.path().join(f), b"test").unwrap();
        }
        assert!(ModelManager::is_model_complete(dir.path()));
    }

    #[test]
    fn test_is_model_complete_missing_file() {
        let dir = tempfile::tempdir().unwrap();
        // Only write model.onnx, missing tokenizer.json.
        std::fs::write(dir.path().join("model.onnx"), b"test").unwrap();
        assert!(!ModelManager::is_model_complete(dir.path()));
    }

    #[test]
    fn test_verify_sha256_no_known_checksum() {
        let dir = tempfile::tempdir().unwrap();
        // For unknown model, verification should pass (skip).
        let result = ModelManager::verify_sha256(dir.path(), "all-MiniLM-L6-v2");
        assert!(result.is_ok());
    }

    #[test]
    fn test_compute_sha256() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.bin");
        std::fs::write(&file, b"hello world").unwrap();
        let hash = ModelManager::compute_sha256(&file).unwrap();
        // SHA-256 of "hello world" is well-known.
        assert_eq!(
            hash,
            "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
        );
    }
}
