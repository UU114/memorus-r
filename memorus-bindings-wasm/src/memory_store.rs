//! In-memory storage backend for WASM.
//!
//! Uses a HashMap for bullet storage and a Vec for embedding vectors.
//! Search is brute-force cosine similarity over all stored embeddings.

use std::collections::HashMap;

use crate::conversions::WasmBullet;

/// In-memory store holding bullets and their associated embedding vectors.
#[derive(Debug, Default)]
pub struct InMemoryStore {
    /// Bullet records keyed by id.
    bullets: HashMap<String, WasmBullet>,
    /// Embedding vectors keyed by bullet id.
    embeddings: Vec<(String, Vec<f32>)>,
}

/// A single search hit with its similarity score.
#[derive(Debug)]
pub struct SearchHit {
    pub id: String,
    pub score: f32,
}

impl InMemoryStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a bullet and its embedding into the store.
    pub fn insert(&mut self, bullet: WasmBullet, embedding: Vec<f32>) {
        let id = bullet.id.clone();
        self.bullets.insert(id.clone(), bullet);
        // Remove any existing embedding for this id before inserting.
        self.embeddings.retain(|(eid, _)| eid != &id);
        self.embeddings.push((id, embedding));
    }

    /// Retrieve a bullet by id.
    pub fn get(&self, id: &str) -> Option<&WasmBullet> {
        self.bullets.get(id)
    }

    /// Retrieve all bullets.
    pub fn get_all(&self) -> Vec<&WasmBullet> {
        self.bullets.values().collect()
    }

    /// Delete a bullet and its embedding by id. Returns true if it existed.
    pub fn delete(&mut self, id: &str) -> bool {
        self.embeddings.retain(|(eid, _)| eid != id);
        self.bullets.remove(id).is_some()
    }

    /// Update the content (and optionally metadata) of an existing bullet.
    /// Returns true if the bullet existed and was updated.
    pub fn update(
        &mut self,
        id: &str,
        content: String,
        hash: String,
        metadata: Option<HashMap<String, serde_json::Value>>,
        embedding: Vec<f32>,
    ) -> bool {
        if let Some(bullet) = self.bullets.get_mut(id) {
            bullet.content = content;
            bullet.hash = hash;
            bullet.updated_at = now_iso();
            if let Some(meta) = metadata {
                bullet.metadata = meta;
            }
            // Replace embedding.
            self.embeddings.retain(|(eid, _)| eid != id);
            self.embeddings.push((id.to_string(), embedding));
            true
        } else {
            false
        }
    }

    /// Return the number of stored bullets.
    pub fn count(&self) -> usize {
        self.bullets.len()
    }

    /// Remove all bullets and embeddings.
    pub fn clear(&mut self) {
        self.bullets.clear();
        self.embeddings.clear();
    }

    /// Brute-force cosine-similarity search over all stored embeddings.
    ///
    /// Returns results sorted by descending score, limited to `limit` entries
    /// that meet the `threshold` minimum.
    pub fn search(
        &self,
        query_embedding: &[f32],
        limit: usize,
        threshold: f32,
    ) -> Vec<SearchHit> {
        let mut hits: Vec<SearchHit> = self
            .embeddings
            .iter()
            .filter_map(|(id, emb)| {
                let score = cosine_similarity(query_embedding, emb);
                if score >= threshold {
                    Some(SearchHit {
                        id: id.clone(),
                        score,
                    })
                } else {
                    None
                }
            })
            .collect();

        // Sort descending by score.
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(limit);
        hits
    }
}

// ---------------------------------------------------------------------------
// Utility functions
// ---------------------------------------------------------------------------

/// Compute cosine similarity between two vectors.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

/// Return the current time as an ISO-8601 string.
/// In WASM we use js_sys::Date.
fn now_iso() -> String {
    let date = js_sys::Date::new_0();
    date.to_iso_string().as_string().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_similarity_identical() {
        let v = vec![1.0, 0.0, 0.0];
        let sim = cosine_similarity(&v, &v);
        assert!((sim - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        let sim = cosine_similarity(&a, &b);
        assert!(sim.abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_empty() {
        let sim = cosine_similarity(&[], &[]);
        assert_eq!(sim, 0.0);
    }
}
