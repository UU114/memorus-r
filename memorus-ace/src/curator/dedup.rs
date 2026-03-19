//! Similarity algorithms for semantic deduplication.
//!
//! Provides cosine similarity for embedding vectors and Jaccard token overlap
//! as a fallback when embeddings are unavailable.

use std::collections::HashSet;

/// Cosine similarity between two embedding vectors.
///
/// Returns a value in \[-1.0, 1.0\]. Returns `0.0` when either vector is empty,
/// the lengths differ, or a vector has zero magnitude.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum();
    let norm_a: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let norm_b: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

/// Jaccard token overlap (fallback when embeddings are unavailable).
///
/// Splits both strings on whitespace, lowercases the tokens, and computes
/// `|intersection| / |union|`. Returns `0.0` when the union is empty.
pub fn token_overlap(a: &str, b: &str) -> f64 {
    let set_a: HashSet<String> = a.split_whitespace().map(|w| w.to_lowercase()).collect();
    let set_b: HashSet<String> = b.split_whitespace().map(|w| w.to_lowercase()).collect();
    let intersection = set_a.intersection(&set_b).count() as f64;
    let union = set_a.union(&set_b).count() as f64;
    if union == 0.0 {
        0.0
    } else {
        intersection / union
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- cosine_similarity ---------------------------------------------------

    #[test]
    fn test_cosine_identical_vectors() {
        let v = vec![1.0, 2.0, 3.0];
        let sim = cosine_similarity(&v, &v);
        assert!((sim - 1.0).abs() < 1e-6, "identical vectors should be 1.0, got {sim}");
    }

    #[test]
    fn test_cosine_orthogonal_vectors() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        let sim = cosine_similarity(&a, &b);
        assert!(sim.abs() < 1e-6, "orthogonal vectors should be 0.0, got {sim}");
    }

    #[test]
    fn test_cosine_opposite_vectors() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![-1.0, -2.0, -3.0];
        let sim = cosine_similarity(&a, &b);
        assert!(
            (sim - (-1.0)).abs() < 1e-6,
            "opposite vectors should be -1.0, got {sim}"
        );
    }

    #[test]
    fn test_cosine_empty_vectors() {
        let sim = cosine_similarity(&[], &[]);
        assert!((sim).abs() < 1e-6, "empty vectors should give 0.0, got {sim}");
    }

    #[test]
    fn test_cosine_different_lengths() {
        let a = vec![1.0, 2.0];
        let b = vec![1.0, 2.0, 3.0];
        let sim = cosine_similarity(&a, &b);
        assert!((sim).abs() < 1e-6, "different-length vectors should give 0.0, got {sim}");
    }

    #[test]
    fn test_cosine_zero_magnitude_vector() {
        let a = vec![0.0, 0.0, 0.0];
        let b = vec![1.0, 2.0, 3.0];
        let sim = cosine_similarity(&a, &b);
        assert!((sim).abs() < 1e-6, "zero-magnitude vector should give 0.0, got {sim}");
    }

    #[test]
    fn test_cosine_partial_similarity() {
        let a = vec![1.0, 1.0, 0.0];
        let b = vec![1.0, 0.0, 1.0];
        let sim = cosine_similarity(&a, &b);
        // Expected: dot=1, |a|=sqrt(2), |b|=sqrt(2), sim=0.5
        assert!((sim - 0.5).abs() < 1e-6, "expected 0.5, got {sim}");
    }

    // -- token_overlap -------------------------------------------------------

    #[test]
    fn test_token_identical_text() {
        let sim = token_overlap("hello world", "hello world");
        assert!((sim - 1.0).abs() < 1e-6, "identical text should give 1.0, got {sim}");
    }

    #[test]
    fn test_token_disjoint_text() {
        let sim = token_overlap("hello world", "foo bar");
        assert!(sim.abs() < 1e-6, "disjoint text should give 0.0, got {sim}");
    }

    #[test]
    fn test_token_partial_overlap() {
        // {"hello", "world"} vs {"hello", "rust"} => intersection=1, union=3
        let sim = token_overlap("hello world", "hello rust");
        let expected = 1.0 / 3.0;
        assert!(
            (sim - expected).abs() < 1e-6,
            "expected {expected}, got {sim}"
        );
    }

    #[test]
    fn test_token_empty_inputs() {
        assert!(token_overlap("", "").abs() < 1e-6);
        assert!(token_overlap("hello", "").abs() < 1e-6);
        assert!(token_overlap("", "hello").abs() < 1e-6);
    }

    #[test]
    fn test_token_case_insensitive() {
        let sim = token_overlap("Hello World", "hello world");
        assert!((sim - 1.0).abs() < 1e-6, "should be case-insensitive, got {sim}");
    }

    #[test]
    fn test_token_duplicate_words() {
        // Set-based: {"use", "cargo", "build"} vs {"use", "cargo", "test"}
        // intersection=2, union=4 => 0.5
        let sim = token_overlap("use cargo build", "use cargo test");
        assert!((sim - 0.5).abs() < 1e-6, "expected 0.5, got {sim}");
    }
}
