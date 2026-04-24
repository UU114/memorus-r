//! Conflict detection for the Curator pipeline.
//!
//! Detects semantic conflicts between candidate bullets and existing memory
//! (negation differences, antonym pairs) without calling any LLM. All detected
//! conflicts are **advisory only** -- they never block the add/merge/skip flow.

use memorus_core::models::BulletMetadata;
use uuid::Uuid;

use crate::reflector::stage4_distill::CandidateBullet;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// English + Chinese negation words (lowercased for matching).
const NEGATION_WORDS: &[&str] = &[
    // English
    "not",
    "don't",
    "doesn't",
    "never",
    "avoid",
    "shouldn't",
    "won't",
    "cannot",
    "can't",
    "no",
    "without",
    // Chinese
    "不",
    "不要",
    "不能",
    "避免",
    "禁止",
    "勿",
    "别",
];

/// Pairs of antonyms: if one text contains the first word and the other text
/// contains the second word (or vice versa), a contradiction is likely.
const ANTONYM_PAIRS: &[(&str, &str)] = &[
    ("always", "never"),
    ("enable", "disable"),
    ("use", "avoid"),
    ("recommended", "deprecated"),
    ("allow", "deny"),
    ("include", "exclude"),
    ("true", "false"),
    ("yes", "no"),
    ("sync", "async"),
    ("mutable", "immutable"),
];

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// The kind of conflict detected between two bullets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConflictType {
    /// One text contains negation words where the other does not.
    Negation,
    /// The two texts contain an antonym pair.
    Contradiction,
    /// Reserved for future use (e.g. numeric value differences).
    ValueDifference,
}

/// Full description of a single conflict.
#[derive(Debug, Clone)]
pub struct ConflictInfo {
    /// Content of the candidate bullet.
    pub candidate_content: String,
    /// UUID of the conflicting existing bullet.
    pub existing_id: Uuid,
    /// Content of the existing bullet.
    pub existing_content: String,
    /// Similarity score between the two.
    pub similarity: f64,
    /// What kind of conflict was detected.
    pub conflict_type: ConflictType,
    /// Human-readable explanation.
    pub reason: String,
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Detect conflicts between a single candidate and a set of existing bullets.
///
/// Only existing bullets whose similarity to the candidate falls within
/// `[sim_min, sim_max)` are examined. This avoids false positives from very
/// dissimilar pairs and skips near-duplicates that are handled by dedup.
///
/// `similarity_fn` computes the similarity between two content strings (or
/// embeddings -- the caller is responsible for choosing the right strategy).
pub fn detect_conflicts<F>(
    candidate: &CandidateBullet,
    existing: &[BulletMetadata],
    similarity_fn: F,
    sim_min: f64,
    sim_max: f64,
) -> Vec<ConflictInfo>
where
    F: Fn(&CandidateBullet, &BulletMetadata) -> f64,
{
    let mut conflicts = Vec::new();

    for bullet in existing {
        let sim = similarity_fn(candidate, bullet);
        if sim < sim_min || sim >= sim_max {
            continue;
        }

        let candidate_lower = candidate.content.to_lowercase();
        let existing_lower = bullet.content.to_lowercase();

        // Check negation difference
        let cand_neg = count_negations(&candidate_lower);
        let exist_neg = count_negations(&existing_lower);
        if (cand_neg > 0) != (exist_neg > 0) {
            let reason = format!(
                "Negation difference: candidate has {cand_neg} negation(s), \
                 existing has {exist_neg} negation(s)"
            );
            conflicts.push(ConflictInfo {
                candidate_content: candidate.content.clone(),
                existing_id: bullet.id,
                existing_content: bullet.content.clone(),
                similarity: sim,
                conflict_type: ConflictType::Negation,
                reason,
            });
            continue; // one conflict per pair is enough
        }

        // Check antonym pairs
        if let Some((word_a, word_b)) = find_antonym_pair(&candidate_lower, &existing_lower) {
            let reason = format!(
                "Antonym pair detected: \"{word_a}\" vs \"{word_b}\""
            );
            conflicts.push(ConflictInfo {
                candidate_content: candidate.content.clone(),
                existing_id: bullet.id,
                existing_content: bullet.content.clone(),
                similarity: sim,
                conflict_type: ConflictType::Contradiction,
                reason,
            });
        }
    }

    conflicts
}

/// Detect conflicts between two existing bullets (for corpus consolidation).
///
/// This is a simplified version of [`detect_conflicts`] that works with
/// two `BulletMetadata` instead of a `CandidateBullet` + `BulletMetadata`.
pub fn detect_bullet_conflicts(
    a: &BulletMetadata,
    b: &BulletMetadata,
    similarity: f64,
) -> Vec<ConflictInfo> {
    let a_lower = a.content.to_lowercase();
    let b_lower = b.content.to_lowercase();
    let mut conflicts = Vec::new();

    // Negation check
    let neg_a = count_negations(&a_lower);
    let neg_b = count_negations(&b_lower);
    if (neg_a > 0) != (neg_b > 0) {
        conflicts.push(ConflictInfo {
            candidate_content: a.content.clone(),
            existing_id: b.id,
            existing_content: b.content.clone(),
            similarity,
            conflict_type: ConflictType::Negation,
            reason: format!(
                "Negation mismatch ({neg_a} vs {neg_b} negation words)"
            ),
        });
    }

    // Antonym check
    if let Some((word_a, word_b)) = find_antonym_pair(&a_lower, &b_lower) {
        conflicts.push(ConflictInfo {
            candidate_content: a.content.clone(),
            existing_id: b.id,
            existing_content: b.content.clone(),
            similarity,
            conflict_type: ConflictType::Contradiction,
            reason: format!("Antonym pair: \"{word_a}\" vs \"{word_b}\""),
        });
    }

    conflicts
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// Count how many negation words appear in a **lowercased** text.
pub fn count_negations(text: &str) -> usize {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let mut count = 0;
    for token in &tokens {
        // Strip common trailing punctuation so "don't," still matches "don't"
        let clean = token.trim_end_matches(|c: char| c.is_ascii_punctuation() && c != '\'');
        if NEGATION_WORDS.contains(&clean) {
            count += 1;
            continue;
        }
        // For Chinese negation words, check substring containment because
        // Chinese text may not be whitespace-separated.
        for &neg in &NEGATION_WORDS[11..] {
            // index 11.. = Chinese words
            if token.contains(neg) {
                count += 1;
                break;
            }
        }
    }
    count
}

/// Find the first antonym pair where one word appears in `text_a` and its
/// counterpart appears in `text_b` (or vice versa).
///
/// Returns `Some((word_in_a, word_in_b))` on first match, `None` otherwise.
pub fn find_antonym_pair<'a>(
    text_a: &str,
    text_b: &str,
) -> Option<(&'a str, &'a str)> {
    let tokens_a: Vec<String> = text_a
        .split_whitespace()
        .map(|t| t.trim_end_matches(|c: char| c.is_ascii_punctuation()).to_string())
        .collect();
    let tokens_b: Vec<String> = text_b
        .split_whitespace()
        .map(|t| t.trim_end_matches(|c: char| c.is_ascii_punctuation()).to_string())
        .collect();

    for &(word_a, word_b) in ANTONYM_PAIRS {
        // A has word_a, B has word_b
        if tokens_a.iter().any(|t| t == word_a) && tokens_b.iter().any(|t| t == word_b) {
            return Some((word_a, word_b));
        }
        // A has word_b, B has word_a
        if tokens_a.iter().any(|t| t == word_b) && tokens_b.iter().any(|t| t == word_a) {
            return Some((word_b, word_a));
        }
    }

    None
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use memorus_core::models::{KnowledgeType, Section, SourceType};

    use super::*;

    // -- Test helpers --------------------------------------------------------

    fn make_candidate(content: &str) -> CandidateBullet {
        CandidateBullet {
            content: content.to_string(),
            code_content: None,
            knowledge_type: KnowledgeType::Method,
            section: Section::Commands,
            instructivity_score: 70,
            related_tools: vec![],
            related_files: vec![],
            key_entities: vec![],
            tags: vec![],
            distilled_rule: None,
            source_type: SourceType::Interaction,
            memory_category: memorus_core::models::MemoryCategory::General,
            metadata: HashMap::new(),
            embedding: None,
            sources: Vec::new(),
            anchors: Vec::new(),
        }
    }

    fn make_existing(content: &str) -> BulletMetadata {
        BulletMetadata {
            content: content.to_string(),
            ..BulletMetadata::default()
        }
    }

    /// A similarity function that always returns a fixed value.
    fn fixed_sim(val: f64) -> impl Fn(&CandidateBullet, &BulletMetadata) -> f64 {
        move |_, _| val
    }

    // -- Negation conflict: English -----------------------------------------

    #[test]
    fn test_negation_conflict_english() {
        let candidate = make_candidate("Do not use unwrap in production code");
        let existing = vec![make_existing("Use unwrap in production code")];

        let conflicts = detect_conflicts(&candidate, &existing, fixed_sim(0.6), 0.5, 0.8);
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].conflict_type, ConflictType::Negation);
        assert!(conflicts[0].reason.contains("negation"));
    }

    // -- Negation conflict: Chinese -----------------------------------------

    #[test]
    fn test_negation_conflict_chinese() {
        let candidate = make_candidate("不要使用 unwrap");
        let existing = vec![make_existing("使用 unwrap 是推荐的")];

        let conflicts = detect_conflicts(&candidate, &existing, fixed_sim(0.6), 0.5, 0.8);
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].conflict_type, ConflictType::Negation);
    }

    // -- Antonym pair conflict ----------------------------------------------

    #[test]
    fn test_antonym_pair_conflict() {
        // Use examples without negation words so that the antonym check fires.
        let candidate = make_candidate("Always enable logging in production");
        let existing = vec![make_existing("Always disable logging in production")];

        let conflicts = detect_conflicts(&candidate, &existing, fixed_sim(0.65), 0.5, 0.8);
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].conflict_type, ConflictType::Contradiction);
        assert!(conflicts[0].reason.contains("enable"));
        assert!(conflicts[0].reason.contains("disable"));
    }

    // -- Similarity outside conflict range -> no detection -------------------

    #[test]
    fn test_similarity_below_min_no_conflict() {
        let candidate = make_candidate("Do not use unwrap");
        let existing = vec![make_existing("Use unwrap everywhere")];

        // sim = 0.3 < sim_min = 0.5
        let conflicts = detect_conflicts(&candidate, &existing, fixed_sim(0.3), 0.5, 0.8);
        assert!(conflicts.is_empty());
    }

    #[test]
    fn test_similarity_above_max_no_conflict() {
        let candidate = make_candidate("Do not use unwrap");
        let existing = vec![make_existing("Use unwrap everywhere")];

        // sim = 0.85 >= sim_max = 0.8
        let conflicts = detect_conflicts(&candidate, &existing, fixed_sim(0.85), 0.5, 0.8);
        assert!(conflicts.is_empty());
    }

    // -- No negation/antonym -> empty conflicts ------------------------------

    #[test]
    fn test_no_conflict_when_similar_meaning() {
        let candidate = make_candidate("Use cargo build for compilation");
        let existing = vec![make_existing("Run cargo build to compile the project")];

        let conflicts = detect_conflicts(&candidate, &existing, fixed_sim(0.6), 0.5, 0.8);
        assert!(conflicts.is_empty());
    }

    // -- Multiple candidates batch detection --------------------------------

    #[test]
    fn test_batch_conflict_detection() {
        let candidates = vec![
            make_candidate("Do not use unwrap in production"),
            make_candidate("Always use cargo fmt before committing"),
            make_candidate("Enable debug logging for tests"),
        ];
        let existing = vec![
            make_existing("Use unwrap in production code"),
            make_existing("Never use cargo fmt before committing"),
            make_existing("Disable debug logging for tests"),
        ];

        let sim_fn = |cand: &CandidateBullet, bullet: &BulletMetadata| -> f64 {
            // Compute a rough token overlap for test matching
            let cand_lower = cand.content.to_lowercase();
            let exist_lower = bullet.content.to_lowercase();
            let cand_tokens: std::collections::HashSet<&str> =
                cand_lower.split_whitespace().collect();
            let exist_tokens: std::collections::HashSet<&str> =
                exist_lower.split_whitespace().collect();
            let inter = cand_tokens.intersection(&exist_tokens).count() as f64;
            let union = cand_tokens.union(&exist_tokens).count() as f64;
            if union == 0.0 { 0.0 } else { inter / union }
        };

        let mut all_conflicts = Vec::new();
        for cand in &candidates {
            let conflicts = detect_conflicts(cand, &existing, &sim_fn, 0.3, 0.9);
            all_conflicts.extend(conflicts);
        }

        // At least 2 conflicts expected:
        // 1. "Do not use unwrap" vs "Use unwrap" (negation)
        // 2. "Always use cargo fmt" vs "Never use cargo fmt" (negation, since "never" is negation)
        // 3. "Enable debug logging" vs "Disable debug logging" (antonym)
        assert!(
            all_conflicts.len() >= 2,
            "expected at least 2 conflicts, got {}",
            all_conflicts.len()
        );
    }

    // -- count_negations unit tests -----------------------------------------

    #[test]
    fn test_count_negations_english() {
        assert_eq!(count_negations("do not use unwrap"), 1);
        assert_eq!(count_negations("don't use unwrap"), 1);
        assert_eq!(count_negations("never ever do this"), 1);
        assert_eq!(count_negations("use cargo build"), 0);
    }

    #[test]
    fn test_count_negations_chinese() {
        assert_eq!(count_negations("不要使用 unwrap"), 1);
        assert_eq!(count_negations("禁止修改"), 1);
        assert_eq!(count_negations("使用 cargo"), 0);
    }

    #[test]
    fn test_count_negations_multiple() {
        assert_eq!(count_negations("do not never avoid this"), 3);
    }

    // -- find_antonym_pair unit tests ---------------------------------------

    #[test]
    fn test_find_antonym_pair_present() {
        let result = find_antonym_pair("always enable this", "never disable that");
        assert!(result.is_some());
    }

    #[test]
    fn test_find_antonym_pair_reversed() {
        let result = find_antonym_pair("disable the feature", "enable the feature");
        assert!(result.is_some());
        let (a, b) = result.unwrap();
        assert_eq!(a, "disable");
        assert_eq!(b, "enable");
    }

    #[test]
    fn test_find_antonym_pair_absent() {
        let result = find_antonym_pair("use cargo build", "run cargo test");
        assert!(result.is_none());
    }

    #[test]
    fn test_find_antonym_sync_async() {
        let result = find_antonym_pair("prefer sync io", "prefer async io");
        assert!(result.is_some());
    }
}
