//! L1 exact keyword matching and L2 fuzzy matching via simple stemming.

/// L1: Exact keyword matching (case-insensitive).
///
/// Split query into tokens and check each against the content string.
/// Each hit adds `bonus` to the score.
pub fn exact_match(query_tokens: &[String], content: &str, bonus: f64) -> f64 {
    let lower_content = content.to_lowercase();
    let mut score = 0.0;
    for token in query_tokens {
        if lower_content.contains(token.as_str()) {
            score += bonus;
        }
    }
    score
}

/// Simple English stemming: strip common suffixes.
///
/// Strips `-ing`, `-tion`, `-ed`, `-ly`, `-es`, `-s` (in that priority order)
/// from words longer than a minimum length to avoid over-stemming short words.
pub fn simple_stem(word: &str) -> String {
    let w = word.to_lowercase();
    // Only stem words with enough characters to avoid destroying short words
    if w.len() > 5 && w.ends_with("tion") {
        return w[..w.len() - 4].to_string();
    }
    if w.len() > 5 && w.ends_with("ing") {
        return w[..w.len() - 3].to_string();
    }
    if w.len() > 4 && w.ends_with("ed") {
        return w[..w.len() - 2].to_string();
    }
    if w.len() > 4 && w.ends_with("ly") {
        return w[..w.len() - 2].to_string();
    }
    if w.len() > 3 && w.ends_with("es") {
        return w[..w.len() - 2].to_string();
    }
    if w.len() > 3 && w.ends_with('s') {
        return w[..w.len() - 1].to_string();
    }
    w
}

/// L2: Fuzzy matching via stemming.
///
/// Stem both query tokens and content tokens, then count overlaps.
/// Each stem hit adds `bonus` to the score.
pub fn fuzzy_match(query: &str, content: &str, bonus: f64) -> f64 {
    let query_stems: Vec<String> = query
        .split_whitespace()
        .filter(|w| !w.is_empty())
        .map(simple_stem)
        .collect();

    let content_stems: Vec<String> = content
        .split_whitespace()
        .filter(|w| !w.is_empty())
        .map(simple_stem)
        .collect();

    let mut score = 0.0;
    for qs in &query_stems {
        if content_stems.contains(qs) {
            score += bonus;
        }
    }
    score
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- exact_match ---------------------------------------------------------

    #[test]
    fn test_exact_match_single_hit() {
        let tokens = vec!["cargo".to_string()];
        let score = exact_match(&tokens, "Use cargo build for compilation", 15.0);
        assert!((score - 15.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_exact_match_multiple_hits() {
        let tokens = vec!["cargo".to_string(), "build".to_string()];
        let score = exact_match(&tokens, "Use cargo build for builds", 15.0);
        assert!((score - 30.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_exact_match_no_hit() {
        let tokens = vec!["python".to_string()];
        let score = exact_match(&tokens, "Use cargo build for compilation", 15.0);
        assert!((score).abs() < f64::EPSILON);
    }

    #[test]
    fn test_exact_match_case_insensitive() {
        let tokens = vec!["cargo".to_string()];
        let score = exact_match(&tokens, "CARGO BUILD is great", 15.0);
        assert!((score - 15.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_exact_match_empty_tokens() {
        let tokens: Vec<String> = vec![];
        let score = exact_match(&tokens, "anything here", 15.0);
        assert!((score).abs() < f64::EPSILON);
    }

    // -- simple_stem ---------------------------------------------------------

    #[test]
    fn test_stem_ing() {
        assert_eq!(simple_stem("running"), "runn");
        assert_eq!(simple_stem("compiling"), "compil");
    }

    #[test]
    fn test_stem_ed() {
        assert_eq!(simple_stem("compiled"), "compil");
        assert_eq!(simple_stem("started"), "start");
    }

    #[test]
    fn test_stem_ly() {
        assert_eq!(simple_stem("quickly"), "quick");
        assert_eq!(simple_stem("silently"), "silent");
    }

    #[test]
    fn test_stem_es() {
        assert_eq!(simple_stem("matches"), "match");
        assert_eq!(simple_stem("fixes"), "fix");
    }

    #[test]
    fn test_stem_s() {
        assert_eq!(simple_stem("builds"), "build");
        assert_eq!(simple_stem("tests"), "test");
    }

    #[test]
    fn test_stem_tion() {
        assert_eq!(simple_stem("compilation"), "compila");
        assert_eq!(simple_stem("execution"), "execu");
    }

    #[test]
    fn test_stem_short_word_unchanged() {
        // Short words should not be over-stemmed
        assert_eq!(simple_stem("is"), "is");
        assert_eq!(simple_stem("as"), "as");
        assert_eq!(simple_stem("go"), "go");
    }

    // -- fuzzy_match ---------------------------------------------------------

    #[test]
    fn test_fuzzy_match_stem_overlap() {
        // "running" stems to "runn", content has "running" which also stems to "runn"
        let score = fuzzy_match("running tests", "running the test suite", 10.0);
        // "running" -> "runn" matches "running" -> "runn"
        // "tests" -> "test" matches "test" -> "test"
        assert!((score - 20.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_fuzzy_match_no_overlap() {
        let score = fuzzy_match("python django", "cargo rust build", 10.0);
        assert!((score).abs() < f64::EPSILON);
    }

    #[test]
    fn test_fuzzy_match_empty_query() {
        let score = fuzzy_match("", "some content here", 10.0);
        assert!((score).abs() < f64::EPSILON);
    }

    #[test]
    fn test_fuzzy_match_empty_content() {
        let score = fuzzy_match("some query", "", 10.0);
        assert!((score).abs() < f64::EPSILON);
    }
}
