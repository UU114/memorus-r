//! Scope-based filtering and boosting for Generator search results.
//!
//! Provides hierarchical scope management: bullets can be filtered by scope
//! (Global, Project, Team) and matching-scope bullets receive a scoring boost.

use memorus_core::models::Scope;

/// Scope-related configuration for the Generator.
#[derive(Debug, Clone)]
pub struct ScopeConfig {
    /// Boost multiplier applied to bullets whose scope matches the search scope, default 1.5
    pub scope_boost: f64,
}

impl Default for ScopeConfig {
    fn default() -> Self {
        Self { scope_boost: 1.5 }
    }
}

/// Check if a bullet's scope should be included in search results.
///
/// Rules:
/// - If no search scope is specified (`None`), all bullets are included.
/// - Global bullets are always included regardless of search scope.
/// - Otherwise, only bullets matching the search scope are included.
pub fn should_include(bullet_scope: &Scope, search_scope: &Option<Scope>) -> bool {
    match search_scope {
        None => true, // No filter: include all
        Some(target) => {
            if *bullet_scope == Scope::Global {
                return true; // Global always included
            }
            bullet_scope == target // Include matching scope only
        }
    }
}

/// Calculate scope boost multiplier for scoring.
///
/// Returns `boost_value` when the bullet scope matches the search scope,
/// otherwise returns 1.0 (no boost).
pub fn calculate_boost(
    bullet_scope: &Scope,
    search_scope: &Option<Scope>,
    boost_value: f64,
) -> f64 {
    match search_scope {
        None => 1.0, // No scope filter: no boost
        Some(target) => {
            if bullet_scope == target {
                boost_value // Matching scope: apply boost
            } else {
                1.0 // Global or other: no boost
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_include_no_filter() {
        // None scope → all included
        assert!(should_include(&Scope::Global, &None));
        assert!(should_include(
            &Scope::Project("foo".to_string()),
            &None
        ));
        assert!(should_include(&Scope::Team("bar".to_string()), &None));
    }

    #[test]
    fn test_should_include_project_scope() {
        let search = Some(Scope::Project("my-project".to_string()));
        // Global always included
        assert!(should_include(&Scope::Global, &search));
        // Matching project included
        assert!(should_include(
            &Scope::Project("my-project".to_string()),
            &search
        ));
    }

    #[test]
    fn test_should_include_excludes_other_project() {
        let search = Some(Scope::Project("my-project".to_string()));
        // Different project excluded
        assert!(!should_include(
            &Scope::Project("other-project".to_string()),
            &search
        ));
        // Team excluded when searching by project
        assert!(!should_include(
            &Scope::Team("some-team".to_string()),
            &search
        ));
    }

    #[test]
    fn test_should_include_team_scope() {
        let search = Some(Scope::Team("my-team".to_string()));
        // Global always included
        assert!(should_include(&Scope::Global, &search));
        // Matching team included
        assert!(should_include(
            &Scope::Team("my-team".to_string()),
            &search
        ));
        // Different team excluded
        assert!(!should_include(
            &Scope::Team("other-team".to_string()),
            &search
        ));
        // Project excluded when searching by team
        assert!(!should_include(
            &Scope::Project("some-project".to_string()),
            &search
        ));
    }

    #[test]
    fn test_calculate_boost_matching_scope() {
        let search = Some(Scope::Project("my-project".to_string()));
        let boost = calculate_boost(
            &Scope::Project("my-project".to_string()),
            &search,
            1.5,
        );
        assert!((boost - 1.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_calculate_boost_global() {
        // Global bullet with a project search scope → no boost (1.0)
        let search = Some(Scope::Project("my-project".to_string()));
        let boost = calculate_boost(&Scope::Global, &search, 1.5);
        assert!((boost - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_calculate_boost_no_filter() {
        // No search scope → no boost (1.0)
        let boost = calculate_boost(&Scope::Global, &None, 1.5);
        assert!((boost - 1.0).abs() < f64::EPSILON);

        let boost = calculate_boost(
            &Scope::Project("foo".to_string()),
            &None,
            1.5,
        );
        assert!((boost - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_scope_config_default() {
        let config = ScopeConfig::default();
        assert!((config.scope_boost - 1.5).abs() < f64::EPSILON);
    }
}
