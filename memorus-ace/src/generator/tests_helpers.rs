//! Small test-only helpers shared by the generator submodule tests.
#![cfg(test)]

use super::{
    freshness, scorer::ScoreBreakdown, verification, ScoredBullet, SearchMode,
};
use memorus_core::models::bullet::BulletMetadata;

/// Build a minimally-valid [`ScoredBullet`] with a given final score.
pub fn make_scored(bullet: BulletMetadata, final_score: f64) -> ScoredBullet {
    let scores = ScoreBreakdown {
        keyword_score: 0.0,
        fuzzy_score: 0.0,
        metadata_score: 0.0,
        semantic_score: 0.0,
        decay_weight: bullet.decay_weight,
        recency_boost: 1.0,
        scope_boost: 1.0,
    };
    ScoredBullet {
        verification_hints: verification::generate_hints(&bullet.content),
        freshness: freshness::compute_freshness(&bullet),
        bullet,
        final_score,
        scores,
        mode: SearchMode::Degraded,
        token_count: 0,
    }
}
