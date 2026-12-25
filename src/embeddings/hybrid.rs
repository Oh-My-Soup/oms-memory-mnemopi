//! Cosine-similarity + FTS5 BM25 lexical hybrid reranker for dense neural embeddings.

use std::collections::{BTreeMap, BTreeSet};

use oms_contracts::SessionId;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

use crate::{
    beliefs::{BeliefLedger, EpisodeBeliefStatus},
    db::{
        EXCHANGE_TIER, Episode, MnemopiError, cosine_similarity, map_episode_row, normalize_vector,
        sanitize_finite_f64, u64_to_i64,
    },
    recall::fts_bm25_scores,
    rewards::RewardLedger,
};

/// Default dense cosine weight in hybrid dense + lexical scoring (`0.60`).
pub const DEFAULT_HYBRID_DENSE_WEIGHT: f64 = 0.60;

/// Default FTS5 BM25 lexical weight in hybrid dense + lexical scoring (`0.40`).
pub const DEFAULT_HYBRID_LEXICAL_WEIGHT: f64 = 0.40;

/// Maximum candidates scanned from FTS5 BM25 before hybrid fusion (`CS-37`).
const MAX_HYBRID_FTS_CANDIDATES: usize = 256;

/// Configuration for [`hybrid_rerank_scores`] and [`hybrid_dense_lexical_recall`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridRerankConfig {
    /// Relative weight assigned to dense cosine similarity (normalized with `lexical_weight`).
    pub dense_weight: f64,
    /// Relative weight assigned to normalized FTS5 BM25 lexical relevance.
    pub lexical_weight: f64,
    /// Minimum positive cosine similarity required for dense signal contribution.
    pub min_dense_cosine: f64,
    /// Suppress episodes carrying contradicted or superseded beliefs.
    pub suppress_contradicted: bool,
    /// Apply Wilson lower-bound reward rerank multiplier from [`RewardLedger`].
    pub apply_reward_rerank: bool,
    /// Include retained exchange rows (`tier = 'exchange'`).
    pub include_exchanges: bool,
    /// Exclude retained exchange rows belonging to this session (e.g. active session transcript).
    #[serde(default)]
    pub exclude_session: Option<SessionId>,
}

impl Default for HybridRerankConfig {
    fn default() -> Self {
        Self {
            dense_weight: DEFAULT_HYBRID_DENSE_WEIGHT,
            lexical_weight: DEFAULT_HYBRID_LEXICAL_WEIGHT,
            min_dense_cosine: 0.05,
            suppress_contradicted: true,
            apply_reward_rerank: true,
            include_exchanges: false,
            exclude_session: None,
        }
    }
}

impl HybridRerankConfig {
    /// Return normalized `(dense_weight, lexical_weight)` summing to `1.0`.
    pub fn normalized_weights(&self) -> (f64, f64) {
        let dense = sanitize_finite_f64(self.dense_weight, DEFAULT_HYBRID_DENSE_WEIGHT, 0.0, 1.0);
        let lexical =
            sanitize_finite_f64(self.lexical_weight, DEFAULT_HYBRID_LEXICAL_WEIGHT, 0.0, 1.0);
        let sum = dense + lexical;
        if sum <= 0.0 {
            (DEFAULT_HYBRID_DENSE_WEIGHT, DEFAULT_HYBRID_LEXICAL_WEIGHT)
        } else {
            (dense / sum, lexical / sum)
        }
    }
}

/// Raw per-episode dense and lexical signals fed into [`hybrid_rerank_scores`].
#[derive(Debug, Clone, PartialEq)]
pub struct HybridScoreInput {
    pub episode_id: String,
    /// Raw cosine similarity in `[-1.0, 1.0]`, if computed.
    pub dense_cosine: Option<f64>,
    /// Raw SQLite FTS5 `bm25()` score (negative = better match), if matched lexically.
    pub fts5_bm25: Option<f64>,
}

/// Ranked output produced by [`hybrid_rerank_scores`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridScoredItem {
    pub episode_id: String,
    /// Combined score in `[0.0, 1.0]`.
    pub hybrid_score: f64,
    /// Clamped dense cosine contribution in `[0.0, 1.0]`.
    pub dense_score: f64,
    /// Normalized FTS5 BM25 contribution in `[0.0, 1.0)`.
    pub lexical_score: f64,
}

/// Hydrated hybrid recall hit combining dense cosine similarity, FTS5 BM25 lexical relevance,
/// belief projection status, and Wilson reward reranking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridRecallHit {
    pub episode: Episode,
    /// Final score after hybrid fusion, belief suppression/demotion, and reward multiplier.
    pub score: f64,
    /// Pre-reward hybrid dense + lexical score in `[0.0, 1.0]`.
    pub hybrid_score: f64,
    /// Raw dense cosine similarity (if the episode vector matched the query dimension).
    pub dense_cosine: Option<f64>,
    /// Normalized dense cosine score in `[0.0, 1.0]`.
    pub dense_score: f64,
    /// Normalized FTS5 BM25 score in `[0.0, 1.0)`.
    pub lexical_score: f64,
    /// Projected belief status for this episode.
    pub belief_status: EpisodeBeliefStatus,
    /// Wilson 95% lower bound on reward successes (`0.0` if unrewarded).
    pub wilson_lower_bound: f64,
    /// Applied reward rerank multiplier (`1.0` if unrewarded).
    pub reward_multiplier: f64,
}

/// Map a raw SQLite FTS5 `bm25()` score (more negative = stronger match) monotonically
/// into `[0.0, 1.0)` via `mag / (1.0 + mag)`.
pub fn normalize_fts5_bm25(raw_bm25: f64) -> f64 {
    if !raw_bm25.is_finite() {
        return 0.0;
    }
    let magnitude = if raw_bm25 < 0.0 { -raw_bm25 } else { 0.0 };
    if magnitude <= 0.0 {
        0.0
    } else {
        (magnitude / (1.0 + magnitude)).clamp(0.0, 1.0)
    }
}

/// Deterministically combine dense cosine similarities and FTS5 BM25 lexical scores.
pub fn hybrid_rerank_scores(
    inputs: &[HybridScoreInput],
    config: &HybridRerankConfig,
) -> Vec<HybridScoredItem> {
    let (dense_weight, lexical_weight) = config.normalized_weights();
    let min_cos = sanitize_finite_f64(config.min_dense_cosine, 0.05, -1.0, 1.0);

    let mut scored = Vec::with_capacity(inputs.len());
    for item in inputs {
        let dense_score = item
            .dense_cosine
            .filter(|cos| cos.is_finite() && *cos >= min_cos)
            .map_or(0.0, |cos| cos.clamp(0.0, 1.0));
        let lexical_score = item.fts5_bm25.map_or(0.0, normalize_fts5_bm25);
        if dense_score <= 0.0 && lexical_score <= 0.0 {
            continue;
        }
        let hybrid_score =
            (dense_weight * dense_score + lexical_weight * lexical_score).clamp(0.0, 1.0);
        scored.push(HybridScoredItem {
            episode_id: item.episode_id.clone(),
            hybrid_score,
            dense_score,
            lexical_score,
        });
    }

    scored.sort_by(|lhs, rhs| {
        rhs.hybrid_score
            .total_cmp(&lhs.hybrid_score)
            .then_with(|| rhs.dense_score.total_cmp(&lhs.dense_score))
            .then_with(|| lhs.episode_id.cmp(&rhs.episode_id))
    });
    scored
}

/// Execute hybrid dense-cosine + SQLite FTS5 BM25 recall within `scope_key`, applying
/// [`BeliefLedger`] contradiction suppression and [`RewardLedger`] Wilson reranking.
pub fn hybrid_dense_lexical_recall(
    conn: &Connection,
    scope_key: &str,
    query: &str,
    query_embedding: &[f32],
    top_k: usize,
    config: &HybridRerankConfig,
) -> Result<Vec<HybridRecallHit>, MnemopiError> {
    if top_k == 0 {
        return Ok(Vec::new());
    }
    let min_cos = sanitize_finite_f64(config.min_dense_cosine, 0.05, -1.0, 1.0);
    let excluded_id = config
        .exclude_session
        .map(|session_id| u64_to_i64(session_id.as_u64(), "session_id"))
        .transpose()?;
    let normalized_query = normalize_vector(query_embedding);
    let fts_scores = fts_bm25_scores(
        conn,
        scope_key,
        query,
        config.include_exchanges,
        config.exclude_session,
        MAX_HYBRID_FTS_CANDIDATES,
    )?;

    let mut episodes_by_id: BTreeMap<String, Episode> = BTreeMap::new();
    let mut dense_cosines: BTreeMap<String, f64> = BTreeMap::new();
    let mut candidate_ids: BTreeSet<String> = fts_scores.keys().cloned().collect();

    {
        let mut stmt = conn.prepare(
            "SELECT id, scope_key, content, tier, importance, created_at_ms, last_accessed_ms,
                    access_count, embedding_blob, binary_vec, forgotten, invalidated, placement,
                    content_digest, blob_ref, metadata_json
             FROM episodic_memory
             WHERE scope_key = ?1
               AND forgotten = 0
               AND invalidated = 0
               AND (tier != ?3
                    OR (?2 AND (?4 IS NULL
                                OR json_extract(metadata_json, '$.session_id') IS NOT ?4)))",
        )?;
        let rows = stmt.query_map(
            params![
                scope_key,
                config.include_exchanges,
                EXCHANGE_TIER,
                excluded_id
            ],
            map_episode_row,
        )?;
        for row in rows {
            let episode = row?;
            let cos = normalized_query
                .as_deref()
                .and_then(|q_vec| cosine_similarity(q_vec, &episode.embedding));
            let has_fts = fts_scores.contains_key(&episode.id);
            if let Some(sim) = cos {
                dense_cosines.insert(episode.id.clone(), sim);
                if sim.is_finite() && sim >= min_cos {
                    candidate_ids.insert(episode.id.clone());
                }
            }
            if has_fts || candidate_ids.contains(&episode.id) {
                episodes_by_id.insert(episode.id.clone(), episode);
            }
        }
    }

    if candidate_ids.is_empty() {
        return Ok(Vec::new());
    }

    let score_inputs: Vec<HybridScoreInput> = candidate_ids
        .iter()
        .map(|ep_id| HybridScoreInput {
            episode_id: ep_id.clone(),
            dense_cosine: dense_cosines.get(ep_id).copied(),
            fts5_bm25: fts_scores.get(ep_id).copied(),
        })
        .collect();
    let ranked = hybrid_rerank_scores(&score_inputs, config);
    if ranked.is_empty() {
        return Ok(Vec::new());
    }

    let ranked_ids: Vec<String> = ranked.iter().map(|item| item.episode_id.clone()).collect();
    let belief_statuses = BeliefLedger::project_episode_statuses(conn, scope_key, &ranked_ids)?;
    let reward_map = if config.apply_reward_rerank {
        RewardLedger::list_for_scope(conn, scope_key)?
    } else {
        BTreeMap::new()
    };

    let mut hits = Vec::with_capacity(ranked.len());
    for item in ranked {
        let Some(episode) = episodes_by_id.remove(&item.episode_id) else {
            continue;
        };
        let belief_status = belief_statuses
            .get(&item.episode_id)
            .copied()
            .unwrap_or(EpisodeBeliefStatus::Neutral);
        if config.suppress_contradicted && belief_status.is_suppressed() {
            continue;
        }
        let belief_factor = if belief_status.is_suppressed() {
            0.05
        } else {
            1.0
        };
        let (wilson_lower_bound, reward_multiplier) = if config.apply_reward_rerank {
            match reward_map.get(&item.episode_id) {
                Some(entry) => (entry.wilson_lower, entry.multiplier),
                None => (0.0, 1.0),
            }
        } else {
            (0.0, 1.0)
        };
        let raw_final = item.hybrid_score * belief_factor * reward_multiplier;
        let final_score = if raw_final.is_finite() {
            raw_final
        } else {
            0.0
        };
        hits.push(HybridRecallHit {
            dense_cosine: dense_cosines.get(&item.episode_id).copied(),
            episode,
            score: final_score,
            hybrid_score: item.hybrid_score,
            dense_score: item.dense_score,
            lexical_score: item.lexical_score,
            belief_status,
            wilson_lower_bound,
            reward_multiplier,
        });
    }

    hits.sort_by(|lhs, rhs| {
        rhs.score
            .total_cmp(&lhs.score)
            .then_with(|| rhs.hybrid_score.total_cmp(&lhs.hybrid_score))
            .then_with(|| lhs.episode.id.cmp(&rhs.episode.id))
    });
    hits.truncate(top_k);
    Ok(hits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_reranker_rewards_agreement_between_dense_cosine_and_bm25() {
        let config = HybridRerankConfig::default();
        let inputs = vec![
            HybridScoreInput {
                episode_id: "ep_lexical_only".to_owned(),
                dense_cosine: Some(0.02),
                fts5_bm25: Some(-4.0),
            },
            HybridScoreInput {
                episode_id: "ep_semantic_only".to_owned(),
                dense_cosine: Some(0.88),
                fts5_bm25: None,
            },
            HybridScoreInput {
                episode_id: "ep_both_strong".to_owned(),
                dense_cosine: Some(0.85),
                fts5_bm25: Some(-4.0),
            },
        ];

        let ranked = hybrid_rerank_scores(&inputs, &config);
        assert_eq!(ranked.len(), 3);
        assert_eq!(ranked[0].episode_id, "ep_both_strong");
        assert_eq!(ranked[1].episode_id, "ep_semantic_only");
        assert_eq!(ranked[2].episode_id, "ep_lexical_only");
        assert!(ranked[0].hybrid_score > ranked[1].hybrid_score);
        assert!(ranked[1].hybrid_score > ranked[2].hybrid_score);
    }

    #[test]
    fn normalize_fts5_bm25_handles_negative_zero_positive_and_non_finite() {
        assert_eq!(normalize_fts5_bm25(0.0), 0.0);
        assert_eq!(normalize_fts5_bm25(2.5), 0.0);
        assert_eq!(normalize_fts5_bm25(f64::NAN), 0.0);
        assert_eq!(normalize_fts5_bm25(f64::NEG_INFINITY), 0.0);
        assert!(normalize_fts5_bm25(-5.0) > normalize_fts5_bm25(-1.0));
        assert!(normalize_fts5_bm25(-100.0) < 1.0);
    }
}
