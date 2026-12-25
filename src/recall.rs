//! 5-Voice Polyphonic Recall with Reciprocal Rank Fusion (RRF), Belief Projection
//! contradiction suppression, Wilson Score Lower Bound reranking, and MMR diversity
//! selection (parity with `mnemopi/src/core/{polyphonic-recall,mmr}.ts`).

mod voices;

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
};

use oms_contracts::SessionId;
use oms_mnemopi_kernel::{
    DEFAULT_RRF_K, NUM_POLYPHONIC_VOICES, RRF_SCALE, SCORE_SCALE, fuse_five_voices, rrf_term,
};
use rusqlite::{Connection, TransactionBehavior, params};
use serde::{Deserialize, Serialize};

use self::voices::{
    SqlRecallFilter, fact_voice_filtered, fts_voice_filtered, graph_voice_filtered,
    temporal_voice_filtered, vector_voice_filtered,
};
pub use self::voices::{fact_voice, fts_voice, graph_voice, temporal_voice, vector_voice};
use crate::{
    beliefs::{BeliefLedger, EpisodeBeliefStatus},
    db::{
        EXCHANGE_TIER, Episode, MnemopiError, get_episode_conn, now_unix_ms, sanitize_finite_f64,
        tokenize_words, u64_to_i64,
    },
    rewards::RewardLedger,
    tools::extract_episode_tags,
};

/// How many retained conversation exchanges may appear in a recall or reflection (`CS-83`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Exchanges {
    /// Include retained exchanges without a separate cap.
    All,
    /// Include at most `n` retained exchanges, reserving remaining slots for durable memories.
    AtMost(NonZeroUsize),
    /// Exclude retained exchanges completely (`tier = 'exchange'`).
    None,
}

impl Exchanges {
    pub(crate) const fn include_exchanges(self) -> bool {
        !matches!(self, Self::None)
    }

    pub(crate) const fn max_count(self) -> usize {
        match self {
            Self::All => usize::MAX,
            Self::AtMost(limit) => limit.get(),
            Self::None => 0,
        }
    }
}

/// Optional pre-selection filters pushed down into every retrieval voice before `VOICE_MAX_RESULTS`
/// truncation and MMR diversity selection.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct RecallFilter {
    pub(crate) min_importance: Option<f64>,
    pub(crate) min_created_at_ms: Option<u64>,
    pub(crate) tags: Vec<String>,
    /// When `true`, drop hits surfaced solely by the `Temporal` recency voice so explicit
    /// tool/URI queries return empty when nothing actually matches the query.
    pub(crate) require_non_temporal_voice: bool,
}

impl RecallFilter {
    pub(crate) fn matches_episode(&self, episode: &Episode) -> bool {
        if let Some(min_imp) = self.min_importance {
            if episode.importance < min_imp {
                return false;
            }
        }
        if let Some(min_ts) = self.min_created_at_ms {
            if episode.created_at_ms < min_ts {
                return false;
            }
        }
        if !self.tags.is_empty() {
            let ep_tags = extract_episode_tags(&episode.metadata);
            if !self.tags.iter().any(|wanted| ep_tags.contains(wanted)) {
                return false;
            }
        }
        true
    }
}

/// Standard RRF constant (`1 / (k + rank)`), matching `POLYPHONIC_RRF_K = 60`.
pub const POLYPHONIC_RRF_K: f64 = 60.0;
/// Default MMR relevance-vs-diversity trade-off parameter (`0.7`), matching `mmr.ts`.
pub const DEFAULT_MMR_LAMBDA: f64 = 0.7;
/// Default near-duplicate token Jaccard threshold, matching `polyphonic-recall.ts`.
pub const DEFAULT_NEAR_DUPLICATE_JACCARD: f64 = 0.8;
/// Default exponential recency decay constant in days (7 days).
pub const DEFAULT_TEMPORAL_DECAY_DAYS: f64 = 7.0;
/// Maximum hop depth for entity triple graph traversal (`A -> B -> C`).
pub const GRAPH_VOICE_MAX_DEPTH: usize = 2;
/// Frontier cap per hop to keep dense graphs bounded.
pub const GRAPH_VOICE_MAX_FRONTIER: usize = 32;
/// Maximum results returned by a single voice before fusion.
pub const VOICE_MAX_RESULTS: usize = 64;

/// The five retrieval voices fused by [`polyphonic_recall`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolyphonicVoice {
    Fts,
    Vector,
    Graph,
    Fact,
    Temporal,
}

/// Raw hit emitted by one retrieval voice before RRF fusion.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceHit {
    pub episode_id: String,
    pub voice: PolyphonicVoice,
    pub raw_score: f64,
}

/// Tunable options controlling [`polyphonic_recall`].
#[derive(Debug, Clone, PartialEq)]
pub struct RecallOptions {
    pub top_k: usize,
    pub rrf_k: f64,
    pub mmr_lambda: f64,
    pub near_duplicate_jaccard: Option<f64>,
    pub query_embedding: Option<Vec<f32>>,
    pub now_ms: Option<u64>,
    pub temporal_decay_days: f64,
    pub min_vector_cosine: f64,
    pub suppress_contradicted: bool,
    pub apply_reward_rerank: bool,
    /// Leave out retained exchanges of this session, because its transcript already has them.
    pub exclude_session: Option<SessionId>,
}

impl Default for RecallOptions {
    fn default() -> Self {
        Self {
            top_k: 10,
            rrf_k: POLYPHONIC_RRF_K,
            mmr_lambda: DEFAULT_MMR_LAMBDA,
            near_duplicate_jaccard: Some(DEFAULT_NEAR_DUPLICATE_JACCARD),
            query_embedding: None,
            now_ms: None,
            temporal_decay_days: DEFAULT_TEMPORAL_DECAY_DAYS,
            min_vector_cosine: 0.05,
            suppress_contradicted: true,
            apply_reward_rerank: true,
            exclude_session: None,
        }
    }
}

/// Hydrated recall result containing fused RRF score, per-voice contributions,
/// projected belief status, and Wilson reward reranking statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallHit {
    pub episode: Episode,
    /// Final score after RRF fusion, belief projection adjustment, and Wilson reward multiplier.
    pub score: f64,
    /// Raw Reciprocal Rank Fusion score summed across active voices.
    pub rrf_score: f64,
    /// Individual RRF contribution `1 / (k + rank)` per voice that surfaced this episode.
    pub voice_scores: BTreeMap<PolyphonicVoice, f64>,
    /// Projected belief status for this episode.
    pub belief_status: EpisodeBeliefStatus,
    /// Wilson 95% lower bound on reward successes (0.0 if unrewarded).
    pub wilson_lower_bound: f64,
    /// Applied reward reranking multiplier (1.0 if unrewarded).
    pub reward_multiplier: f64,
}

/// Token Jaccard similarity in `[0.0, 1.0]` between two text strings (parity with `mmr.ts`).
pub fn jaccard_similarity(text_a: &str, text_b: &str) -> f64 {
    word_set_similarity(&word_set(text_a), &word_set(text_b))
}

fn word_set(text: &str) -> BTreeSet<String> {
    tokenize_words(text)
        .into_iter()
        .filter(|word| word.len() >= 2)
        .collect()
}

#[expect(
    clippy::cast_precision_loss,
    reason = "word counts of in-memory strings stay far below 2^53"
)]
fn word_set_similarity(words_a: &BTreeSet<String>, words_b: &BTreeSet<String>) -> f64 {
    if words_a.is_empty() || words_b.is_empty() {
        return 0.0;
    }
    let intersection = words_a.intersection(words_b).count();
    let union = words_a.len() + words_b.len() - intersection;
    if union == 0 {
        0.0
    } else {
        (intersection as f64) / (union as f64)
    }
}

/// Maximal Marginal Relevance (MMR) greedy diversity selection with optional near-duplicate
/// filtering (parity with `mmr.ts` & `polyphonic-recall.ts`).
///
/// Relevance scores are normalized by the maximum candidate score so relevance and similarity
/// operate on the same `[0.0, 1.0]` scale under `lambda * rel - (1 - lambda) * max_sim`.
pub fn mmr_rerank<T, S, Sim>(
    candidates: Vec<T>,
    top_k: usize,
    lambda: f64,
    near_duplicate_threshold: Option<f64>,
    score_fn: S,
    similarity_fn: Sim,
) -> Vec<T>
where
    S: Fn(&T) -> f64,
    Sim: Fn(&T, &T) -> f64,
{
    mmr_rerank_limited(
        candidates,
        top_k,
        lambda,
        near_duplicate_threshold,
        score_fn,
        similarity_fn,
        |_| false,
        usize::MAX,
    )
}

/// [`mmr_rerank`] that selects at most `max_limited` of the candidates for which `is_limited` holds.
/// Such a candidate does not push out one of the others that is similar to it.
#[expect(
    clippy::too_many_arguments,
    reason = "the parameters of mmr_rerank and the two of the limit"
)]
fn mmr_rerank_limited<T>(
    mut candidates: Vec<T>,
    top_k: usize,
    lambda: f64,
    near_duplicate_threshold: Option<f64>,
    score_fn: impl Fn(&T) -> f64,
    similarity_fn: impl Fn(&T, &T) -> f64,
    is_limited: impl Fn(&T) -> bool,
    max_limited: usize,
) -> Vec<T> {
    if top_k == 0 {
        return Vec::new();
    }
    let lambda = sanitize_finite_f64(lambda, DEFAULT_MMR_LAMBDA, 0.0, 1.0);
    let near_duplicate_threshold = near_duplicate_threshold
        .map(|threshold| sanitize_finite_f64(threshold, DEFAULT_NEAR_DUPLICATE_JACCARD, 0.0, 1.0));
    let safe_score = |item: &T| -> f64 {
        let score = score_fn(item);
        if score.is_finite() { score } else { 0.0 }
    };
    if max_limited == 0 {
        candidates.retain(|candidate| !is_limited(candidate));
    }
    candidates.sort_by(|lhs, rhs| safe_score(rhs).total_cmp(&safe_score(lhs)));

    let Some(top) = candidates.first() else {
        return Vec::new();
    };
    let max_score = safe_score(top).max(1e-12);
    let mut selected: Vec<T> = Vec::with_capacity(top_k.min(candidates.len()));
    // Each candidate with its highest similarity to any selected item.
    let mut remaining: Vec<(T, f64)> = candidates
        .into_iter()
        .map(|candidate| (candidate, 0.0))
        .collect();

    let (first, _) = remaining.remove(0);
    selected.push(first);
    let mut limited_count = 0;

    while selected.len() < top_k {
        let Some(newest) = selected.last() else {
            break;
        };
        let is_newest_limited = is_limited(newest);
        if is_newest_limited {
            limited_count += 1;
            if limited_count == max_limited {
                remaining.retain(|(candidate, _)| !is_limited(candidate));
            }
        }
        for (cand, max_sim) in &mut remaining {
            if is_newest_limited && !is_limited(cand) {
                continue;
            }
            let sim = sanitize_finite_f64(similarity_fn(cand, newest), 0.0, 0.0, 1.0);
            if sim > *max_sim {
                *max_sim = sim;
            }
        }
        // Filter out near-duplicates of already-selected items when a threshold is configured.
        if let Some(thresh) = near_duplicate_threshold {
            remaining.retain(|(_, max_sim)| *max_sim <= thresh);
        }

        let mut best_idx = None;
        let mut best_mmr = f64::NEG_INFINITY;

        for (idx, (cand, max_sim)) in remaining.iter().enumerate() {
            let rel_norm = sanitize_finite_f64(safe_score(cand) / max_score, 0.0, 0.0, 1.0);
            let mmr = lambda * rel_norm - (1.0 - lambda) * max_sim;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_idx = Some(idx);
            }
        }

        let Some(best_idx) = best_idx else {
            break;
        };
        let (chosen, _) = remaining.remove(best_idx);
        selected.push(chosen);
    }

    selected
}

const ALL_VOICES: [PolyphonicVoice; NUM_POLYPHONIC_VOICES] = [
    PolyphonicVoice::Fts,
    PolyphonicVoice::Vector,
    PolyphonicVoice::Graph,
    PolyphonicVoice::Fact,
    PolyphonicVoice::Temporal,
];

const fn voice_slot(voice: PolyphonicVoice) -> usize {
    match voice {
        PolyphonicVoice::Fts => 0,
        PolyphonicVoice::Vector => 1,
        PolyphonicVoice::Graph => 2,
        PolyphonicVoice::Fact => 3,
        PolyphonicVoice::Temporal => 4,
    }
}

/// Fuse hits from up to 5 polyphonic retrieval voices (`FTS`, `Vector`, `Graph`, `Fact`,
/// `Temporal`) via the Verus-verified [`oms_mnemopi_kernel::fuse_five_voices`] and
/// [`oms_mnemopi_kernel::rrf_term`] Reciprocal Rank Fusion reducers.
#[expect(
    clippy::cast_precision_loss,
    reason = "scaled RRF scores are small integers, and the u64::MAX bound only needs to be approximate"
)]
pub fn combine_voices_rrf(
    voices: &[Vec<VoiceHit>],
    rrf_k: f64,
) -> BTreeMap<String, (f64, BTreeMap<PolyphonicVoice, f64>)> {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the value is finite, non-negative and below u64::MAX when cast"
    )]
    let k_u64: u64 = if rrf_k.is_finite() && rrf_k >= 0.0 {
        let rounded = rrf_k.round();
        if rounded >= (u64::MAX as f64) {
            u64::MAX
        } else {
            rounded as u64
        }
    } else {
        DEFAULT_RRF_K
    };

    let mut ranks_by_episode: BTreeMap<String, [Option<u64>; NUM_POLYPHONIC_VOICES]> =
        BTreeMap::new();

    for voice_hits in voices {
        if voice_hits.is_empty() {
            continue;
        }
        let mut sorted = voice_hits.clone();
        sorted.sort_by(|lhs, rhs| {
            let sa = if lhs.raw_score.is_finite() {
                lhs.raw_score
            } else {
                0.0
            };
            let sb = if rhs.raw_score.is_finite() {
                rhs.raw_score
            } else {
                0.0
            };
            sb.total_cmp(&sa)
                .then_with(|| lhs.episode_id.cmp(&rhs.episode_id))
        });

        let mut ranked = BTreeSet::new();
        for hit in sorted {
            if !ranked.insert(hit.episode_id.clone()) {
                continue;
            }
            let rank_1based = u64::try_from(ranked.len()).unwrap_or(u64::MAX);
            let slot = voice_slot(hit.voice);
            let entry = ranks_by_episode
                .entry(hit.episode_id)
                .or_insert([None; NUM_POLYPHONIC_VOICES]);
            #[expect(
                clippy::indexing_slicing,
                reason = "voice_slot returns 0..=4 and the array has NUM_POLYPHONIC_VOICES (5) slots"
            )]
            let best = &mut entry[slot];
            *best = Some(match *best {
                Some(prev) => prev.min(rank_1based),
                None => rank_1based,
            });
        }
    }

    let weights = [SCORE_SCALE; NUM_POLYPHONIC_VOICES];
    let scale = RRF_SCALE as f64;
    let mut combined: BTreeMap<String, (f64, BTreeMap<PolyphonicVoice, f64>)> = BTreeMap::new();

    for (episode_id, ranks) in ranks_by_episode {
        let fused_scaled = fuse_five_voices(weights, ranks, k_u64).unwrap_or(0);
        let mut voice_scores = BTreeMap::new();
        for ((&voice, rank), &weight) in ALL_VOICES.iter().zip(ranks).zip(&weights) {
            if let Some(rank_1based) = rank {
                let term_scaled = rrf_term(weight, k_u64, rank_1based).unwrap_or(0);
                voice_scores.insert(voice, (term_scaled as f64) / scale);
            }
        }
        combined.insert(episode_id, ((fused_scaled as f64) / scale, voice_scores));
    }

    combined
}

/// Execute 5-voice Polyphonic Recall (`fts`, `vector`, `graph`, `fact`, `temporal`),
/// followed by belief contradiction suppression, Wilson reward reranking, and MMR selection.
pub fn polyphonic_recall(
    conn: &mut Connection,
    scope_key: &str,
    query: &str,
    options: &RecallOptions,
) -> Result<Vec<RecallHit>, MnemopiError> {
    recall_with_exchanges_filtered(
        conn,
        scope_key,
        query,
        options,
        Exchanges::All,
        &RecallFilter::default(),
    )
}

/// Query raw SQLite FTS5 `bm25(fts_episodes)` scores for active episodes in `scope_key`.
pub(crate) fn fts_bm25_scores(
    conn: &Connection,
    scope_key: &str,
    query: &str,
    include_exchanges: bool,
    exclude_session: Option<SessionId>,
    limit: usize,
) -> Result<BTreeMap<String, f64>, MnemopiError> {
    voices::fts_bm25_scores(
        conn,
        scope_key,
        query,
        include_exchanges,
        exclude_session,
        limit,
    )
}

/// Execute the 5-voice retrieval, pre-selection [`RecallFilter`], RRF fusion, belief projection,
/// and Wilson reward scoring stages of [`polyphonic_recall`] without applying MMR truncation or
/// mutating access counts.
///
/// Used by [`recall_with_exchanges_filtered`] and scoped hybrid recall so polyphonic and
/// dense+lexical signals can be fused before a single unified MMR diversity pass and single
/// access-stat update.
pub(crate) fn polyphonic_recall_candidates(
    conn: &Connection,
    scope_key: &str,
    query: &str,
    options: &RecallOptions,
    exchanges: Exchanges,
    filter: &RecallFilter,
) -> Result<Vec<RecallHit>, MnemopiError> {
    if options.top_k == 0 {
        return Ok(Vec::new());
    }
    let now_ms = options.now_ms.unwrap_or_else(now_unix_ms);
    let include_exchanges = exchanges.include_exchanges();
    let sql_filter = SqlRecallFilter::from_filter(filter)?;

    let matches = fts_voice_filtered(
        conn,
        scope_key,
        query,
        options.exclude_session,
        include_exchanges,
        &sql_filter,
    )?;
    // A scope has many retained exchanges. Recency or a loose vector match alone would add
    // unrelated talk to every prompt, so one of the words has to match. The others are left out
    // here already. Memories that were stored on purpose need no matching word, and exchanges do
    // not take their places.
    let v_vec = vector_voice_filtered(
        conn,
        scope_key,
        query,
        options.query_embedding.as_deref(),
        options.min_vector_cosine,
        Some(&matches.exchange_ids),
        &sql_filter,
    )?;
    let v_graph = graph_voice_filtered(conn, scope_key, query, include_exchanges, &sql_filter)?;
    let v_fact = fact_voice_filtered(conn, scope_key, query, include_exchanges, &sql_filter)?;
    let v_temporal = temporal_voice_filtered(
        conn,
        scope_key,
        now_ms,
        options.temporal_decay_days,
        Some(&matches.exchange_ids),
        &sql_filter,
    )?;

    let fused = combine_voices_rrf(
        &[matches.hits, v_vec, v_graph, v_fact, v_temporal],
        options.rrf_k,
    );
    if fused.is_empty() {
        return Ok(Vec::new());
    }

    let candidate_ids: Vec<String> = fused.keys().cloned().collect();
    let belief_statuses = BeliefLedger::project_episode_statuses(conn, scope_key, &candidate_ids)?;
    let reward_map = if options.apply_reward_rerank {
        RewardLedger::list_for_scope(conn, scope_key)?
    } else {
        BTreeMap::new()
    };

    let mut hydrated = Vec::with_capacity(fused.len());
    for (episode_id, (rrf_score, voice_scores)) in fused {
        if filter.require_non_temporal_voice
            && !voice_scores
                .keys()
                .any(|voice| *voice != PolyphonicVoice::Temporal)
        {
            continue;
        }
        let Some(episode) = get_episode_conn(conn, &episode_id)? else {
            continue;
        };
        if episode.forgotten || episode.invalidated || episode.scope_key != scope_key {
            continue;
        }
        if !filter.matches_episode(&episode) {
            continue;
        }
        // Facts and triples can belong to a retained exchange too.
        if episode.tier == EXCHANGE_TIER
            && (!include_exchanges || !voice_scores.contains_key(&PolyphonicVoice::Fts))
        {
            continue;
        }

        let belief_status = belief_statuses
            .get(&episode_id)
            .copied()
            .unwrap_or(EpisodeBeliefStatus::Neutral);

        if options.suppress_contradicted && belief_status.is_suppressed() {
            continue;
        }

        let belief_factor = if belief_status.is_suppressed() {
            0.05
        } else {
            1.0
        };

        let (wilson_lb, reward_mult) = if options.apply_reward_rerank {
            match reward_map.get(&episode_id) {
                Some(entry) => (entry.wilson_lower, entry.multiplier),
                None => (0.0, 1.0),
            }
        } else {
            (0.0, 1.0)
        };

        let raw_final = rrf_score * belief_factor * reward_mult;
        let final_score = if raw_final.is_finite() {
            raw_final
        } else {
            0.0
        };

        hydrated.push(RecallHit {
            episode,
            score: final_score,
            rrf_score,
            voice_scores,
            belief_status,
            wilson_lower_bound: wilson_lb,
            reward_multiplier: reward_mult,
        });
    }

    // Deterministic pre-sort before MMR tie-breaking.
    hydrated.sort_by(|lhs, rhs| {
        rhs.score
            .total_cmp(&lhs.score)
            .then_with(|| lhs.episode.id.cmp(&rhs.episode.id))
    });
    Ok(hydrated)
}

/// [`polyphonic_recall`] parameterized by exchange allowance and pre-selection [`RecallFilter`]
/// pushed into every voice query before `VOICE_MAX_RESULTS` and MMR selection.
pub(crate) fn recall_with_exchanges_filtered(
    conn: &mut Connection,
    scope_key: &str,
    query: &str,
    options: &RecallOptions,
    exchanges: Exchanges,
    filter: &RecallFilter,
) -> Result<Vec<RecallHit>, MnemopiError> {
    if options.top_k == 0 {
        return Ok(Vec::new());
    }
    let now_ms = options.now_ms.unwrap_or_else(now_unix_ms);
    let hydrated =
        polyphonic_recall_candidates(conn, scope_key, query, options, exchanges, filter)?;
    if hydrated.is_empty() {
        return Ok(Vec::new());
    }

    let with_words: Vec<(RecallHit, BTreeSet<String>)> = hydrated
        .into_iter()
        .map(|hit| {
            let words = word_set(&hit.episode.content);
            (hit, words)
        })
        .collect();
    let selected: Vec<RecallHit> = mmr_rerank_limited(
        with_words,
        options.top_k,
        options.mmr_lambda,
        options.near_duplicate_jaccard,
        |(hit, _)| hit.score,
        |(_, lhs), (_, rhs)| word_set_similarity(lhs, rhs),
        |(hit, _)| hit.episode.tier == EXCHANGE_TIER,
        exchanges.max_count(),
    )
    .into_iter()
    .map(|(hit, _)| hit)
    .collect();

    let now_i64 = u64_to_i64(now_ms, "last_accessed_ms")?;
    #[expect(
        clippy::let_underscore_must_use,
        reason = "access statistics are best-effort and must not fail a completed recall"
    )]
    let _ = record_access(conn, &selected, now_i64);

    Ok(selected)
}

/// Record when the episodes of `hits` were recalled, and how often. One transaction, because each
/// one waits for the disk, and for other processes that write.
pub(crate) fn record_access(
    conn: &mut Connection,
    hits: &[RecallHit],
    now_ms: i64,
) -> Result<(), MnemopiError> {
    if hits.is_empty() {
        return Ok(());
    }
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    for hit in hits {
        tx.execute(
            "UPDATE episodic_memory
             SET last_accessed_ms = ?1, access_count = access_count + 1
             WHERE id = ?2",
            params![now_ms, hit.episode.id],
        )?;
    }
    tx.commit()?;
    Ok(())
}
