//! 5-Voice Polyphonic Recall with Reciprocal Rank Fusion (RRF), Belief Projection
//! contradiction suppression, Wilson Score Lower Bound reranking, and MMR diversity
//! selection (parity with `mnemopi/src/core/{polyphonic-recall,mmr}.ts`).

use std::collections::{BTreeMap, BTreeSet};

use oms_contracts::SessionId;
use oms_mnemopi_kernel::{
    DEFAULT_RRF_K, NUM_POLYPHONIC_VOICES, RRF_SCALE, SCORE_SCALE, fuse_five_voices, rrf_term,
};
use rusqlite::{Connection, TransactionBehavior, params};
use serde::{Deserialize, Serialize};

use crate::{
    beliefs::{BeliefLedger, EpisodeBeliefStatus},
    db::{
        DEFAULT_EMBEDDING_DIM, EXCHANGE_TIER, Episode, MnemopiError, canonical_text,
        cosine_similarity, get_episode_conn, hash_ngram_embed, map_episode_row, normalize_vector,
        now_unix_ms, sanitize_finite_f64, tokenize_words, u64_to_i64,
    },
    rewards::RewardLedger,
};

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
/// Distinct words of a query that the full-text voice searches for. A query can be a long prompt.
const FTS_MAX_QUERY_TERMS: usize = 64;

/// Common English stop words filtered when extracting graph/fact query seeds.
const STOP_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could", "did",
    "do", "does", "for", "from", "had", "has", "have", "he", "her", "here", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "just", "me", "my", "no", "not", "of", "on", "or",
    "our", "out", "she", "should", "so", "some", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "us", "was", "we", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "would", "you", "your",
];

fn is_stop_word(word: &str) -> bool {
    STOP_WORDS.binary_search(&word).is_ok()
}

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
    mut candidates: Vec<T>,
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

    while selected.len() < top_k {
        let Some(newest) = selected.last() else {
            break;
        };
        for (cand, max_sim) in &mut remaining {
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
    if options.top_k == 0 {
        return Ok(Vec::new());
    }
    let now_ms = options.now_ms.unwrap_or_else(now_unix_ms);

    let v_fts = fts_voice_excluding(conn, scope_key, query, options.exclude_session)?;
    // A scope has many retained exchanges. Recency or a loose vector match alone would add
    // unrelated talk to every prompt, so one of the words has to match. The others are left out
    // here already, or they would take all the places of the memories that were stored on purpose.
    let matched_ids: Vec<&str> = v_fts.iter().map(|hit| hit.episode_id.as_str()).collect();
    let matched_ids = serde_json::to_string(&matched_ids)?;
    let v_vec = vector_voice_among(
        conn,
        scope_key,
        query,
        options.query_embedding.as_deref(),
        options.min_vector_cosine,
        Some(&matched_ids),
    )?;
    let v_graph = graph_voice(conn, scope_key, query)?;
    let v_fact = fact_voice(conn, scope_key, query)?;
    let v_temporal = temporal_voice_among(
        conn,
        scope_key,
        now_ms,
        options.temporal_decay_days,
        Some(&matched_ids),
    )?;

    let fused = combine_voices_rrf(&[v_fts, v_vec, v_graph, v_fact, v_temporal], options.rrf_k);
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
        let Some(episode) = get_episode_conn(conn, &episode_id)? else {
            continue;
        };
        if episode.forgotten || episode.invalidated || episode.scope_key != scope_key {
            continue;
        }
        // Facts and triples can belong to a retained exchange too.
        if episode.tier == EXCHANGE_TIER && !voice_scores.contains_key(&PolyphonicVoice::Fts) {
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

    let with_words: Vec<(RecallHit, BTreeSet<String>)> = hydrated
        .into_iter()
        .map(|hit| {
            let words = word_set(&hit.episode.content);
            (hit, words)
        })
        .collect();
    let selected: Vec<RecallHit> = mmr_rerank(
        with_words,
        options.top_k,
        options.mmr_lambda,
        options.near_duplicate_jaccard,
        |(hit, _)| hit.score,
        |(_, lhs), (_, rhs)| word_set_similarity(lhs, rhs),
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
fn record_access(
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

/// Voice 1: SQLite FTS5 BM25 retrieval over `fts_episodes`.
pub fn fts_voice(
    conn: &Connection,
    scope_key: &str,
    query: &str,
) -> Result<Vec<VoiceHit>, MnemopiError> {
    fts_voice_excluding(conn, scope_key, query, None)
}

/// [`fts_voice`] without the retained exchanges of `exclude_session`.
#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "VOICE_MAX_RESULTS is 64 and bounds both the SQL limit and the row ranks"
)]
fn fts_voice_excluding(
    conn: &Connection,
    scope_key: &str,
    query: &str,
    exclude_session: Option<SessionId>,
) -> Result<Vec<VoiceHit>, MnemopiError> {
    let mut tokens = tokenize_words(query);
    // Common words match almost every exchange. A query of nothing else searches only the memories
    // that were stored on purpose.
    let has_content_words = tokens
        .iter()
        .any(|tok| tok.len() >= 2 && !is_stop_word(tok));
    if has_content_words {
        tokens.retain(|tok| !is_stop_word(tok));
    }
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    // Quote every token so punctuation/FTS operators never trigger FTS5 syntax errors.
    let mut unique_terms = BTreeSet::new();
    let mut clauses = Vec::new();
    for tok in tokens {
        if tok.len() >= 2 && unique_terms.insert(tok.clone()) {
            let escaped = tok.replace('"', "\"\"");
            clauses.push(format!("\"{escaped}\""));
            if clauses.len() == FTS_MAX_QUERY_TERMS {
                break;
            }
        }
    }
    if clauses.is_empty() {
        return Ok(Vec::new());
    }
    let fts_query = clauses.join(" OR ");

    let mut stmt = conn.prepare(
        "SELECT e.id, bm25(fts_episodes) AS bm25_rank
         FROM fts_episodes
         JOIN episodic_memory e ON e.id = fts_episodes.episode_id
         WHERE fts_episodes MATCH ?1
           AND e.scope_key = ?2
           AND e.forgotten = 0
           AND e.invalidated = 0
           AND (e.tier != ?4
                OR (?5 AND (?6 IS NULL
                            OR json_extract(e.metadata_json, '$.session_id') IS NOT ?6)))
         ORDER BY bm25_rank ASC, e.id ASC
         LIMIT ?3",
    )?;
    let excluded_id = exclude_session
        .map(|session_id| u64_to_i64(session_id.as_u64(), "session_id"))
        .transpose()?;
    let rows = stmt.query_map(
        params![
            fts_query,
            scope_key,
            VOICE_MAX_RESULTS as i64,
            EXCHANGE_TIER,
            has_content_words,
            excluded_id
        ],
        |row| Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?)),
    )?;

    let mut hits = Vec::new();
    for (idx, row) in rows.enumerate() {
        let (episode_id, _bm25) = row?;
        // SQL ORDER BY bm25() ASC already placed best matches first; assign strictly
        // descending rank-derived scores so RRF preserves exact BM25 order.
        hits.push(VoiceHit {
            episode_id,
            voice: PolyphonicVoice::Fts,
            raw_score: 1.0 / ((idx + 1) as f64),
        });
    }
    Ok(hits)
}

/// Voice 2: Cosine similarity over episode `f32` embeddings (with deterministic local
/// hash-ngram embedder fallback when no external query embedding is passed).
pub fn vector_voice(
    conn: &Connection,
    scope_key: &str,
    query: &str,
    query_embedding: Option<&[f32]>,
    min_cosine: f64,
) -> Result<Vec<VoiceHit>, MnemopiError> {
    vector_voice_among(conn, scope_key, query, query_embedding, min_cosine, None)
}

/// [`vector_voice`] with only those retained exchanges whose IDs are in `exchange_ids`, a JSON
/// array. `None` allows all of them.
fn vector_voice_among(
    conn: &Connection,
    scope_key: &str,
    query: &str,
    query_embedding: Option<&[f32]>,
    min_cosine: f64,
    exchange_ids: Option<&str>,
) -> Result<Vec<VoiceHit>, MnemopiError> {
    let min_cosine = sanitize_finite_f64(min_cosine, 0.05, -1.0, 1.0);
    let q_vec = if let Some(external) = query_embedding {
        match normalize_vector(external) {
            Some(norm) => norm,
            None => return Ok(Vec::new()),
        }
    } else {
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }
        hash_ngram_embed(query, DEFAULT_EMBEDDING_DIM)
    };
    if q_vec.is_empty() {
        return Ok(Vec::new());
    }

    let mut stmt = conn.prepare(
        "SELECT id, scope_key, content, tier, importance, created_at_ms, last_accessed_ms,
                access_count, embedding_blob, binary_vec, forgotten, invalidated, placement,
                content_digest, blob_ref, metadata_json
         FROM episodic_memory
         WHERE scope_key = ?1 AND forgotten = 0 AND invalidated = 0
           AND (?2 IS NULL OR tier != ?3 OR id IN (SELECT value FROM json_each(?2)))",
    )?;
    let rows = stmt.query_map(
        params![scope_key, exchange_ids, EXCHANGE_TIER],
        map_episode_row,
    )?;

    let mut hits = Vec::new();
    for row in rows {
        let ep = row?;
        let cos = match cosine_similarity(&q_vec, &ep.embedding) {
            Some(similarity) => similarity,
            None if query_embedding.is_none() => {
                // Fallback: if an episode was stored with a different external embedding dimension
                // and caller did not supply a query embedding, project episode content into the
                // deterministic local hash-ngram space so vector recall remains consistent.
                let fallback_ep_vec = hash_ngram_embed(&ep.content, q_vec.len());
                match cosine_similarity(&q_vec, &fallback_ep_vec) {
                    Some(similarity) => similarity,
                    None => continue,
                }
            }
            None => continue,
        };
        if cos < min_cosine {
            continue;
        }
        hits.push(VoiceHit {
            episode_id: ep.id,
            voice: PolyphonicVoice::Vector,
            raw_score: f64::midpoint(cos, 1.0),
        });
    }
    hits.sort_by(|lhs, rhs| {
        rhs.raw_score
            .total_cmp(&lhs.raw_score)
            .then_with(|| lhs.episode_id.cmp(&rhs.episode_id))
    });
    hits.truncate(VOICE_MAX_RESULTS);
    Ok(hits)
}

fn query_seed_terms(query: &str) -> Vec<String> {
    let tokens = tokenize_words(query);
    let mut seeds = BTreeSet::new();
    for (i, tok) in tokens.iter().enumerate() {
        if tok.len() >= 2 && !is_stop_word(tok) {
            seeds.insert(tok.clone());
        }
        if let Some(next) = tokens.get(i + 1) {
            if !is_stop_word(tok) || !is_stop_word(next) {
                seeds.insert(format!("{tok} {next}"));
            }
        }
    }
    let full = canonical_text(query);
    if !full.is_empty() && full.len() <= 64 && !is_stop_word(&full) {
        seeds.insert(full);
    }
    seeds.into_iter().collect()
}

fn entity_matches_seed(entity: &str, seeds: &[String]) -> bool {
    let name = canonical_text(entity);
    if name.is_empty() {
        return false;
    }
    let name_tokens: BTreeSet<String> = tokenize_words(&name).into_iter().collect();
    seeds
        .iter()
        .any(|seed| name == *seed || name_tokens.contains(seed))
}

/// Voice 3: Bounded 2-hop entity triple graph traversal (`A -> B -> C`) over `triples`.
#[expect(
    clippy::cast_precision_loss,
    reason = "depth is at most GRAPH_VOICE_MAX_DEPTH (2)"
)]
pub fn graph_voice(
    conn: &Connection,
    scope_key: &str,
    query: &str,
) -> Result<Vec<VoiceHit>, MnemopiError> {
    let seeds = query_seed_terms(query);
    if seeds.is_empty() {
        return Ok(Vec::new());
    }

    let mut stmt = conn.prepare(
        "SELECT t.episode_id, t.subject, t.object, t.weight
         FROM triples t
         JOIN episodic_memory e ON e.id = t.episode_id
         WHERE t.scope_key = ?1
           AND e.scope_key = ?1
           AND e.forgotten = 0
           AND e.invalidated = 0",
    )?;
    let all_triples: Vec<(String, String, String, f64)> = stmt
        .query_map(params![scope_key], |row| {
            Ok((
                row.get::<_, String>(0)?,
                canonical_text(&row.get::<_, String>(1)?),
                canonical_text(&row.get::<_, String>(2)?),
                row.get::<_, f64>(3)?,
            ))
        })?
        .collect::<Result<Vec<_>, _>>()?;

    if all_triples.is_empty() {
        return Ok(Vec::new());
    }

    let mut best_scores: BTreeMap<String, f64> = BTreeMap::new();
    let mut visited_entities: BTreeSet<String> = BTreeSet::new();
    let mut frontier: BTreeSet<String> = BTreeSet::new();

    // Hop 1: direct triples whose subject or object matches any query seed term.
    for (ep_id, subj, obj, weight) in &all_triples {
        let subj_hit = entity_matches_seed(subj, &seeds);
        let obj_hit = entity_matches_seed(obj, &seeds);
        if subj_hit || obj_hit {
            let safe_weight = sanitize_finite_f64(*weight, 1.0, 0.1, 10.0);
            let score = 0.8 * safe_weight;
            best_scores
                .entry(ep_id.clone())
                .and_modify(|best| *best = best.max(score))
                .or_insert(score);
            if subj_hit {
                visited_entities.insert(subj.clone());
                if !obj.is_empty() && !visited_entities.contains(obj) {
                    frontier.insert(obj.clone());
                }
            }
            if obj_hit {
                visited_entities.insert(obj.clone());
                if !subj.is_empty() && !visited_entities.contains(subj) {
                    frontier.insert(subj.clone());
                }
            }
        }
    }

    // Subsequent hops up to GRAPH_VOICE_MAX_DEPTH (depth = 2 completes `A -> B -> C`).
    let mut current_frontier: Vec<String> = frontier
        .into_iter()
        .take(GRAPH_VOICE_MAX_FRONTIER)
        .collect();

    for depth in 2..=GRAPH_VOICE_MAX_DEPTH {
        if current_frontier.is_empty() || best_scores.len() >= VOICE_MAX_RESULTS {
            break;
        }
        let expanding: BTreeSet<String> = current_frontier.into_iter().collect();
        for ent in &expanding {
            visited_entities.insert(ent.clone());
        }
        let mut next_frontier: BTreeSet<String> = BTreeSet::new();

        for (ep_id, subj, obj, weight) in &all_triples {
            let from_subj = expanding.contains(subj);
            let from_obj = expanding.contains(obj);
            if !from_subj && !from_obj {
                continue;
            }
            let safe_weight = sanitize_finite_f64(*weight, 1.0, 0.1, 10.0);
            let score = (0.8 / (depth as f64)) * safe_weight;
            best_scores
                .entry(ep_id.clone())
                .and_modify(|best| *best = best.max(score))
                .or_insert(score);

            if from_subj
                && !visited_entities.contains(obj)
                && next_frontier.len() < GRAPH_VOICE_MAX_FRONTIER
            {
                next_frontier.insert(obj.clone());
            }
            if from_obj
                && !visited_entities.contains(subj)
                && next_frontier.len() < GRAPH_VOICE_MAX_FRONTIER
            {
                next_frontier.insert(subj.clone());
            }
        }
        current_frontier = next_frontier.into_iter().collect();
    }

    let mut hits: Vec<VoiceHit> = best_scores
        .into_iter()
        .map(|(episode_id, raw_score)| VoiceHit {
            episode_id,
            voice: PolyphonicVoice::Graph,
            raw_score,
        })
        .collect();
    hits.sort_by(|lhs, rhs| {
        rhs.raw_score
            .total_cmp(&lhs.raw_score)
            .then_with(|| lhs.episode_id.cmp(&rhs.episode_id))
    });
    hits.truncate(VOICE_MAX_RESULTS);
    Ok(hits)
}

/// Voice 4: Direct structured fact matching over `facts`.
pub fn fact_voice(
    conn: &Connection,
    scope_key: &str,
    query: &str,
) -> Result<Vec<VoiceHit>, MnemopiError> {
    let seeds = query_seed_terms(query);
    if seeds.is_empty() {
        return Ok(Vec::new());
    }

    let mut stmt = conn.prepare(
        "SELECT f.episode_id, f.subject, f.predicate, f.object, f.confidence
         FROM facts f
         JOIN episodic_memory e ON e.id = f.episode_id
         WHERE f.scope_key = ?1
           AND e.scope_key = ?1
           AND e.forgotten = 0
           AND e.invalidated = 0",
    )?;
    let rows = stmt.query_map(params![scope_key], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, f64>(4)?,
        ))
    })?;

    let mut by_episode: BTreeMap<String, f64> = BTreeMap::new();
    for row in rows {
        let (ep_id, subj, pred, obj, confidence) = row?;
        let mut matched_fields = 0_u32;
        if entity_matches_seed(&subj, &seeds) {
            matched_fields += 2;
        }
        if entity_matches_seed(&obj, &seeds) {
            matched_fields += 2;
        }
        if entity_matches_seed(&pred, &seeds) {
            matched_fields += 1;
        }
        if matched_fields == 0 {
            continue;
        }
        let safe_conf = sanitize_finite_f64(confidence, 0.8, 0.1, 1.0);
        let score = safe_conf * f64::from(matched_fields);
        by_episode
            .entry(ep_id)
            .and_modify(|best| *best = best.max(score))
            .or_insert(score);
    }

    let mut hits: Vec<VoiceHit> = by_episode
        .into_iter()
        .map(|(episode_id, raw_score)| VoiceHit {
            episode_id,
            voice: PolyphonicVoice::Fact,
            raw_score,
        })
        .collect();
    hits.sort_by(|lhs, rhs| {
        rhs.raw_score
            .total_cmp(&lhs.raw_score)
            .then_with(|| lhs.episode_id.cmp(&rhs.episode_id))
    });
    hits.truncate(VOICE_MAX_RESULTS);
    Ok(hits)
}

/// Voice 5: Exponential recency decay weighted by episode importance
/// (`exp(-age_days / decay_days) * importance`, matching `polyphonic-recall.ts`).
pub fn temporal_voice(
    conn: &Connection,
    scope_key: &str,
    now_ms: u64,
    decay_days: f64,
) -> Result<Vec<VoiceHit>, MnemopiError> {
    temporal_voice_among(conn, scope_key, now_ms, decay_days, None)
}

/// [`temporal_voice`] with only those retained exchanges whose IDs are in `exchange_ids`, a JSON
/// array. `None` allows all of them.
#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "VOICE_MAX_RESULTS is 64, and the age in milliseconds only feeds an approximate decay weight"
)]
fn temporal_voice_among(
    conn: &Connection,
    scope_key: &str,
    now_ms: u64,
    decay_days: f64,
    exchange_ids: Option<&str>,
) -> Result<Vec<VoiceHit>, MnemopiError> {
    let tau = if decay_days.is_finite() && decay_days > 0.0 {
        decay_days
    } else {
        DEFAULT_TEMPORAL_DECAY_DAYS
    };
    let mut stmt = conn.prepare(
        "SELECT id, created_at_ms, importance
         FROM episodic_memory
         WHERE scope_key = ?1 AND forgotten = 0 AND invalidated = 0
           AND (?3 IS NULL OR tier != ?4 OR id IN (SELECT value FROM json_each(?3)))
         ORDER BY created_at_ms DESC, id ASC
         LIMIT ?2",
    )?;
    let rows = stmt.query_map(
        params![
            scope_key,
            VOICE_MAX_RESULTS as i64,
            exchange_ids,
            EXCHANGE_TIER
        ],
        |row| {
            Ok((
                row.get::<_, String>(0)?,
                u64::try_from(row.get::<_, i64>(1)?).unwrap_or(0),
                row.get::<_, f64>(2)?,
            ))
        },
    )?;

    let mut hits = Vec::new();
    for row in rows {
        let (episode_id, created_at_ms, importance) = row?;
        let age_ms = now_ms.saturating_sub(created_at_ms);
        let age_days = (age_ms as f64) / 86_400_000.0;
        let safe_importance = sanitize_finite_f64(importance, 0.5, 0.05, 1.0);
        let score = (-age_days / tau).exp() * safe_importance;
        hits.push(VoiceHit {
            episode_id,
            voice: PolyphonicVoice::Temporal,
            raw_score: score,
        });
    }
    hits.sort_by(|lhs, rhs| {
        rhs.raw_score
            .total_cmp(&lhs.raw_score)
            .then_with(|| lhs.episode_id.cmp(&rhs.episode_id))
    });
    Ok(hits)
}
