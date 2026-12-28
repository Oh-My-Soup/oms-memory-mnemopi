//! The five searches of a recall. Each one returns the episodes that it finds, best first.

use std::collections::{BTreeMap, BTreeSet};

use oms_contracts::SessionId;
use rusqlite::{Connection, named_params, params};

use super::{
    DEFAULT_TEMPORAL_DECAY_DAYS, GRAPH_VOICE_MAX_DEPTH, GRAPH_VOICE_MAX_FRONTIER, PolyphonicVoice,
    RecallFilter, VOICE_MAX_RESULTS, VoiceHit,
};
use crate::db::{
    DEFAULT_EMBEDDING_DIM, EXCHANGE_TIER, EmbeddingFingerprint, MnemopiError, canonical_text,
    cosine_similarity, decode_f32_blob, hash_ngram_embed, normalize_vector, sanitize_finite_f64,
    tokenize_words, u64_to_i64,
};

/// Single SQL predicate clause for [`RecallFilter`] shared across all five voices (`CS-85`).
///
/// Every query using this clause MUST alias `episodic_memory` as `e` and bind
/// `:min_importance`, `:min_created_at_ms`, and `:tags_json`.
macro_rules! sql_episode_filter_clause {
    () => {
        "
           AND (:min_importance IS NULL OR e.importance >= :min_importance)
           AND (:min_created_at_ms IS NULL OR e.created_at_ms >= :min_created_at_ms)
           AND (:tags_json IS NULL OR (
                json_valid(e.metadata_json)
                AND json_type(e.metadata_json, '$.tags') = 'array'
                AND EXISTS (
                    SELECT 1
                    FROM json_each(e.metadata_json, '$.tags') jt
                    WHERE jt.type = 'text'
                      AND lower(trim(CAST(jt.value AS TEXT))) IN (SELECT value FROM json_each(:tags_json))
                )
           ))"
    };
}

/// Pre-serialized SQL parameters for [`RecallFilter`] pushed into every voice query before
/// `VOICE_MAX_RESULTS` truncation and MMR selection.
#[derive(Debug, Clone, Default)]
pub(super) struct SqlRecallFilter {
    min_importance: Option<f64>,
    min_created_at_ms: Option<i64>,
    tags_json: Option<String>,
}

impl SqlRecallFilter {
    pub(super) fn from_filter(filter: &RecallFilter) -> Result<Self, MnemopiError> {
        let min_created_at_ms = filter
            .min_created_at_ms
            .map(|ts| u64_to_i64(ts, "min_created_at_ms"))
            .transpose()?;
        let tags_json = if filter.tags.is_empty() {
            None
        } else {
            Some(serde_json::to_string(&filter.tags)?)
        };
        Ok(Self {
            min_importance: filter.min_importance,
            min_created_at_ms,
            tags_json,
        })
    }

    const fn is_empty(&self) -> bool {
        self.min_importance.is_none()
            && self.min_created_at_ms.is_none()
            && self.tags_json.is_none()
    }
}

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

/// Build a safe quoted FTS5 `OR` query string from raw user text, returning `(fts_query, has_content_words)`.
fn build_safe_fts_query(query: &str) -> Option<(String, bool)> {
    let mut tokens = tokenize_words(query);
    let has_content_words = tokens
        .iter()
        .any(|tok| tok.len() >= 2 && !is_stop_word(tok));
    if has_content_words {
        tokens.retain(|tok| !is_stop_word(tok));
    }
    if tokens.is_empty() {
        return None;
    }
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
        None
    } else {
        Some((clauses.join(" OR "), has_content_words))
    }
}

/// Query raw SQLite FTS5 `bm25(fts_episodes)` scores (lower/more-negative = better match)
/// for active episodes in `scope_key`, used by the hybrid dense+lexical reranker.
pub(super) fn fts_bm25_scores(
    conn: &Connection,
    scope_key: &str,
    query: &str,
    include_exchanges: bool,
    exclude_session: Option<SessionId>,
    limit: usize,
) -> Result<BTreeMap<String, f64>, MnemopiError> {
    let Some((fts_query, has_content_words)) = build_safe_fts_query(query) else {
        return Ok(BTreeMap::new());
    };
    let cap = i64::try_from(limit.max(1)).unwrap_or(i64::MAX);
    let excluded_id = exclude_session
        .map(|session_id| u64_to_i64(session_id.as_u64(), "session_id"))
        .transpose()?;
    let mut stmt = conn.prepare(
        "SELECT e.id, bm25(fts_episodes) AS bm25_rank
         FROM fts_episodes
         JOIN episodic_memory e ON e.id = fts_episodes.episode_id
         WHERE fts_episodes MATCH ?1
           AND e.scope_key = ?2
           AND e.forgotten = 0
           AND e.invalidated = 0
           AND (e.tier != ?3
                OR (?4 AND (?5 IS NULL
                            OR json_extract(e.metadata_json, '$.session_id') IS NOT ?5)))
         ORDER BY bm25_rank ASC, e.id ASC
         LIMIT ?6",
    )?;
    let rows = stmt.query_map(
        params![
            fts_query,
            scope_key,
            EXCHANGE_TIER,
            include_exchanges && has_content_words,
            excluded_id,
            cap
        ],
        |row| Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?)),
    )?;
    let mut scores = BTreeMap::new();
    for row in rows {
        let (episode_id, raw_bm25) = row?;
        if raw_bm25.is_finite() {
            scores.insert(episode_id, raw_bm25);
        }
    }
    Ok(scores)
}

/// Voice 1: SQLite FTS5 BM25 retrieval over `fts_episodes`.
pub fn fts_voice(
    conn: &Connection,
    scope_key: &str,
    query: &str,
) -> Result<Vec<VoiceHit>, MnemopiError> {
    let mut hits = fts_voice_filtered(
        conn,
        scope_key,
        query,
        None,
        true,
        &SqlRecallFilter::default(),
    )?
    .hits;
    hits.truncate(VOICE_MAX_RESULTS);
    Ok(hits)
}

/// Full-text matches of a recall.
#[derive(Default)]
pub(super) struct FtsMatches {
    /// Best first, at most [`VOICE_MAX_RESULTS`] retained exchanges and as many other memories.
    pub(super) hits: Vec<VoiceHit>,
    /// IDs of the retained exchanges in `hits`.
    pub(super) exchange_ids: Vec<String>,
}

/// [`fts_voice`] with session exclusion, exchange filtering, and pre-selection [`SqlRecallFilter`].
#[expect(
    clippy::cast_precision_loss,
    reason = "a rank is at most twice VOICE_MAX_RESULTS, which is 64"
)]
pub(super) fn fts_voice_filtered(
    conn: &Connection,
    scope_key: &str,
    query: &str,
    exclude_session: Option<SessionId>,
    include_exchanges: bool,
    filter: &SqlRecallFilter,
) -> Result<FtsMatches, MnemopiError> {
    let Some((fts_query, has_content_words)) = build_safe_fts_query(query) else {
        return Ok(FtsMatches::default());
    };

    let mut stmt = conn.prepare(concat!(
        "SELECT e.id, e.tier = :exchange_tier, bm25(fts_episodes) AS bm25_rank
         FROM fts_episodes
         JOIN episodic_memory e ON e.id = fts_episodes.episode_id
         WHERE fts_episodes MATCH :fts_query
           AND e.scope_key = :scope_key
           AND e.forgotten = 0
           AND e.invalidated = 0
           AND (e.tier != :exchange_tier
                OR (:allow_exchanges AND (:excluded_session IS NULL
                            OR json_extract(e.metadata_json, '$.session_id') IS NOT :excluded_session)))",
        sql_episode_filter_clause!(),
        "
         ORDER BY bm25_rank ASC, e.id ASC"
    ))?;
    let excluded_id = exclude_session
        .map(|session_id| u64_to_i64(session_id.as_u64(), "session_id"))
        .transpose()?;
    let allow_exchanges = include_exchanges && has_content_words;
    let rows = stmt.query_map(
        named_params! {
            ":fts_query": fts_query,
            ":scope_key": scope_key,
            ":exchange_tier": EXCHANGE_TIER,
            ":allow_exchanges": allow_exchanges,
            ":excluded_session": excluded_id,
            ":min_importance": filter.min_importance,
            ":min_created_at_ms": filter.min_created_at_ms,
            ":tags_json": filter.tags_json,
        },
        |row| Ok((row.get::<_, String>(0)?, row.get::<_, bool>(1)?)),
    )?;

    let mut hits = Vec::new();
    let mut exchange_ids = Vec::new();
    for row in rows {
        let (episode_id, is_exchange) = row?;
        let other_count = hits.len() - exchange_ids.len();
        if is_exchange {
            if exchange_ids.len() == VOICE_MAX_RESULTS {
                continue;
            }
            exchange_ids.push(episode_id.clone());
        } else if other_count == VOICE_MAX_RESULTS {
            continue;
        }
        // SQL ORDER BY bm25() ASC already placed best matches first; assign strictly
        // descending rank-derived scores so RRF preserves exact BM25 order.
        hits.push(VoiceHit {
            episode_id,
            voice: PolyphonicVoice::Fts,
            raw_score: 1.0 / ((hits.len() + 1) as f64),
        });
    }
    Ok(FtsMatches { hits, exchange_ids })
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
    vector_voice_filtered(
        conn,
        scope_key,
        query,
        query_embedding,
        min_cosine,
        None,
        &SqlRecallFilter::default(),
    )
}

/// [`vector_voice`] with exchange filtering and pre-selection [`SqlRecallFilter`].
pub(super) fn vector_voice_filtered(
    conn: &Connection,
    scope_key: &str,
    query: &str,
    query_embedding: Option<&[f32]>,
    min_cosine: f64,
    exchange_ids: Option<&[String]>,
    filter: &SqlRecallFilter,
) -> Result<Vec<VoiceHit>, MnemopiError> {
    let max_results = VOICE_MAX_RESULTS + exchange_ids.map_or(0, <[String]>::len);
    let exchange_ids = exchange_ids.map(serde_json::to_string).transpose()?;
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

    let hash_fingerprint = query_embedding
        .is_none()
        .then(|| EmbeddingFingerprint::hash_ngram(q_vec.len()));
    let mut stmt = conn.prepare(concat!(
        "SELECT e.id, e.content, e.embedding_blob, e.embedding_fingerprint
         FROM episodic_memory e
         WHERE e.scope_key = :scope_key AND e.forgotten = 0 AND e.invalidated = 0
           AND (:exchange_ids IS NULL OR e.tier != :exchange_tier
                OR e.id IN (SELECT value FROM json_each(:exchange_ids)))",
        sql_episode_filter_clause!()
    ))?;
    let mut rows = stmt.query(named_params! {
        ":scope_key": scope_key,
        ":exchange_ids": exchange_ids,
        ":exchange_tier": EXCHANGE_TIER,
        ":min_importance": filter.min_importance,
        ":min_created_at_ms": filter.min_created_at_ms,
        ":tags_json": filter.tags_json,
    })?;

    let mut hits = Vec::new();
    while let Some(row) = rows.next()? {
        // Equal vector lengths do not imply a shared model. A default query can
        // always project the text locally, including during a partial rebuild.
        let stored_fp: String = row.get(3)?;
        let compatible = hash_fingerprint
            .as_ref()
            .is_none_or(|fp| fp.fingerprint_sha256 == stored_fp);
        let stored_cosine = if compatible {
            let blob: Vec<u8> = row.get(2)?;
            cosine_similarity(&q_vec, &decode_f32_blob(&blob))
        } else {
            None
        };
        let cos = if let Some(score) = stored_cosine {
            score
        } else if hash_fingerprint.is_some() {
            let content: String = row.get(1)?;
            let projected = hash_ngram_embed(&content, q_vec.len());
            let Some(score) = cosine_similarity(&q_vec, &projected) else {
                continue;
            };
            score
        } else {
            continue;
        };
        if cos < min_cosine {
            continue;
        }
        hits.push(VoiceHit {
            episode_id: row.get(0)?,
            voice: PolyphonicVoice::Vector,
            raw_score: f64::midpoint(cos, 1.0),
        });
    }
    hits.sort_by(|lhs, rhs| {
        rhs.raw_score
            .total_cmp(&lhs.raw_score)
            .then_with(|| lhs.episode_id.cmp(&rhs.episode_id))
    });
    hits.truncate(max_results);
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
pub fn graph_voice(
    conn: &Connection,
    scope_key: &str,
    query: &str,
) -> Result<Vec<VoiceHit>, MnemopiError> {
    graph_voice_filtered(conn, scope_key, query, true, &SqlRecallFilter::default())
}

#[expect(
    clippy::cast_precision_loss,
    reason = "depth is at most GRAPH_VOICE_MAX_DEPTH (2)"
)]
pub(super) fn graph_voice_filtered(
    conn: &Connection,
    scope_key: &str,
    query: &str,
    include_exchanges: bool,
    filter: &SqlRecallFilter,
) -> Result<Vec<VoiceHit>, MnemopiError> {
    let seeds = query_seed_terms(query);
    if seeds.is_empty() {
        return Ok(Vec::new());
    }

    // Traverse all active triples in the scope so intermediate bridge memories that do not
    // themselves match `filter` can still connect query seeds to matching episodes; apply
    // `filter` only to the candidate episodes returned by the voice before `VOICE_MAX_RESULTS`.
    let mut stmt = conn.prepare(
        "SELECT t.episode_id, t.subject, t.object, t.weight
         FROM triples t
         JOIN episodic_memory e ON e.id = t.episode_id
         WHERE t.scope_key = :scope_key
           AND e.scope_key = :scope_key
           AND e.forgotten = 0
           AND e.invalidated = 0
           AND (:include_exchanges OR e.tier != :exchange_tier)",
    )?;
    let all_triples: Vec<(String, String, String, f64)> = stmt
        .query_map(
            named_params! {
                ":scope_key": scope_key,
                ":include_exchanges": include_exchanges,
                ":exchange_tier": EXCHANGE_TIER,
            },
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    canonical_text(&row.get::<_, String>(1)?),
                    canonical_text(&row.get::<_, String>(2)?),
                    row.get::<_, f64>(3)?,
                ))
            },
        )?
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
        if current_frontier.is_empty() {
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

    if !filter.is_empty() && !best_scores.is_empty() {
        let candidate_ids: Vec<&str> = best_scores.keys().map(String::as_str).collect();
        let candidate_ids_json = serde_json::to_string(&candidate_ids)?;
        let mut filter_stmt = conn.prepare(concat!(
            "SELECT e.id
             FROM episodic_memory e
             WHERE e.scope_key = :scope_key
               AND e.id IN (SELECT value FROM json_each(:candidate_ids))",
            sql_episode_filter_clause!()
        ))?;
        let allowed_ids: BTreeSet<String> = filter_stmt
            .query_map(
                named_params! {
                    ":scope_key": scope_key,
                    ":candidate_ids": candidate_ids_json,
                    ":min_importance": filter.min_importance,
                    ":min_created_at_ms": filter.min_created_at_ms,
                    ":tags_json": filter.tags_json,
                },
                |row| row.get::<_, String>(0),
            )?
            .collect::<Result<BTreeSet<_>, _>>()?;
        best_scores.retain(|ep_id, _| allowed_ids.contains(ep_id));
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
    fact_voice_filtered(conn, scope_key, query, true, &SqlRecallFilter::default())
}

pub(super) fn fact_voice_filtered(
    conn: &Connection,
    scope_key: &str,
    query: &str,
    include_exchanges: bool,
    filter: &SqlRecallFilter,
) -> Result<Vec<VoiceHit>, MnemopiError> {
    let seeds = query_seed_terms(query);
    if seeds.is_empty() {
        return Ok(Vec::new());
    }

    let mut stmt = conn.prepare(concat!(
        "SELECT f.episode_id, f.subject, f.predicate, f.object, f.confidence
         FROM facts f
         JOIN episodic_memory e ON e.id = f.episode_id
         WHERE f.scope_key = :scope_key
           AND e.scope_key = :scope_key
           AND e.forgotten = 0
           AND e.invalidated = 0
           AND (:include_exchanges OR e.tier != :exchange_tier)",
        sql_episode_filter_clause!()
    ))?;
    let rows = stmt.query_map(
        named_params! {
            ":scope_key": scope_key,
            ":include_exchanges": include_exchanges,
            ":exchange_tier": EXCHANGE_TIER,
            ":min_importance": filter.min_importance,
            ":min_created_at_ms": filter.min_created_at_ms,
            ":tags_json": filter.tags_json,
        },
        |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, f64>(4)?,
            ))
        },
    )?;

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
    temporal_voice_filtered(
        conn,
        scope_key,
        now_ms,
        decay_days,
        None,
        &SqlRecallFilter::default(),
    )
}

/// [`temporal_voice`] with exchange filtering and pre-selection [`SqlRecallFilter`].
#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "the limit is at most twice VOICE_MAX_RESULTS, and the age in milliseconds only feeds an approximate decay weight"
)]
pub(super) fn temporal_voice_filtered(
    conn: &Connection,
    scope_key: &str,
    now_ms: u64,
    decay_days: f64,
    exchange_ids: Option<&[String]>,
    filter: &SqlRecallFilter,
) -> Result<Vec<VoiceHit>, MnemopiError> {
    let max_results = VOICE_MAX_RESULTS + exchange_ids.map_or(0, <[String]>::len);
    let exchange_ids = exchange_ids.map(serde_json::to_string).transpose()?;
    let tau = if decay_days.is_finite() && decay_days > 0.0 {
        decay_days
    } else {
        DEFAULT_TEMPORAL_DECAY_DAYS
    };
    let mut stmt = conn.prepare(concat!(
        "SELECT e.id, e.created_at_ms, e.importance
         FROM episodic_memory e
         WHERE e.scope_key = :scope_key AND e.forgotten = 0 AND e.invalidated = 0
           AND (:exchange_ids IS NULL OR e.tier != :exchange_tier
                OR e.id IN (SELECT value FROM json_each(:exchange_ids)))",
        sql_episode_filter_clause!(),
        "
         ORDER BY e.created_at_ms DESC, e.id ASC
         LIMIT :limit"
    ))?;
    let rows = stmt.query_map(
        named_params! {
            ":scope_key": scope_key,
            ":limit": max_results as i64,
            ":exchange_ids": exchange_ids,
            ":exchange_tier": EXCHANGE_TIER,
            ":min_importance": filter.min_importance,
            ":min_created_at_ms": filter.min_created_at_ms,
            ":tags_json": filter.tags_json,
        },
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
