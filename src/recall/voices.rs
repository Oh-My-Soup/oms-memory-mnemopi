//! The five searches of a recall. Each one returns the episodes that it finds, best first.

use std::collections::{BTreeMap, BTreeSet};

use oms_contracts::SessionId;
use rusqlite::{Connection, params};

use super::{
    DEFAULT_TEMPORAL_DECAY_DAYS, GRAPH_VOICE_MAX_DEPTH, GRAPH_VOICE_MAX_FRONTIER, PolyphonicVoice,
    VOICE_MAX_RESULTS, VoiceHit,
};
use crate::db::{
    DEFAULT_EMBEDDING_DIM, EXCHANGE_TIER, MnemopiError, canonical_text, cosine_similarity,
    hash_ngram_embed, map_episode_row, normalize_vector, sanitize_finite_f64, tokenize_words,
    u64_to_i64,
};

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
pub(super) fn fts_voice_excluding(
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
pub(super) fn vector_voice_among(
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
pub(super) fn temporal_voice_among(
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
