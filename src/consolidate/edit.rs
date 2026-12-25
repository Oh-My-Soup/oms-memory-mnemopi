//! Transactional episode edit helpers (`update_episode_tx`, `forget_episode_tx`,
//! `invalidate_episode_tx`) and derived relation/belief reindexing shared by
//! [`super::edit_memory`] and [`crate::tools::MemoryEditTool`] (`CS-85`).

use std::{
    collections::{BTreeMap, BTreeSet},
    slice,
};

use oms_contracts::{BlobRef, ContentDigest};
use rusqlite::{Transaction, params};

use super::{
    BeliefRecordCtx, ExtractedRelation, MAX_EXTRACTED_RELATIONS, extract_relations_from_text,
    insert_relation_fact_and_triple_tx, is_functional_belief_predicate,
    record_extracted_beliefs_tx,
};
use crate::{
    beliefs::{BeliefAuthority, BeliefLedger},
    db::{
        DEFAULT_EMBEDDING_DIM, EmbeddingFingerprint, Episode, MnemopiError, canonical_text,
        encode_binary_sign_vector, encode_f32_blob, hash_ngram_embed, insert_fact_conn,
        insert_triple_conn, normalize_vector, sanitize_finite_f64, u64_to_i64,
    },
};

/// Parameters for [`update_episode_tx`].
pub(crate) struct EpisodeUpdate<'a> {
    pub(crate) new_content: &'a str,
    pub(crate) new_importance: f64,
    pub(crate) new_embedding: Option<&'a [f32]>,
    pub(crate) new_metadata: &'a serde_json::Value,
    pub(crate) recalled_text: Option<&'a str>,
    pub(crate) now_ms: u64,
}

/// Remove all derived index entries (`fts_episodes`, `facts`, `triples`) for `episode_id`.
pub(crate) fn purge_episode_derived_indexes_tx(
    tx: &Transaction<'_>,
    episode_id: &str,
) -> Result<(), MnemopiError> {
    tx.execute(
        "DELETE FROM fts_episodes WHERE episode_id = ?1",
        params![episode_id],
    )?;
    tx.execute(
        "DELETE FROM facts WHERE episode_id = ?1",
        params![episode_id],
    )?;
    tx.execute(
        "DELETE FROM triples WHERE episode_id = ?1",
        params![episode_id],
    )?;
    Ok(())
}

/// Synchronize derived `facts`, `triples`, and `belief_ledger` rows for `episode_id` after its
/// content changes.
///
/// Detaches `episode_id` from beliefs derived from the overwritten content, preserves any explicit
/// active belief anchored by `metadata["belief_claim_key"]` unless the updated text itself
/// asserts a replacement relation for that claim slot, re-extracts relations from `new_content`
/// (capped at [`MAX_EXTRACTED_RELATIONS`]), and records functional beliefs derived from the new
/// text so subsequent consolidations never falsely contradict stale stances.
fn reindex_episode_relations_tx(
    tx: &Transaction<'_>,
    scope_key: &str,
    episode_id: &str,
    new_content: &str,
    metadata: &serde_json::Value,
    timestamp_ms: u64,
) -> Result<(), MnemopiError> {
    let extracted: Vec<ExtractedRelation> = extract_relations_from_text(new_content)
        .into_iter()
        .take(MAX_EXTRACTED_RELATIONS)
        .collect();
    let extracted_functional_claims: BTreeSet<String> = extracted
        .iter()
        .filter(|rel| is_functional_belief_predicate(&rel.predicate))
        .map(|rel| format!("{}:{}", canonical_text(&rel.subject), rel.predicate))
        .collect();

    let explicit_claim_key = metadata
        .get("belief_claim_key")
        .and_then(serde_json::Value::as_str)
        .map(canonical_text)
        .filter(|key| !key.is_empty() && !extracted_functional_claims.contains(key));

    let mut preserved_beliefs: Vec<(String, String, String, f64, f64)> = Vec::new();
    if let Some(claim_key) = &explicit_claim_key {
        let active_stances: BTreeSet<String> = {
            let mut stmt = tx.prepare(
                "SELECT stance
                 FROM belief_ledger
                 WHERE scope_key = ?1
                   AND claim_key = ?2
                   AND lower(status) = 'active'
                   AND (
                       episode_id = ?3
                       OR (
                           supporting_episodes_json != '[]'
                           AND json_valid(supporting_episodes_json)
                           AND json_type(supporting_episodes_json) = 'array'
                           AND EXISTS (
                               SELECT 1
                               FROM json_each(supporting_episodes_json)
                               WHERE value = ?3
                           )
                       )
                   )",
            )?;
            let rows = stmt.query_map(params![scope_key, claim_key, episode_id], |row| {
                row.get::<_, String>(0)
            })?;
            let mut stances = BTreeSet::new();
            for row in rows {
                stances.insert(canonical_text(&row?));
            }
            stances
        };

        if !active_stances.is_empty() {
            let existing_facts: Vec<(String, String, String, f64)> = {
                let mut stmt = tx.prepare(
                    "SELECT subject, predicate, object, confidence
                     FROM facts
                     WHERE episode_id = ?1
                     ORDER BY id ASC",
                )?;
                let rows = stmt.query_map(params![episode_id], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, f64>(3)?,
                    ))
                })?;
                rows.collect::<Result<Vec<_>, _>>()?
            };

            let triple_weights: BTreeMap<(String, String, String), f64> = {
                let mut stmt = tx.prepare(
                    "SELECT subject, predicate, object, weight
                     FROM triples
                     WHERE episode_id = ?1
                     ORDER BY id ASC",
                )?;
                let rows = stmt.query_map(params![episode_id], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, f64>(3)?,
                    ))
                })?;
                let mut weights = BTreeMap::new();
                for row in rows {
                    let (subj, pred, obj, weight) = row?;
                    weights
                        .entry((
                            canonical_text(&subj),
                            canonical_text(&pred),
                            canonical_text(&obj),
                        ))
                        .or_insert(weight);
                }
                weights
            };

            let mut seen_keys = BTreeSet::new();
            for (subj, pred, obj, confidence) in existing_facts {
                let subj_key = canonical_text(&subj);
                let pred_key = canonical_text(&pred);
                let obj_key = canonical_text(&obj);
                let fact_claim = format!("{subj_key}:{pred_key}");
                if fact_claim == *claim_key && active_stances.contains(&obj_key) {
                    let key = (subj_key, pred_key, obj_key);
                    if seen_keys.insert(key.clone()) {
                        let weight = triple_weights.get(&key).copied().unwrap_or(1.0);
                        preserved_beliefs.push((subj, pred, obj, confidence, weight));
                    }
                }
            }
        }
    }

    // Detach stale derived beliefs from the old text before re-indexing new relations.
    BeliefLedger::remove_episode_except_claim_tx(
        tx,
        scope_key,
        episode_id,
        explicit_claim_key.as_deref(),
    )?;

    tx.execute(
        "DELETE FROM facts WHERE episode_id = ?1",
        params![episode_id],
    )?;
    tx.execute(
        "DELETE FROM triples WHERE episode_id = ?1",
        params![episode_id],
    )?;

    let mut inserted_keys = BTreeSet::new();
    for (subj, pred, obj, confidence, weight) in preserved_beliefs {
        inserted_keys.insert((
            canonical_text(&subj),
            canonical_text(&pred),
            canonical_text(&obj),
        ));
        insert_fact_conn(
            tx,
            scope_key,
            episode_id,
            &subj,
            &pred,
            &obj,
            confidence,
            timestamp_ms,
        )?;
        insert_triple_conn(
            tx,
            scope_key,
            episode_id,
            &subj,
            &pred,
            &obj,
            weight,
            timestamp_ms,
        )?;
    }

    for rel in &extracted {
        let key = (
            canonical_text(&rel.subject),
            canonical_text(&rel.predicate),
            canonical_text(&rel.object),
        );
        if !inserted_keys.insert(key) {
            continue;
        }
        insert_relation_fact_and_triple_tx(tx, scope_key, episode_id, rel, timestamp_ms)?;
    }

    let derived_authority =
        if metadata.get("source").and_then(serde_json::Value::as_str) == Some("memory_retain") {
            BeliefAuthority::Inferred
        } else {
            BeliefAuthority::User
        };
    let belief_ctx = BeliefRecordCtx {
        scope_key,
        episode_id,
        content: new_content,
        authority: derived_authority,
        timestamp_ms,
        skip_claim_key: explicit_claim_key.as_deref(),
    };
    let _ = record_extracted_beliefs_tx(tx, &belief_ctx, &extracted)?;

    Ok(())
}

/// Update an active episode's content, importance, embedding, blob, FTS5 row, derived
/// relations, and derived beliefs inside an open transaction (`CS-85`).
pub(crate) fn update_episode_tx(
    tx: &Transaction<'_>,
    existing: &Episode,
    update: &EpisodeUpdate<'_>,
) -> Result<(), MnemopiError> {
    if existing.forgotten || existing.invalidated {
        return Err(MnemopiError::InvalidArgument(format!(
            "cannot update forgotten or invalidated episode `{}`",
            existing.id
        )));
    }
    if update.new_content.trim().is_empty() {
        return Err(MnemopiError::InvalidArgument(
            "updated episode content must not be empty".to_owned(),
        ));
    }

    let content_changed = update.new_content != existing.content;
    let (emb, fp) = match update.new_embedding {
        Some(vector) => match normalize_vector(vector) {
            Some(normalized) => {
                let fp = EmbeddingFingerprint::external(normalized.len());
                (normalized, fp)
            }
            None => (
                hash_ngram_embed(update.new_content, DEFAULT_EMBEDDING_DIM),
                EmbeddingFingerprint::hash_ngram(DEFAULT_EMBEDDING_DIM),
            ),
        },
        None => (
            hash_ngram_embed(update.new_content, DEFAULT_EMBEDDING_DIM),
            EmbeddingFingerprint::hash_ngram(DEFAULT_EMBEDDING_DIM),
        ),
    };
    let emb_blob = encode_f32_blob(&emb);
    let bin_vec = encode_binary_sign_vector(&emb);
    let emb_dim_i64 = i64::try_from(fp.dimensions).unwrap_or(0);
    let new_content_digest = ContentDigest::sha256_of(update.new_content.as_bytes());
    let blob_bytes = update
        .recalled_text
        .unwrap_or(update.new_content)
        .as_bytes();
    let new_blob_digest = ContentDigest::sha256_of(blob_bytes);
    let new_blob_ref = BlobRef::from_sha256_digest(&new_blob_digest);
    let now_i64 = u64_to_i64(update.now_ms, "last_accessed_ms")?;
    let safe_importance = sanitize_finite_f64(update.new_importance, existing.importance, 0.0, 1.0);
    let meta_json = serde_json::to_string(update.new_metadata)?;

    tx.execute(
        "INSERT OR IGNORE INTO contribution_blobs (scope_key, blob_ref, sha256_hex, bytes)
         VALUES (?1, ?2, ?3, ?4)",
        params![
            existing.scope_key,
            new_blob_ref.as_str(),
            new_blob_digest.as_hex(),
            blob_bytes,
        ],
    )?;
    tx.execute(
        "UPDATE episodic_memory
         SET content = ?1, importance = ?2, embedding_blob = ?3, binary_vec = ?4,
             content_digest = ?5, blob_ref = ?6, last_accessed_ms = ?7, metadata_json = ?8,
             embedding_provider = ?9, embedding_model = ?10,
             embedding_dim = ?11, embedding_fingerprint = ?12
         WHERE id = ?13",
        params![
            update.new_content,
            safe_importance,
            emb_blob,
            bin_vec,
            new_content_digest.as_hex(),
            new_blob_ref.as_str(),
            now_i64,
            meta_json,
            fp.provider_id,
            fp.model_id,
            emb_dim_i64,
            fp.fingerprint_sha256,
            existing.id,
        ],
    )?;
    // No deletion would find the old text later, because nothing refers to it any more.
    tx.execute(
        "DELETE FROM contribution_blobs
         WHERE scope_key = ?1 AND blob_ref = ?2
           AND blob_ref NOT IN (SELECT blob_ref FROM episodic_memory WHERE scope_key = ?1)",
        params![existing.scope_key, existing.blob_ref.as_str()],
    )?;
    tx.execute(
        "DELETE FROM fts_episodes WHERE episode_id = ?1",
        params![existing.id],
    )?;
    tx.execute(
        "INSERT INTO fts_episodes (episode_id, content) VALUES (?1, ?2)",
        params![existing.id, update.new_content],
    )?;
    if content_changed {
        reindex_episode_relations_tx(
            tx,
            &existing.scope_key,
            &existing.id,
            update.new_content,
            update.new_metadata,
            update.now_ms,
        )?;
    }
    Ok(())
}

/// Permanently hide an episode (`forgotten = 1`), persist updated metadata, purge its FTS5/fact/
/// triple rows, and detach its supporting beliefs inside an open transaction (`CS-85`).
pub(crate) fn forget_episode_tx(
    tx: &Transaction<'_>,
    existing: &Episode,
    new_metadata: &serde_json::Value,
) -> Result<(), MnemopiError> {
    let meta_json = serde_json::to_string(new_metadata)?;
    tx.execute(
        "UPDATE episodic_memory SET forgotten = 1, metadata_json = ?1 WHERE id = ?2",
        params![meta_json, existing.id],
    )?;
    purge_episode_derived_indexes_tx(tx, &existing.id)?;
    BeliefLedger::remove_episodes_tx(tx, Some(&existing.scope_key), slice::from_ref(&existing.id))?;
    Ok(())
}

/// Softly invalidate an episode (`invalidated = 1`), persist updated metadata, purge its FTS5/
/// fact/triple rows, and supersede active beliefs solely supported by it inside an open
/// transaction (`CS-85`).
pub(crate) fn invalidate_episode_tx(
    tx: &Transaction<'_>,
    existing: &Episode,
    new_metadata: &serde_json::Value,
) -> Result<(), MnemopiError> {
    let meta_json = serde_json::to_string(new_metadata)?;
    tx.execute(
        "UPDATE episodic_memory SET invalidated = 1, metadata_json = ?1 WHERE id = ?2",
        params![meta_json, existing.id],
    )?;
    purge_episode_derived_indexes_tx(tx, &existing.id)?;
    BeliefLedger::invalidate_episode_tx(tx, &existing.scope_key, &existing.id)?;
    Ok(())
}
