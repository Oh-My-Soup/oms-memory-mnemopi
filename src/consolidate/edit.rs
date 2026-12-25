//! Transactional episode edit helpers (`update_episode_tx`, `forget_episode_tx`,
//! `invalidate_episode_tx`) and derived relation/belief reindexing shared by
//! [`super::edit_memory`] and [`crate::tools::MemoryEditTool`] (`CS-85`).

use std::{collections::BTreeSet, slice};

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
        encode_binary_sign_vector, encode_f32_blob, hash_ngram_embed, normalize_vector,
        sanitize_finite_f64, u64_to_i64,
    },
};

/// Content, embedding, prompt blob, and belief-authority payload applied only when an update
/// changes an episode's text or embedding (`CS-83`).
pub(crate) struct EpisodeContentUpdate<'a> {
    pub(crate) new_content: &'a str,
    pub(crate) new_embedding: Option<&'a [f32]>,
    pub(crate) recalled_text: Option<&'a str>,
    pub(crate) belief_authority: BeliefAuthority,
    /// When the caller is attaching an explicit replacement belief in the same transaction,
    /// extracted relations targeting this same claim slot are skipped so the explicit belief
    /// remains the single assertion for that slot.
    pub(crate) explicit_belief_claim_key: Option<&'a str>,
}

/// Parameters for [`update_episode_tx`].
pub(crate) struct EpisodeUpdate<'a> {
    /// `None` preserves the existing content, embedding, contribution blob, FTS5 row, and
    /// derived facts/triples/beliefs (for importance-only updates).
    pub(crate) content: Option<EpisodeContentUpdate<'a>>,
    pub(crate) new_importance: f64,
    pub(crate) new_metadata: &'a serde_json::Value,
    pub(crate) now_ms: u64,
}

/// Remove metadata keys (`belief_claim_key`, `evidence_path`, `evidence_digest`, `evidence_bytes`)
/// that belonged to an episode's overwritten text.
pub(crate) fn strip_stale_content_metadata(map: &mut serde_json::Map<String, serde_json::Value>) {
    map.remove("belief_claim_key");
    map.remove("evidence_path");
    map.remove("evidence_digest");
    map.remove("evidence_bytes");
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
/// Detaches `episode_id` from every belief linked to the overwritten content, purges stale facts
/// and triples, re-extracts relations from `new_content` (capped at [`MAX_EXTRACTED_RELATIONS`]),
/// and records derived functional beliefs under `authority`.
fn reindex_episode_relations_tx(
    tx: &Transaction<'_>,
    scope_key: &str,
    episode_id: &str,
    content_update: &EpisodeContentUpdate<'_>,
    timestamp_ms: u64,
) -> Result<(), MnemopiError> {
    BeliefLedger::remove_episodes_tx(tx, Some(scope_key), slice::from_ref(&episode_id.to_owned()))?;
    tx.execute(
        "DELETE FROM facts WHERE episode_id = ?1",
        params![episode_id],
    )?;
    tx.execute(
        "DELETE FROM triples WHERE episode_id = ?1",
        params![episode_id],
    )?;

    let extracted: Vec<ExtractedRelation> = extract_relations_from_text(content_update.new_content)
        .into_iter()
        .take(MAX_EXTRACTED_RELATIONS)
        .collect();

    let mut inserted_keys = BTreeSet::new();
    let mut derived_for_beliefs = Vec::with_capacity(extracted.len());
    for rel in &extracted {
        let claim_key = format!("{}:{}", canonical_text(&rel.subject), rel.predicate);
        let skip_for_explicit = is_functional_belief_predicate(&rel.predicate)
            && content_update.explicit_belief_claim_key == Some(claim_key.as_str());
        if skip_for_explicit {
            continue;
        }
        let key = (
            canonical_text(&rel.subject),
            canonical_text(&rel.predicate),
            canonical_text(&rel.object),
        );
        if inserted_keys.insert(key) {
            insert_relation_fact_and_triple_tx(tx, scope_key, episode_id, rel, timestamp_ms)?;
        }
        derived_for_beliefs.push(rel.clone());
    }

    let belief_ctx = BeliefRecordCtx {
        scope_key,
        episode_id,
        content: content_update.new_content,
        authority: content_update.belief_authority,
        timestamp_ms,
    };
    let _ = record_extracted_beliefs_tx(tx, &belief_ctx, &derived_for_beliefs)?;

    Ok(())
}

/// Update an active episode's metadata/importance and, when `update.content` is `Some`, its
/// content, embedding, contribution blob, FTS5 row, derived relations, and beliefs inside an
/// open transaction (`CS-85`).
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

    let now_i64 = u64_to_i64(update.now_ms, "last_accessed_ms")?;
    let safe_importance = sanitize_finite_f64(update.new_importance, existing.importance, 0.0, 1.0);
    let meta_json = serde_json::to_string(update.new_metadata)?;

    let Some(content_update) = &update.content else {
        tx.execute(
            "UPDATE episodic_memory
             SET importance = ?1, last_accessed_ms = ?2, metadata_json = ?3
             WHERE id = ?4",
            params![safe_importance, now_i64, meta_json, existing.id],
        )?;
        return Ok(());
    };

    if content_update.new_content.trim().is_empty() {
        return Err(MnemopiError::InvalidArgument(
            "updated episode content must not be empty".to_owned(),
        ));
    }

    let content_changed = content_update.new_content != existing.content;
    let (emb, fp) = match content_update.new_embedding {
        Some(vector) => match normalize_vector(vector) {
            Some(normalized) => {
                let fp = EmbeddingFingerprint::external(normalized.len());
                (normalized, fp)
            }
            None => (
                hash_ngram_embed(content_update.new_content, DEFAULT_EMBEDDING_DIM),
                EmbeddingFingerprint::hash_ngram(DEFAULT_EMBEDDING_DIM),
            ),
        },
        None => (
            hash_ngram_embed(content_update.new_content, DEFAULT_EMBEDDING_DIM),
            EmbeddingFingerprint::hash_ngram(DEFAULT_EMBEDDING_DIM),
        ),
    };
    let emb_blob = encode_f32_blob(&emb);
    let bin_vec = encode_binary_sign_vector(&emb);
    let emb_dim_i64 = i64::try_from(fp.dimensions).unwrap_or(0);
    let new_content_digest = ContentDigest::sha256_of(content_update.new_content.as_bytes());
    let blob_bytes = content_update
        .recalled_text
        .unwrap_or(content_update.new_content)
        .as_bytes();
    let new_blob_digest = ContentDigest::sha256_of(blob_bytes);
    let new_blob_ref = BlobRef::from_sha256_digest(&new_blob_digest);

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
            content_update.new_content,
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
        params![existing.id, content_update.new_content],
    )?;
    if content_changed {
        reindex_episode_relations_tx(
            tx,
            &existing.scope_key,
            &existing.id,
            content_update,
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
