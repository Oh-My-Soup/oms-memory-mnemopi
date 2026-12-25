//! Transactional episode edit helpers (`update_episode_tx`, `forget_episode_tx`,
//! `invalidate_episode_tx`, `replace_episode_explicit_belief_tx`) and unified relation/belief
//! indexing (`index_episode_relations_and_belief_tx`) shared by [`super::edit_memory`],
//! [`crate::tools::MemoryRetainTool`], and [`crate::tools::MemoryEditTool`] (`CS-85`).

use std::{collections::BTreeSet, slice};

use oms_contracts::{BlobRef, ContentDigest};
use rusqlite::{Transaction, params};

use super::{
    BeliefRecordCtx, ExtractedRelation, MAX_EXTRACTED_RELATIONS, extract_relations_from_text,
    insert_relation_fact_and_triple_tx, is_functional_belief_predicate,
    record_extracted_beliefs_tx,
};
use crate::{
    beliefs::{BeliefAuthority, BeliefLedger, BeliefObservation, BeliefObserveOutcome},
    db::{
        DEFAULT_EMBEDDING_DIM, EmbeddingFingerprint, Episode, MnemopiError, canonical_text,
        encode_binary_sign_vector, encode_f32_blob, hash_ngram_embed, insert_fact_conn,
        insert_triple_conn, merge_fts_index_tx, normalize_vector, sanitize_finite_f64, u64_to_i64,
    },
};

/// Metadata that a forgotten episode keeps: its audit, the session that it is deleted with, and the
/// digest by which a retained exchange is recognized when it is delivered again. Everything else can
/// describe the forgotten text, also what a library user put there.
const FORGOTTEN_METADATA_KEYS: [&str; 6] = [
    "audit_trail",
    "branch_id",
    "forget_reason",
    "forgotten_at_ms",
    "payload_ref",
    "session_id",
];

/// Explicit structured belief recorded alongside an episode's prose relations.
pub(crate) struct ExplicitBeliefSpec<'a> {
    pub(crate) subject: &'a str,
    pub(crate) predicate: &'a str,
    pub(crate) claim_key: &'a str,
    pub(crate) value: &'a str,
    pub(crate) is_correction: bool,
    pub(crate) authority: BeliefAuthority,
    pub(crate) evidence_digest: &'a str,
}

/// Content, embedding, prompt blob, and belief-authority payload applied only when an update
/// changes an episode's text or embedding (`CS-83`).
pub(crate) struct EpisodeContentUpdate<'a> {
    pub(crate) new_content: &'a str,
    pub(crate) new_embedding: Option<&'a [f32]>,
    pub(crate) recalled_text: Option<&'a str>,
    pub(crate) belief_authority: BeliefAuthority,
    pub(crate) explicit_belief: Option<ExplicitBeliefSpec<'a>>,
}

/// Parameters for [`update_episode_tx`].
pub(crate) struct EpisodeUpdate<'a> {
    /// `None` preserves the existing content, embedding, contribution blob, FTS5 row, and
    /// derived facts/triples/beliefs (for importance-only or belief-only updates).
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

fn record_explicit_belief_rows_tx(
    tx: &Transaction<'_>,
    scope_key: &str,
    episode_id: &str,
    timestamp_ms: u64,
    belief: &ExplicitBeliefSpec<'_>,
) -> Result<BeliefObserveOutcome, MnemopiError> {
    insert_fact_conn(
        tx,
        scope_key,
        episode_id,
        belief.subject,
        belief.predicate,
        belief.value,
        0.9,
        timestamp_ms,
    )?;
    insert_triple_conn(
        tx,
        scope_key,
        episode_id,
        belief.subject,
        belief.predicate,
        belief.value,
        1.0,
        timestamp_ms,
    )?;
    BeliefLedger::observe_tx(
        tx,
        BeliefObservation {
            scope_key: scope_key.to_owned(),
            claim_key: belief.claim_key.to_owned(),
            stance: belief.value.to_owned(),
            evidence_digest: belief.evidence_digest.to_owned(),
            episode_id: episode_id.to_owned(),
            authority: belief.authority,
            is_correction: belief.is_correction,
            created_at_ms: Some(timestamp_ms),
        },
    )
}

/// Index prose relations, derived functional beliefs, and an optional explicit structured belief
/// for `(scope_key, episode_id)` inside an open transaction (`CS-85`).
///
/// Used identically by both `memory_retain` and content-changing `memory_edit` / `edit_memory`
/// updates so explicit beliefs and prose relations never produce duplicate facts, triples, or
/// competing belief assertions for the same slot.
pub(crate) fn index_episode_relations_and_belief_tx(
    tx: &Transaction<'_>,
    scope_key: &str,
    episode_id: &str,
    content: &str,
    derived_authority: BeliefAuthority,
    explicit_belief: Option<&ExplicitBeliefSpec<'_>>,
    timestamp_ms: u64,
) -> Result<Option<BeliefObserveOutcome>, MnemopiError> {
    let mut inserted_keys: BTreeSet<(String, String, String)> = BTreeSet::new();
    let belief_outcome = if let Some(belief) = explicit_belief {
        inserted_keys.insert((
            canonical_text(belief.subject),
            canonical_text(belief.predicate),
            canonical_text(belief.value),
        ));
        Some(record_explicit_belief_rows_tx(
            tx,
            scope_key,
            episode_id,
            timestamp_ms,
            belief,
        )?)
    } else {
        None
    };

    let extracted: Vec<ExtractedRelation> = extract_relations_from_text(content)
        .into_iter()
        .take(MAX_EXTRACTED_RELATIONS)
        .collect();

    let mut derived_for_beliefs = Vec::with_capacity(extracted.len());
    for rel in &extracted {
        let rel_claim_key = format!("{}:{}", canonical_text(&rel.subject), rel.predicate);
        let matches_explicit_slot = explicit_belief.is_some_and(|belief| {
            is_functional_belief_predicate(&rel.predicate) && rel_claim_key == belief.claim_key
        });
        if matches_explicit_slot {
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
        content,
        authority: derived_authority,
        timestamp_ms,
    };
    let _ = record_extracted_beliefs_tx(tx, &belief_ctx, &derived_for_beliefs)?;

    Ok(belief_outcome)
}

fn delete_episode_facts_and_triples_for_claim_tx(
    tx: &Transaction<'_>,
    episode_id: &str,
    claim_key: &str,
) -> Result<(), MnemopiError> {
    let fact_ids: Vec<i64> = {
        let mut stmt =
            tx.prepare("SELECT id, subject, predicate FROM facts WHERE episode_id = ?1")?;
        let rows = stmt.query_map(params![episode_id], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        })?;
        let mut matches = Vec::new();
        for row in rows {
            let (id, subj, pred) = row?;
            if format!("{}:{}", canonical_text(&subj), canonical_text(&pred)) == claim_key {
                matches.push(id);
            }
        }
        matches
    };
    for id in fact_ids {
        tx.execute("DELETE FROM facts WHERE id = ?1", params![id])?;
    }

    let triple_ids: Vec<i64> = {
        let mut stmt =
            tx.prepare("SELECT id, subject, predicate FROM triples WHERE episode_id = ?1")?;
        let rows = stmt.query_map(params![episode_id], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        })?;
        let mut matches = Vec::new();
        for row in rows {
            let (id, subj, pred) = row?;
            if format!("{}:{}", canonical_text(&subj), canonical_text(&pred)) == claim_key {
                matches.push(id);
            }
        }
        matches
    };
    for id in triple_ids {
        tx.execute("DELETE FROM triples WHERE id = ?1", params![id])?;
    }
    Ok(())
}

/// Replace or attach an explicit structured belief on an episode whose content did NOT change.
///
/// Removes only the previous explicit belief named by `previous_claim_key` (together with its
/// fact and triple) while leaving all prose-derived beliefs, facts, and triples untouched.
pub(crate) fn replace_episode_explicit_belief_tx(
    tx: &Transaction<'_>,
    existing: &Episode,
    previous_claim_key: Option<&str>,
    new_belief: &ExplicitBeliefSpec<'_>,
    timestamp_ms: u64,
) -> Result<BeliefObserveOutcome, MnemopiError> {
    let new_claim_key = canonical_text(new_belief.claim_key);
    let new_stance = canonical_text(new_belief.value);
    if let Some(old_claim_key) = previous_claim_key
        .map(canonical_text)
        .filter(|key| !key.is_empty() && key != &new_claim_key)
    {
        BeliefLedger::remove_episode_claim_tx(
            tx,
            &existing.scope_key,
            &existing.id,
            &old_claim_key,
        )?;
        delete_episode_facts_and_triples_for_claim_tx(tx, &existing.id, &old_claim_key)?;
    }

    // Detach any prior belief on `new_claim_key` owned by this episode with a different stance so
    // the episode never contradicts itself, while keeping matching-stance rows intact so
    // `observe_tx` preserves stronger authority and evidence digest.
    BeliefLedger::remove_episode_claim_except_stance_tx(
        tx,
        &existing.scope_key,
        &existing.id,
        &new_claim_key,
        &new_stance,
    )?;

    // Avoid duplicating an identical triple/fact if the new explicit belief targets the same
    // `(subject, predicate)` slot already present on this episode.
    delete_episode_facts_and_triples_for_claim_tx(tx, &existing.id, &new_claim_key)?;

    record_explicit_belief_rows_tx(
        tx,
        &existing.scope_key,
        &existing.id,
        timestamp_ms,
        new_belief,
    )
}

/// Update an active episode's metadata/importance and, when `update.content` is `Some`, its
/// content, embedding, contribution blob, FTS5 row, derived relations, and beliefs inside an
/// open transaction (`CS-85`).
pub(crate) fn update_episode_tx(
    tx: &Transaction<'_>,
    existing: &Episode,
    update: &EpisodeUpdate<'_>,
) -> Result<Option<BeliefObserveOutcome>, MnemopiError> {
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
        return Ok(None);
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
    // Text that stays keeps its blob, which can name the origin of the text.
    let new_blob_ref = if content_changed {
        let recalled_text = content_update
            .recalled_text
            .unwrap_or(content_update.new_content);
        insert_text_blob_tx(tx, &existing.scope_key, recalled_text)?
    } else {
        existing.blob_ref.clone()
    };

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
    if !content_changed {
        return Ok(None);
    }

    remove_replaced_text_tx(tx, existing)?;
    purge_episode_derived_indexes_tx(tx, &existing.id)?;
    tx.execute(
        "INSERT INTO fts_episodes (episode_id, content) VALUES (?1, ?2)",
        params![existing.id, content_update.new_content],
    )?;
    BeliefLedger::remove_episodes_tx(tx, slice::from_ref(&existing.id))?;
    index_episode_relations_and_belief_tx(
        tx,
        &existing.scope_key,
        &existing.id,
        content_update.new_content,
        content_update.belief_authority,
        content_update.explicit_belief.as_ref(),
        update.now_ms,
    )
}

fn insert_text_blob_tx(
    tx: &Transaction<'_>,
    scope_key: &str,
    text: &str,
) -> Result<BlobRef, MnemopiError> {
    let digest = ContentDigest::sha256_of(text.as_bytes());
    let blob_ref = BlobRef::from_sha256_digest(&digest);
    tx.execute(
        "INSERT OR IGNORE INTO contribution_blobs (scope_key, blob_ref, sha256_hex, bytes)
         VALUES (?1, ?2, ?3, ?4)",
        params![
            scope_key,
            blob_ref.as_str(),
            digest.as_hex(),
            text.as_bytes(),
        ],
    )?;
    Ok(blob_ref)
}

/// Remove the copies of the text that `existing` had before its row was changed: the blob, unless
/// another episode still has the same one, and the working memory that it was promoted from.
///
/// No deletion would find them later, because nothing refers to them any more.
fn remove_replaced_text_tx(tx: &Transaction<'_>, existing: &Episode) -> Result<(), MnemopiError> {
    // Older builds left the reference to the blob in a forgotten row.
    tx.execute(
        "DELETE FROM contribution_blobs
         WHERE scope_key = ?1 AND blob_ref = ?2
           AND blob_ref NOT IN (
               SELECT blob_ref FROM episodic_memory WHERE scope_key = ?1 AND forgotten = 0
           )",
        params![existing.scope_key, existing.blob_ref.as_str()],
    )?;
    tx.execute(
        "DELETE FROM working_memory WHERE scope_key = ?1 AND consolidated = 1 AND content = ?2",
        params![existing.scope_key, existing.content],
    )?;
    Ok(())
}

/// Remove an episode's text and everything derived from it inside an open transaction (`CS-85`).
///
/// An empty row with `forgotten = 1` stays, so that neither a repeated retention nor an import can
/// store the episode again under its ID. It keeps only [`FORGOTTEN_METADATA_KEYS`] of
/// `new_metadata`. Call [`crate::db::truncate_wal`] after the commit.
pub(crate) fn forget_episode_tx(
    tx: &Transaction<'_>,
    existing: &Episode,
    new_metadata: &serde_json::Value,
) -> Result<(), MnemopiError> {
    let kept_metadata: serde_json::Map<String, serde_json::Value> = FORGOTTEN_METADATA_KEYS
        .into_iter()
        .filter_map(|key| Some((key.to_owned(), new_metadata.get(key)?.clone())))
        .collect();
    let empty_digest = ContentDigest::sha256_of(b"");
    tx.execute(
        "UPDATE episodic_memory
         SET forgotten = 1, content = '', embedding_blob = X'', binary_vec = X'',
             content_digest = ?1, blob_ref = ?2, metadata_json = ?3
         WHERE id = ?4",
        params![
            empty_digest.as_hex(),
            BlobRef::from_sha256_digest(&empty_digest).as_str(),
            serde_json::to_string(&kept_metadata)?,
            existing.id,
        ],
    )?;
    remove_replaced_text_tx(tx, existing)?;
    tx.execute(
        "DELETE FROM reward_ledger WHERE episode_id = ?1",
        params![existing.id],
    )?;
    purge_episode_derived_indexes_tx(tx, &existing.id)?;
    merge_fts_index_tx(tx)?;
    BeliefLedger::remove_episodes_tx(tx, slice::from_ref(&existing.id))?;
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
    BeliefLedger::invalidate_episode_tx(tx, &existing.id)?;
    Ok(())
}
