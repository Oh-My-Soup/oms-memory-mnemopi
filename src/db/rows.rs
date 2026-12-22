//! Reads and writes single rows on an open connection.

use std::time::{SystemTime, UNIX_EPOCH};

use oms_contracts::{BlobRef, ContentDigest};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};

use super::{
    embedding::{
        DEFAULT_EMBEDDING_DIM, decode_f32_blob, encode_binary_sign_vector, encode_f32_blob,
        hash_ngram_embed, normalize_vector,
    },
    error::MnemopiError,
    records::{Episode, FactRecord, NewEpisodeInput, TripleRecord},
    scope::{region_from_db, region_to_db, sanitize_memory_placement},
};

/// Current UTC wall-clock time in Unix milliseconds.
pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
        })
}

pub(crate) fn u64_to_i64(value: u64, field: &str) -> Result<i64, MnemopiError> {
    i64::try_from(value)
        .map_err(|_| MnemopiError::InvalidArgument(format!("`{field}` exceeds i64::MAX")))
}

pub(crate) fn i64_to_u64(value: i64, field: &str) -> Result<u64, MnemopiError> {
    u64::try_from(value)
        .map_err(|_| MnemopiError::Internal(format!("corrupt negative `{field}`: {value}")))
}

/// Guard against `NaN` / `±INFINITY` before clamping so SQLite `REAL NOT NULL` columns
/// never receive a `NULL`-coerced float and recall arithmetic never poisons rankings.
#[inline]
pub(crate) fn sanitize_finite_f64(value: f64, default: f64, min: f64, max: f64) -> f64 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        default
    }
}

pub(super) fn insert_episode_conn(
    conn: &mut Connection,
    input: NewEpisodeInput,
) -> Result<Episode, MnemopiError> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let episode = insert_episode_tx(&tx, input, None)?;
    tx.commit()?;
    Ok(episode)
}

/// Insert an episode. A prompt gets `recalled_text` in place of the content, if it is set.
pub(crate) fn insert_episode_tx(
    tx: &Transaction<'_>,
    input: NewEpisodeInput,
    recalled_text: Option<&str>,
) -> Result<Episode, MnemopiError> {
    if input.scope_key.trim().is_empty() {
        return Err(MnemopiError::InvalidArgument(
            "scope_key must not be empty".to_owned(),
        ));
    }
    if input.content.trim().is_empty() {
        return Err(MnemopiError::InvalidArgument(
            "episode content must not be empty".to_owned(),
        ));
    }
    let id = input
        .id
        .unwrap_or_else(|| format!("ep_{}", uuid::Uuid::new_v4().simple()));
    let created_at_ms = input.created_at_ms.unwrap_or_else(now_unix_ms);
    let created_i64 = u64_to_i64(created_at_ms, "created_at_ms")?;
    let placement = sanitize_memory_placement(input.placement);
    let importance = sanitize_finite_f64(input.importance, 0.5, 0.0, 1.0);

    let embedding = match input.embedding {
        Some(vector) => normalize_vector(&vector)
            .unwrap_or_else(|| hash_ngram_embed(&input.content, DEFAULT_EMBEDDING_DIM)),
        None => hash_ngram_embed(&input.content, DEFAULT_EMBEDDING_DIM),
    };
    let emb_blob = encode_f32_blob(&embedding);
    let binary_vec = encode_binary_sign_vector(&embedding);

    let content_digest = ContentDigest::sha256_of(input.content.as_bytes());
    let blob_bytes = recalled_text.unwrap_or(&input.content).as_bytes();
    let blob_digest = ContentDigest::sha256_of(blob_bytes);
    let blob_ref = BlobRef::new(format!("blob:sha256:{}", blob_digest.as_hex()))?;
    let metadata_json = serde_json::to_string(&input.metadata)?;

    tx.execute(
        "INSERT OR IGNORE INTO contribution_blobs (scope_key, blob_ref, sha256_hex, bytes)
         VALUES (?1, ?2, ?3, ?4)",
        params![
            input.scope_key,
            blob_ref.as_str(),
            blob_digest.as_hex(),
            blob_bytes,
        ],
    )?;
    tx.execute(
        "INSERT INTO episodic_memory
            (id, scope_key, content, tier, importance, created_at_ms, last_accessed_ms,
             access_count, embedding_blob, binary_vec, forgotten, invalidated, placement,
             content_digest, blob_ref, metadata_json)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6, 0, ?7, ?8, 0, 0, ?9, ?10, ?11, ?12)",
        params![
            id,
            input.scope_key,
            input.content,
            input.tier,
            importance,
            created_i64,
            emb_blob,
            binary_vec,
            region_to_db(placement),
            content_digest.as_hex(),
            blob_ref.as_str(),
            metadata_json,
        ],
    )?;
    tx.execute(
        "INSERT INTO fts_episodes (episode_id, content) VALUES (?1, ?2)",
        params![id, input.content],
    )?;
    tx.execute(
        "DELETE FROM deleted_scopes WHERE scope_key = ?1",
        params![input.scope_key],
    )?;

    Ok(Episode {
        id,
        scope_key: input.scope_key,
        content: input.content,
        tier: input.tier,
        importance,
        created_at_ms,
        last_accessed_ms: created_at_ms,
        access_count: 0,
        embedding,
        binary_vec,
        forgotten: false,
        invalidated: false,
        placement,
        content_digest,
        blob_ref,
        metadata: input.metadata,
    })
}

pub(crate) fn get_episode_conn(
    conn: &Connection,
    episode_id: &str,
) -> Result<Option<Episode>, MnemopiError> {
    conn.query_row(
        "SELECT id, scope_key, content, tier, importance, created_at_ms, last_accessed_ms,
                access_count, embedding_blob, binary_vec, forgotten, invalidated, placement,
                content_digest, blob_ref, metadata_json
         FROM episodic_memory WHERE id = ?1",
        params![episode_id],
        map_episode_row,
    )
    .optional()
    .map_err(MnemopiError::from)
}

#[expect(
    clippy::too_many_arguments,
    reason = "the parameters mirror the columns of the facts table"
)]
pub(crate) fn insert_fact_conn(
    conn: &Connection,
    scope_key: &str,
    episode_id: &str,
    subject: &str,
    predicate: &str,
    object: &str,
    confidence: f64,
    created_at_ms: u64,
) -> Result<FactRecord, MnemopiError> {
    let created_i64 = u64_to_i64(created_at_ms, "created_at_ms")?;
    let safe_confidence = sanitize_finite_f64(confidence, 0.8, 0.0, 1.0);
    conn.execute(
        "INSERT INTO facts (scope_key, episode_id, subject, predicate, object, confidence, created_at_ms)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        params![scope_key, episode_id, subject, predicate, object, safe_confidence, created_i64],
    )?;
    let id = conn.last_insert_rowid();
    Ok(FactRecord {
        id,
        scope_key: scope_key.to_owned(),
        episode_id: episode_id.to_owned(),
        subject: subject.to_owned(),
        predicate: predicate.to_owned(),
        object: object.to_owned(),
        confidence: safe_confidence,
        created_at_ms,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "the parameters mirror the columns of the triples table"
)]
pub(crate) fn insert_triple_conn(
    conn: &Connection,
    scope_key: &str,
    episode_id: &str,
    subject: &str,
    predicate: &str,
    object: &str,
    weight: f64,
    created_at_ms: u64,
) -> Result<TripleRecord, MnemopiError> {
    let created_i64 = u64_to_i64(created_at_ms, "created_at_ms")?;
    let w = sanitize_finite_f64(weight, 1.0, 0.0, 10.0);
    conn.execute(
        "INSERT INTO triples (scope_key, episode_id, subject, predicate, object, weight, created_at_ms)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        params![scope_key, episode_id, subject, predicate, object, w, created_i64],
    )?;
    let id = conn.last_insert_rowid();
    Ok(TripleRecord {
        id,
        scope_key: scope_key.to_owned(),
        episode_id: episode_id.to_owned(),
        subject: subject.to_owned(),
        predicate: predicate.to_owned(),
        object: object.to_owned(),
        weight: w,
        created_at_ms,
    })
}

pub(crate) fn map_episode_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Episode> {
    let id: String = row.get(0)?;
    let scope_key: String = row.get(1)?;
    let content: String = row.get(2)?;
    let tier: String = row.get(3)?;
    let importance: f64 = row.get(4)?;
    let created_at_ms = u64::try_from(row.get::<_, i64>(5)?).unwrap_or(0);
    let last_accessed_ms = u64::try_from(row.get::<_, i64>(6)?).unwrap_or(0);
    let access_count = u64::try_from(row.get::<_, i64>(7)?).unwrap_or(0);
    let emb_blob: Vec<u8> = row.get(8)?;
    let binary_vec: Vec<u8> = row.get(9)?;
    let forgotten: i64 = row.get(10)?;
    let invalidated: i64 = row.get(11)?;
    let placement_str: String = row.get(12)?;
    let digest_hex: String = row.get(13)?;
    let blob_ref_str: String = row.get(14)?;
    let metadata_json: String = row.get(15)?;

    let content_digest = ContentDigest::from_hex(&digest_hex)
        .unwrap_or_else(|_| ContentDigest::sha256_of(content.as_bytes()));
    let blob_ref = BlobRef::new(blob_ref_str)
        .or_else(|_| BlobRef::new(format!("blob:sha256:{}", content_digest.as_hex())))
        .map_err(|error| {
            rusqlite::Error::FromSqlConversionFailure(
                14,
                rusqlite::types::Type::Text,
                Box::new(error),
            )
        })?;
    let metadata: serde_json::Value =
        serde_json::from_str(&metadata_json).unwrap_or_else(|_| serde_json::json!({}));

    Ok(Episode {
        id,
        scope_key,
        content,
        tier,
        importance,
        created_at_ms,
        last_accessed_ms,
        access_count,
        embedding: decode_f32_blob(&emb_blob),
        binary_vec,
        forgotten: forgotten != 0,
        invalidated: invalidated != 0,
        placement: region_from_db(&placement_str),
        content_digest,
        blob_ref,
        metadata,
    })
}
