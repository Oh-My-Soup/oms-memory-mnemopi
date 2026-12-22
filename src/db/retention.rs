//! Retained exchanges and the text they add to working memory.

use oms_contracts::{
    CanonicalMessage, ContentBlock, ExecutionContextScope, IdempotencyKey, PromptRegion,
    RetentionRecord, SessionId, ToolOutcome,
};
use rusqlite::{OptionalExtension, TransactionBehavior, params};
use sha2::{Digest, Sha256};

use super::{
    embedding::{
        DEFAULT_EMBEDDING_DIM, encode_binary_sign_vector, encode_f32_blob, hash_ngram_embed,
    },
    error::MnemopiError,
    rows::{now_unix_ms, u64_to_i64},
    scope::{region_to_db, scope_key},
    store::MnemopiStore,
};

/// Extract clean human-readable text (and optional message role) from canonical
/// exchange payload bytes (`CanonicalMessage` JSON, JSON object with `content`/`text`/`summary`,
/// or plain UTF-8 text). Returns `None` if no meaningful text is present so callers never
/// fabricate bogus placeholder prose into `working_memory`.
pub fn extract_retention_payload_text(bytes: &[u8]) -> Option<(String, Option<String>)> {
    if bytes.is_empty() {
        return None;
    }
    if let Ok(msg) = serde_json::from_slice::<CanonicalMessage>(bytes) {
        let mut parts = Vec::new();
        for block in &msg.content {
            match block {
                ContentBlock::Text { text } => {
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        parts.push(trimmed.to_owned());
                    }
                }
                ContentBlock::ToolResult(res) => {
                    if let ToolOutcome::Completed { output } = &res.outcome {
                        for cb in &output.content_blocks {
                            if let ContentBlock::Text { text } = cb {
                                let trimmed = text.trim();
                                if !trimmed.is_empty() {
                                    parts.push(trimmed.to_owned());
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if !parts.is_empty() {
            let role = format!("{:?}", msg.role).to_lowercase();
            return Some((parts.join("\n"), Some(role)));
        }
        return None;
    }

    let utf8 = std::str::from_utf8(bytes).ok()?;
    let trimmed = utf8.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(obj) = val.as_object() {
            for key in ["content", "text", "summary"] {
                if let Some(text) = obj.get(key).and_then(|field| field.as_str()) {
                    let s_trimmed = text.trim();
                    if !s_trimmed.is_empty() {
                        let role = obj
                            .get("role")
                            .and_then(|field| field.as_str())
                            .map(ToOwned::to_owned);
                        return Some((s_trimmed.to_owned(), role));
                    }
                }
            }
        }
        return None;
    }
    Some((trimmed.to_owned(), None))
}

impl MnemopiStore {
    /// Record a `RetentionRecord` idempotently by `idempotency_key`.
    /// Returns `Ok(true)` if newly inserted, `Ok(false)` if already present.
    pub fn record_retention_idempotent(
        &self,
        record: &RetentionRecord,
    ) -> Result<bool, MnemopiError> {
        self.record_retention_idempotent_with_payload(record, None)
    }

    /// Record a `RetentionRecord` idempotently by `idempotency_key`, optionally ingesting
    /// the real canonical exchange `payload_bytes` into `contribution_blobs` and `working_memory`.
    ///
    /// - When `payload_bytes` is provided and `record.payload_ref` uses `blob:sha256:<hex>`,
    ///   verifies the SHA-256 digest fail-closed before persisting.
    /// - Never fabricates bogus placeholder prose into `working_memory` when real payload bytes
    ///   are unavailable; stages `working_memory` only when real readable text can be extracted
    ///   from `payload_bytes` or an already-stored scoped blob matching `record.payload_ref`.
    pub fn record_retention_idempotent_with_payload(
        &self,
        record: &RetentionRecord,
        payload_bytes: Option<&[u8]>,
    ) -> Result<bool, MnemopiError> {
        if let Some(bytes) = payload_bytes {
            if let Some(expected_hex) = record.payload_ref.as_str().strip_prefix("blob:sha256:") {
                let actual_hex = hex::encode(Sha256::digest(bytes));
                if !actual_hex.eq_ignore_ascii_case(expected_hex) {
                    return Err(MnemopiError::InvalidArgument(format!(
                        "retention payload digest mismatch for `{}`: expected `{expected_hex}`, got `{actual_hex}`",
                        record.payload_ref
                    )));
                }
            }
        }

        let session_scope = ExecutionContextScope::Session {
            session_id: record.session_id,
            branch_id: record.branch_id,
        };
        let skey = scope_key(&session_scope);
        let sid_i64 = u64_to_i64(record.session_id.as_u64(), "session_id")?;
        let bid_i64 = u64_to_i64(record.branch_id.as_u64(), "branch_id")?;
        let entry_i64 = u64_to_i64(record.exchange_entry_id, "exchange_entry_id")?;
        let now_i64 = u64_to_i64(now_unix_ms(), "retained_at_ms")?;
        let record_json = serde_json::to_string(record)?;

        let mut conn = self.lock()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let changed = tx.execute(
            "INSERT OR IGNORE INTO retention_log
                (idempotency_key, scope_key, session_id, branch_id, exchange_entry_id,
                 module_id, payload_ref, record_json, retained_at_ms)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                record.idempotency_key.as_str(),
                skey,
                sid_i64,
                bid_i64,
                entry_i64,
                record.module_id.as_str(),
                record.payload_ref.as_str(),
                record_json,
                now_i64,
            ],
        )?;

        // Resolve real payload bytes either from the caller or an existing scoped blob.
        let effective_payload: Option<Vec<u8>> = if let Some(bytes) = payload_bytes {
            let sha_hex = hex::encode(Sha256::digest(bytes));
            tx.execute(
                "INSERT OR IGNORE INTO contribution_blobs (scope_key, blob_ref, sha256_hex, bytes)
                 VALUES (?1, ?2, ?3, ?4)",
                params![skey, record.payload_ref.as_str(), sha_hex, bytes],
            )?;
            Some(bytes.to_vec())
        } else {
            let row: Option<(String, Vec<u8>)> = tx
                .query_row(
                    "SELECT sha256_hex, bytes
                     FROM contribution_blobs
                     WHERE scope_key = ?1 AND blob_ref = ?2",
                    params![skey, record.payload_ref.as_str()],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?;
            match row {
                Some((stored_hex, bytes)) => {
                    let actual_hex = hex::encode(Sha256::digest(&bytes));
                    if actual_hex == stored_hex {
                        Some(bytes)
                    } else {
                        return Err(MnemopiError::Internal(format!(
                            "contribution blob integrity mismatch for `{}`",
                            record.payload_ref
                        )));
                    }
                }
                None => None,
            }
        };

        if let Some(bytes) = effective_payload.as_deref() {
            if let Some((content, role)) = extract_retention_payload_text(bytes) {
                let wm_id = format!("ret:{}", record.idempotency_key.as_str());
                let emb = hash_ngram_embed(&content, DEFAULT_EMBEDDING_DIM);
                let emb_blob = encode_f32_blob(&emb);
                let bin_vec = encode_binary_sign_vector(&emb);
                let mut meta = serde_json::Map::new();
                meta.insert(
                    "idempotency_key".to_owned(),
                    serde_json::Value::String(record.idempotency_key.as_str().to_owned()),
                );
                meta.insert(
                    "exchange_entry_id".to_owned(),
                    serde_json::Value::from(record.exchange_entry_id),
                );
                meta.insert(
                    "module_id".to_owned(),
                    serde_json::Value::String(record.module_id.as_str().to_owned()),
                );
                meta.insert(
                    "payload_ref".to_owned(),
                    serde_json::Value::String(record.payload_ref.as_str().to_owned()),
                );
                meta.insert("has_payload".to_owned(), serde_json::Value::Bool(true));
                if let Some(speaker) = role {
                    meta.insert("role".to_owned(), serde_json::Value::String(speaker));
                }
                tx.execute(
                    "INSERT OR IGNORE INTO working_memory
                        (id, scope_key, session_id, content, importance, created_at_ms, consolidated,
                         placement, metadata_json, embedding_blob, binary_vec)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0, ?7, ?8, ?9, ?10)",
                    params![
                        wm_id,
                        skey,
                        record.session_id.to_string(),
                        content,
                        0.6_f64,
                        now_i64,
                        region_to_db(PromptRegion::TurnLocalRecall),
                        serde_json::Value::Object(meta).to_string(),
                        emb_blob,
                        bin_vec,
                    ],
                )?;
            }
        }

        if changed > 0 {
            tx.execute(
                "DELETE FROM deleted_scopes WHERE scope_key = ?1",
                params![skey],
            )?;
        }
        tx.commit()?;
        Ok(changed > 0)
    }

    /// Check whether `idempotency_key` has been recorded in `retention_log`.
    pub fn is_retained(&self, idempotency_key: &IdempotencyKey) -> Result<bool, MnemopiError> {
        let conn = self.lock()?;
        let found: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM retention_log WHERE idempotency_key = ?1",
                params![idempotency_key.as_str()],
                |row| row.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    /// Count retention log entries recorded for `session_id`.
    pub fn retention_count(&self, session_id: SessionId) -> Result<usize, MnemopiError> {
        let sid_i64 = u64_to_i64(session_id.as_u64(), "session_id")?;
        let conn = self.lock()?;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM retention_log WHERE session_id = ?1",
            params![sid_i64],
            |row| row.get(0),
        )?;
        Ok(usize::try_from(count).unwrap_or(0))
    }
}
