//! Retained exchanges and the episodes made from them.

use std::{collections::BTreeMap, slice};

use oms_contracts::{
    CanonicalMessage, ContentBlock, ContentDigest, ExecutionContextScope, IdempotencyKey,
    PromptRegion, RetentionRecord, SessionId, ToolOutcome,
};
use rusqlite::{OptionalExtension, Transaction, TransactionBehavior, params};

use super::{
    embedding::{DEFAULT_EMBEDDING_DIM, EmbeddingFingerprint, hash_ngram_embed},
    error::MnemopiError,
    records::NewEpisodeInput,
    rows::{insert_episode_tx_with_fingerprint, now_unix_ms, u64_to_i64},
    scope::scope_key,
    store::MnemopiStore,
};
use crate::beliefs::BeliefLedger;

/// Extract clean human-readable text (and optional message role) from canonical
/// exchange payload bytes (`CanonicalMessage` JSON, JSON object with `content`/`text`/`summary`,
/// or plain UTF-8 text). Returns `None` if no meaningful text is present so callers never
/// store placeholder prose as a memory.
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

/// Tier of an episode that holds a message of a retained exchange.
pub(crate) const EXCHANGE_TIER: &str = "exchange";

/// Text that is kept of one message. Recall puts it into prompts, so it is short.
const MAX_RETAINED_TEXT_BYTES: usize = 2 * 1024;

/// Retained messages that a scope can hold. Beyond it, the oldest are removed.
const MAX_RETAINED_RECORDS_PER_SCOPE: usize = 4_000;

/// First bytes of `text`, cut between two characters.
fn excerpt(text: &str) -> String {
    if text.len() <= MAX_RETAINED_TEXT_BYTES {
        return text.to_owned();
    }
    let head = text
        .get(..text.floor_char_boundary(MAX_RETAINED_TEXT_BYTES))
        .unwrap_or_default();
    format!("{head} [cut]")
}

impl MnemopiStore {
    /// Store a message of a retained exchange in `scope`, idempotently by `idempotency_key`.
    /// Returns `Ok(true)` if it was stored now, `Ok(false)` if it was already present.
    ///
    /// - Fails unless `payload_bytes` match the digest in `record.payload_ref`, and if the scope or
    ///   the session branch of the exchange was deleted after it.
    /// - Text of the user and the assistant becomes an episode that recall finds. Tool output is
    ///   kept in `retention_log` only: it can come from a web page or a foreign file, which must
    ///   not speak to later sessions as a memory.
    /// - At most 2 KiB of a message and the newest 4,000 messages of a scope are kept.
    pub fn record_retention_idempotent_with_payload(
        &self,
        record: &RetentionRecord,
        payload_bytes: &[u8],
        scope: &ExecutionContextScope,
    ) -> Result<bool, MnemopiError> {
        let payload_ref = format!(
            "blob:sha256:{}",
            ContentDigest::sha256_of(payload_bytes).as_hex()
        );
        if record.payload_ref.as_str() != payload_ref {
            return Err(MnemopiError::InvalidArgument(format!(
                "retention payload digest mismatch for `{}`: got `{payload_ref}`",
                record.payload_ref
            )));
        }

        let skey = scope_key(scope);
        let session_key = scope_key(&ExecutionContextScope::Session {
            session_id: record.session_id,
            branch_id: record.branch_id,
        });
        let sid_i64 = u64_to_i64(record.session_id.as_u64(), "session_id")?;
        let bid_i64 = u64_to_i64(record.branch_id.as_u64(), "branch_id")?;
        let entry_i64 = u64_to_i64(record.exchange_entry_id, "exchange_entry_id")?;
        let created_i64 = u64_to_i64(record.created_at_unix_ms, "created_at_unix_ms")?;
        let now_i64 = u64_to_i64(now_unix_ms(), "retained_at_ms")?;
        let record_json = serde_json::to_string(record)?;

        let extracted = extract_retention_payload_text(payload_bytes);
        let (text, role) = match &extracted {
            Some((text, role)) => (excerpt(text), role.as_deref()),
            None => (String::new(), None),
        };
        let is_recalled = !text.is_empty() && matches!(role, None | Some("user" | "assistant"));
        // Outside of the transaction, because it takes the most time.
        let embedding = is_recalled.then(|| hash_ngram_embed(&text, DEFAULT_EMBEDDING_DIM));
        // The episode has the text of a recalled message.
        let logged_text = if is_recalled { "" } else { text.as_str() };

        let mut conn = self.lock()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let erased_later: Option<i64> = tx
            .query_row(
                "SELECT 1 FROM scope_erasures WHERE scope_key IN (?1, ?2) AND erased_at_ms > ?3",
                params![skey, session_key, created_i64],
                |row| row.get(0),
            )
            .optional()?;
        if erased_later.is_some() {
            return Err(MnemopiError::MemoryDeleted(format!(
                "retention record `{}` is older than the deletion of its memory scope or session",
                record.idempotency_key
            )));
        }

        // Session IDs start again when the session database is replaced, so a known key can name
        // another exchange. It is stored under a key of its own. An exchange that was forgotten can
        // lack a log entry, because older builds deleted that alone.
        let known_ref: Option<String> = tx
            .query_row(
                "SELECT payload_ref FROM retention_log WHERE idempotency_key = ?1
                 UNION ALL
                 SELECT json_extract(metadata_json, '$.payload_ref') FROM episodic_memory
                 WHERE id = ?2 AND forgotten = 1
                 LIMIT 1",
                params![
                    record.idempotency_key.as_str(),
                    episode_id(record.idempotency_key.as_str()),
                ],
                |row| row.get(0),
            )
            .optional()?
            .flatten();
        let stored_key = match known_ref {
            Some(known) if known != payload_ref => {
                format!("{}#{payload_ref}", record.idempotency_key)
            }
            _ => record.idempotency_key.as_str().to_owned(),
        };

        let is_forgotten: bool = tx.query_row(
            "SELECT EXISTS (SELECT 1 FROM episodic_memory WHERE id = ?1 AND forgotten = 1)",
            params![episode_id(&stored_key)],
            |row| row.get(0),
        )?;
        if is_forgotten {
            return Ok(false);
        }

        // Older builds deleted the log entry of a message but not its episode, which has the ID
        // that the new one needs.
        let is_left_behind: bool = tx.query_row(
            "SELECT EXISTS (SELECT 1 FROM episodic_memory WHERE id = ?1)
                AND NOT EXISTS (SELECT 1 FROM retention_log WHERE idempotency_key = ?2)",
            params![episode_id(&stored_key), stored_key],
            |row| row.get(0),
        )?;
        if is_left_behind {
            remove_retained_tx(&tx, slice::from_ref(&stored_key))?;
        }

        // Pruning goes by this time, so it must not go back when the clock is set back. The new
        // message would count as the oldest one, and be removed at once.
        let newest: Option<i64> = tx.query_row(
            "SELECT MAX(retained_at_ms) FROM retention_log WHERE scope_key = ?1",
            params![skey],
            |row| row.get(0),
        )?;
        let retained_i64 = newest.map_or(now_i64, |newest| newest.max(now_i64));

        // Older builds logged the record without its text.
        let changed = tx.execute(
            "INSERT INTO retention_log
                (idempotency_key, scope_key, session_id, branch_id, exchange_entry_id,
                 module_id, payload_ref, record_json, retained_at_ms, retained_text)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT (idempotency_key) DO UPDATE
                 SET scope_key = excluded.scope_key, retained_text = excluded.retained_text
                 WHERE retention_log.retained_text IS NULL",
            params![
                stored_key,
                skey,
                sid_i64,
                bid_i64,
                entry_i64,
                record.module_id.as_str(),
                payload_ref,
                record_json,
                retained_i64,
                logged_text,
            ],
        )?;
        if changed == 0 {
            return Ok(false);
        }

        if is_recalled {
            let introduction = match role {
                Some("user") => "The user said in an earlier session:",
                Some(_) => "The assistant said in an earlier session:",
                None => "From an earlier session:",
            };
            let recalled_text = format!("{introduction}\n{text}");
            let retention_fp = EmbeddingFingerprint::hash_ngram(DEFAULT_EMBEDDING_DIM);
            insert_episode_tx_with_fingerprint(
                &tx,
                NewEpisodeInput {
                    id: Some(episode_id(&stored_key)),
                    scope_key: skey.clone(),
                    content: text,
                    tier: EXCHANGE_TIER.to_owned(),
                    importance: 0.5,
                    created_at_ms: Some(record.created_at_unix_ms),
                    embedding,
                    placement: PromptRegion::TurnLocalRecall,
                    metadata: serde_json::json!({
                        "session_id": record.session_id.as_u64(),
                        "branch_id": record.branch_id.as_u64(),
                        "exchange_entry_id": record.exchange_entry_id,
                        "payload_ref": payload_ref,
                        "role": role,
                    }),
                },
                Some(&recalled_text),
                Some(&retention_fp),
            )?;
        }
        tx.execute(
            "DELETE FROM deleted_scopes WHERE scope_key = ?1",
            params![skey],
        )?;
        prune_retained_tx(&tx, &skey, MAX_RETAINED_RECORDS_PER_SCOPE)?;
        tx.commit()?;
        Ok(true)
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

fn episode_id(stored_key: &str) -> String {
    format!("ep_{stored_key}")
}

/// Remove the oldest retained messages of a scope, so that `max_records` stay. The empty entries of
/// forgotten ones stay too, because they keep these messages from being stored again.
fn prune_retained_tx(
    tx: &Transaction<'_>,
    skey: &str,
    max_records: usize,
) -> Result<(), MnemopiError> {
    let expired: Vec<String> = {
        let mut stmt = tx.prepare(
            "SELECT idempotency_key FROM (
                 SELECT idempotency_key FROM retention_log
                 WHERE scope_key = ?1
                 ORDER BY retained_at_ms DESC, rowid DESC
                 LIMIT -1 OFFSET ?2
             )
             WHERE NOT EXISTS (
                 SELECT 1 FROM episodic_memory WHERE id = ?3 || idempotency_key AND forgotten = 1
             )",
        )?;
        let rows = stmt.query_map(
            params![
                skey,
                i64::try_from(max_records).unwrap_or(i64::MAX),
                episode_id(""),
            ],
            |row| row.get::<_, String>(0),
        )?;
        rows.collect::<Result<_, _>>()?
    };
    remove_retained_tx(tx, &expired)
}

/// Remove the retained messages of a session branch, also those in the scope of a project and those
/// that older builds left behind without a log entry.
pub(super) fn remove_retained_of_branch_tx(
    tx: &Transaction<'_>,
    session_id: i64,
    branch_id: i64,
) -> Result<(), MnemopiError> {
    let retained: Vec<String> = tx
        .prepare(
            "SELECT idempotency_key FROM retention_log
             WHERE session_id = ?1 AND branch_id = ?2
             UNION
             SELECT substr(id, length(?4) + 1) FROM episodic_memory
             WHERE tier = ?3 AND substr(id, 1, length(?4)) = ?4
               AND json_extract(metadata_json, '$.session_id') = ?1
               AND json_extract(metadata_json, '$.branch_id') = ?2",
        )?
        .query_map(
            params![session_id, branch_id, EXCHANGE_TIER, episode_id("")],
            |row| row.get(0),
        )?
        .collect::<Result<_, _>>()?;
    remove_retained_tx(tx, &retained)
}

/// Remove the retained messages with these keys from every table.
fn remove_retained_tx(tx: &Transaction<'_>, keys: &[String]) -> Result<(), MnemopiError> {
    if keys.is_empty() {
        return Ok(());
    }
    // One statement for all entries of a table, and one for the blobs of a scope. Some of them read
    // the whole table or scope, so one for each message would take seconds.
    let ids: Vec<String> = keys.iter().map(|key| episode_id(key)).collect();
    let ids_json = serde_json::to_string(&ids)?;
    for table in ["fts_episodes", "facts", "triples", "reward_ledger"] {
        tx.execute(
            &format!("DELETE FROM {table} WHERE episode_id IN (SELECT value FROM json_each(?1))"),
            params![ids_json],
        )?;
    }
    BeliefLedger::remove_episodes_tx(tx, &ids)?;
    let mut blobs_by_scope: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (key, id) in keys.iter().zip(&ids) {
        let blob: Option<(String, String)> = tx
            .query_row(
                "DELETE FROM episodic_memory WHERE id = ?1 RETURNING scope_key, blob_ref",
                params![id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        if let Some((skey, blob_ref)) = blob {
            blobs_by_scope.entry(skey).or_default().push(blob_ref);
        }
        tx.execute(
            "DELETE FROM retention_log WHERE idempotency_key = ?1",
            params![key],
        )?;
    }
    for (skey, blob_refs) in blobs_by_scope {
        tx.execute(
            "DELETE FROM contribution_blobs
             WHERE scope_key = ?1
               AND blob_ref IN (SELECT value FROM json_each(?2))
               AND blob_ref NOT IN (
                   SELECT blob_ref FROM episodic_memory WHERE scope_key = ?1 AND forgotten = 0
               )",
            params![skey, serde_json::to_string(&blob_refs)?],
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use oms_contracts::{BlobRef, BranchId, ModuleId, RetentionStatus};

    use super::*;
    use crate::consolidate::{MemoryEditOp, edit_memory};

    #[test]
    fn a_long_message_is_cut_between_characters() {
        let long = "ü".repeat(MAX_RETAINED_TEXT_BYTES);
        let cut = excerpt(&long);
        assert!(cut.len() <= MAX_RETAINED_TEXT_BYTES + " [cut]".len());
        assert!(cut.ends_with("ü [cut]"));
        assert_eq!(excerpt("short"), "short");
    }

    fn retain(store: &MnemopiStore, entry_id: u64, scope: &ExecutionContextScope) {
        let payload = format!("message number {entry_id}");
        let digest = ContentDigest::sha256_of(payload.as_bytes());
        let record = RetentionRecord {
            idempotency_key: IdempotencyKey::new(format!("ret:{entry_id}")).unwrap(),
            exchange_entry_id: entry_id,
            module_id: ModuleId::new("oms/memory-mnemopi").unwrap(),
            session_id: SessionId::new(1),
            branch_id: BranchId::new(1),
            status: RetentionStatus::RetentionRequested,
            payload_ref: BlobRef::new(format!("blob:sha256:{}", digest.as_hex())).unwrap(),
            created_at_unix_ms: entry_id,
            acknowledged_at_unix_ms: None,
        };
        assert!(
            store
                .record_retention_idempotent_with_payload(&record, payload.as_bytes(), scope)
                .unwrap()
        );
    }

    fn prune(store: &MnemopiStore, scope: &ExecutionContextScope, max_records: usize) {
        let mut conn = store.lock().unwrap();
        let tx = conn.transaction().unwrap();
        prune_retained_tx(&tx, &scope_key(scope), max_records).unwrap();
        tx.commit().unwrap();
    }

    #[test]
    fn pruning_keeps_the_newest_message_after_the_clock_was_set_back() {
        let store = MnemopiStore::open_in_memory().unwrap();
        let scope = ExecutionContextScope::UserGlobal;
        retain(&store, 1, &scope);
        store
            .lock()
            .unwrap()
            .execute(
                "UPDATE retention_log SET retained_at_ms = 4000000000000",
                [],
            )
            .unwrap();
        retain(&store, 2, &scope);
        prune(&store, &scope, 1);
        let is_kept = |key: &str| {
            store
                .is_retained(&IdempotencyKey::new(key).unwrap())
                .unwrap()
        };
        assert_eq!((is_kept("ret:1"), is_kept("ret:2")), (false, true));
    }

    #[test]
    fn pruning_removes_the_oldest_message_from_every_table() {
        let store = MnemopiStore::open_in_memory().unwrap();
        let scope = ExecutionContextScope::UserGlobal;
        for entry_id in 1..=3_u64 {
            retain(&store, entry_id, &scope);
        }
        prune(&store, &scope, 2);
        let counts = store.scope_counts(&scope).unwrap();
        assert_eq!(
            (
                counts.retention_log,
                counts.episodic_memory,
                counts.contribution_blobs
            ),
            (2, 2, 2)
        );
        assert_eq!(store.fts_total_count().unwrap(), 2);
        assert!(
            !store
                .is_retained(&IdempotencyKey::new("ret:1").unwrap())
                .unwrap()
        );
    }

    #[test]
    fn pruning_does_not_let_a_forgotten_message_come_back() {
        let store = MnemopiStore::open_in_memory().unwrap();
        let scope = ExecutionContextScope::UserGlobal;
        for entry_id in 1..=3_u64 {
            retain(&store, entry_id, &scope);
        }
        edit_memory(
            &mut store.lock().unwrap(),
            MemoryEditOp::Forget {
                episode_id: episode_id("ret:1"),
            },
        )
        .unwrap();

        prune(&store, &scope, 1);
        let is_kept = |key: &str| {
            store
                .is_retained(&IdempotencyKey::new(key).unwrap())
                .unwrap()
        };
        assert_eq!(
            (is_kept("ret:1"), is_kept("ret:2"), is_kept("ret:3")),
            (true, false, true)
        );
        assert!(
            store
                .get_episode(&episode_id("ret:1"))
                .unwrap()
                .unwrap()
                .forgotten
        );
    }

    #[test]
    fn pruning_keeps_shared_belief_when_another_supporting_episode_survives() {
        use crate::beliefs::{BeliefLedger, BeliefObservation, BeliefStatus, EpisodeBeliefStatus};

        let store = MnemopiStore::open_in_memory().unwrap();
        let scope = ExecutionContextScope::UserGlobal;
        let skey = scope_key(&scope);

        let ep_mysql = store
            .insert_episode(NewEpisodeInput::new(&skey, "Production DB is MySQL"))
            .unwrap();
        let ep_pg = store
            .insert_episode(NewEpisodeInput::new(&skey, "Production DB is PostgreSQL"))
            .unwrap();
        retain(&store, 1, &scope);
        retain(&store, 2, &scope);
        let pruned_ep_id = episode_id("ret:1");

        let b1 = {
            let mut conn = store.lock().unwrap();
            let first = BeliefLedger::observe(
                &mut conn,
                BeliefObservation::new(&skey, "db:engine", "MySQL", &ep_mysql.id),
            )
            .unwrap()
            .belief;
            BeliefLedger::observe(
                &mut conn,
                BeliefObservation::new(&skey, "db:engine", "MySQL", &pruned_ep_id),
            )
            .unwrap();
            BeliefLedger::observe(
                &mut conn,
                BeliefObservation::new(&skey, "db:engine", "PostgreSQL", &ep_pg.id),
            )
            .unwrap();
            first
        };

        prune(&store, &scope, 1);

        let conn = store.lock().unwrap();
        let beliefs = BeliefLedger::list_beliefs(&conn, &skey).unwrap();
        let kept_b1 = beliefs
            .iter()
            .find(|belief| belief.belief_id == b1.belief_id)
            .expect("pruning ret:1 must preserve shared contradicted belief for ep_mysql");
        assert_eq!(kept_b1.status, BeliefStatus::Contradicted);
        assert_eq!(kept_b1.episode_id, ep_mysql.id);

        let projected = BeliefLedger::project_episode_statuses(
            &conn,
            &skey,
            &[ep_mysql.id.clone(), ep_pg.id.clone()],
        )
        .unwrap();
        assert_eq!(
            projected.get(&ep_mysql.id),
            Some(&EpisodeBeliefStatus::Contradicted)
        );
        assert_eq!(projected.get(&ep_pg.id), Some(&EpisodeBeliefStatus::Active));
    }
}
