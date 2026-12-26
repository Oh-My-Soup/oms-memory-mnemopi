//! [`MnemopiStore`]: opening the database, episodes, facts, triples, blobs and scope deletion.

use std::{
    path::Path,
    sync::{Arc, Mutex, MutexGuard},
};

use oms_contracts::{BlobRef, ExecutionContextScope};
use oms_platform_user::private;
use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use sha2::{Digest, Sha256};

use super::{
    embedding::EmbeddingFingerprint,
    error::MnemopiError,
    records::{Episode, FactRecord, NewEpisodeInput, ScopeTableCounts, TripleRecord},
    retention::remove_retained_of_branch_tx,
    rows::{
        get_episode_conn, insert_episode_conn, insert_episode_tx_with_fingerprint,
        insert_fact_conn, insert_triple_conn, map_episode_row, now_unix_ms,
        read_active_embedding_fingerprint, u64_to_i64, write_active_embedding_fingerprint_tx,
    },
    schema::{
        configure_and_init_schema, harden_sqlite_db_files, merge_fts_index_tx,
        prepare_private_sqlite_file, truncate_wal,
    },
    scope::scope_key,
};
use crate::beliefs::BeliefLedger;

/// Thread-safe SQLite WAL + FTS5 backing store for `oms-memory-mnemopi`.
#[derive(Clone)]
pub struct MnemopiStore {
    conn: Arc<Mutex<Connection>>,
}

impl std::fmt::Debug for MnemopiStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MnemopiStore").finish_non_exhaustive()
    }
}

impl MnemopiStore {
    /// Open or create a file-backed SQLite WAL + FTS5 store.
    ///
    /// Only this user can open the database file, and a symlinked path is refused.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, MnemopiError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() && !parent.is_dir() {
                private::create_dir_all(parent)?;
            }
        }
        prepare_private_sqlite_file(path)?;
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        configure_and_init_schema(&conn, true)?;
        harden_sqlite_db_files(path)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Open an isolated in-memory SQLite + FTS5 store (ideal for tests and ephemeral runs).
    pub fn open_in_memory() -> Result<Self, MnemopiError> {
        let conn = Connection::open_in_memory()?;
        configure_and_init_schema(&conn, false)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Lock the guarded SQLite connection.
    pub fn lock(&self) -> Result<MutexGuard<'_, Connection>, MnemopiError> {
        self.conn
            .lock()
            .map_err(|_| MnemopiError::Internal("mnemopi sqlite mutex poisoned".to_owned()))
    }

    /// Insert an episode directly into `episodic_memory`, `fts_episodes`, and `contribution_blobs`.
    pub fn insert_episode(&self, input: NewEpisodeInput) -> Result<Episode, MnemopiError> {
        let mut conn = self.lock()?;
        insert_episode_conn(&mut conn, input)
    }

    /// Insert an episode together with an explicit [`EmbeddingFingerprint`] recorded in SQLite.
    pub fn insert_episode_with_fingerprint(
        &self,
        input: NewEpisodeInput,
        fingerprint: &EmbeddingFingerprint,
    ) -> Result<Episode, MnemopiError> {
        let mut conn = self.lock()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let episode = insert_episode_tx_with_fingerprint(&tx, input, None, Some(fingerprint))?;
        tx.commit()?;
        Ok(episode)
    }

    /// Return the currently persisted active [`EmbeddingFingerprint`] from `embedding_metadata`.
    pub fn active_embedding_fingerprint(
        &self,
    ) -> Result<Option<EmbeddingFingerprint>, MnemopiError> {
        let conn = self.lock()?;
        read_active_embedding_fingerprint(&conn)
    }

    /// Record the active [`EmbeddingFingerprint`] in `embedding_metadata`.
    pub fn set_active_embedding_fingerprint(
        &self,
        fingerprint: &EmbeddingFingerprint,
    ) -> Result<(), MnemopiError> {
        let mut conn = self.lock()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        write_active_embedding_fingerprint_tx(&tx, fingerprint, now_unix_ms())?;
        tx.commit()?;
        Ok(())
    }

    /// Fetch a single episode by `episode_id`.
    pub fn get_episode(&self, episode_id: &str) -> Result<Option<Episode>, MnemopiError> {
        let conn = self.lock()?;
        get_episode_conn(&conn, episode_id)
    }

    /// List episodes for `scope_key`. If `include_inactive` is false, excludes forgotten/invalidated rows.
    pub fn list_episodes(
        &self,
        scope_key: &str,
        include_inactive: bool,
    ) -> Result<Vec<Episode>, MnemopiError> {
        let conn = self.lock()?;
        let sql = if include_inactive {
            "SELECT id, scope_key, content, tier, importance, created_at_ms, last_accessed_ms,
                    access_count, embedding_blob, binary_vec, forgotten, invalidated, placement,
                    content_digest, blob_ref, metadata_json
             FROM episodic_memory
             WHERE scope_key = ?1
             ORDER BY created_at_ms DESC, id ASC"
        } else {
            "SELECT id, scope_key, content, tier, importance, created_at_ms, last_accessed_ms,
                    access_count, embedding_blob, binary_vec, forgotten, invalidated, placement,
                    content_digest, blob_ref, metadata_json
             FROM episodic_memory
             WHERE scope_key = ?1 AND forgotten = 0 AND invalidated = 0
             ORDER BY created_at_ms DESC, id ASC"
        };
        let mut stmt = conn.prepare(sql)?;
        let rows = stmt.query_map(params![scope_key], map_episode_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Insert a structured fact linked to `episode_id` and `scope_key`.
    pub fn insert_fact(
        &self,
        scope_key: &str,
        episode_id: &str,
        subject: &str,
        predicate: &str,
        object: &str,
        confidence: f64,
    ) -> Result<FactRecord, MnemopiError> {
        let conn = self.lock()?;
        insert_fact_conn(
            &conn,
            scope_key,
            episode_id,
            subject,
            predicate,
            object,
            confidence,
            now_unix_ms(),
        )
    }

    /// Insert an entity triple `(subject, predicate, object)` linked to `episode_id` and `scope_key`.
    pub fn insert_triple(
        &self,
        scope_key: &str,
        episode_id: &str,
        subject: &str,
        predicate: &str,
        object: &str,
        weight: f64,
    ) -> Result<TripleRecord, MnemopiError> {
        let conn = self.lock()?;
        insert_triple_conn(
            &conn,
            scope_key,
            episode_id,
            subject,
            predicate,
            object,
            weight,
            now_unix_ms(),
        )
    }

    /// List all structured facts for `scope_key`.
    pub fn list_facts(&self, scope_key: &str) -> Result<Vec<FactRecord>, MnemopiError> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT id, scope_key, episode_id, subject, predicate, object, confidence, created_at_ms
             FROM facts WHERE scope_key = ?1 ORDER BY id ASC",
        )?;
        let rows = stmt.query_map(params![scope_key], |row| {
            Ok(FactRecord {
                id: row.get(0)?,
                scope_key: row.get(1)?,
                episode_id: row.get(2)?,
                subject: row.get(3)?,
                predicate: row.get(4)?,
                object: row.get(5)?,
                confidence: row.get(6)?,
                created_at_ms: u64::try_from(row.get::<_, i64>(7)?).unwrap_or(0),
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// List all triples for `scope_key`.
    pub fn list_triples(&self, scope_key: &str) -> Result<Vec<TripleRecord>, MnemopiError> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT id, scope_key, episode_id, subject, predicate, object, weight, created_at_ms
             FROM triples WHERE scope_key = ?1 ORDER BY id ASC",
        )?;
        let rows = stmt.query_map(params![scope_key], |row| {
            Ok(TripleRecord {
                id: row.get(0)?,
                scope_key: row.get(1)?,
                episode_id: row.get(2)?,
                subject: row.get(3)?,
                predicate: row.get(4)?,
                object: row.get(5)?,
                weight: row.get(6)?,
                created_at_ms: u64::try_from(row.get::<_, i64>(7)?).unwrap_or(0),
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Load the stored content bytes for a contribution `BlobRef`, validating its SHA-256 digest.
    pub fn load_contribution_bytes(&self, blob_ref: &BlobRef) -> Result<Vec<u8>, MnemopiError> {
        let conn = self.lock()?;
        let row: Option<(String, Vec<u8>)> = conn
            .query_row(
                "SELECT sha256_hex, bytes FROM contribution_blobs WHERE blob_ref = ?1 LIMIT 1",
                params![blob_ref.as_str()],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let (stored_hex, bytes) = row.ok_or_else(|| {
            MnemopiError::NotFound(format!("contribution blob `{blob_ref}` not found"))
        })?;
        let actual_hex = hex::encode(Sha256::digest(&bytes));
        if actual_hex != stored_hex {
            return Err(MnemopiError::Internal(format!(
                "contribution blob integrity mismatch for `{blob_ref}`"
            )));
        }
        Ok(bytes)
    }

    /// Load the stored content bytes for a contribution `BlobRef` strictly scoped to `scope`,
    /// validating its SHA-256 digest.
    pub fn load_contribution_bytes_scoped(
        &self,
        scope: &ExecutionContextScope,
        blob_ref: &BlobRef,
    ) -> Result<Vec<u8>, MnemopiError> {
        self.load_contribution_bytes_for_scope_key(&scope_key(scope), blob_ref)
    }

    /// Load the stored content bytes for a contribution `BlobRef` strictly scoped to `scope_key`,
    /// validating its SHA-256 digest.
    pub fn load_contribution_bytes_for_scope_key(
        &self,
        scope_key: &str,
        blob_ref: &BlobRef,
    ) -> Result<Vec<u8>, MnemopiError> {
        let conn = self.lock()?;
        let row: Option<(String, Vec<u8>)> = conn
            .query_row(
                "SELECT sha256_hex, bytes
                 FROM contribution_blobs
                 WHERE scope_key = ?1 AND blob_ref = ?2",
                params![scope_key, blob_ref.as_str()],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let (stored_hex, bytes) = row.ok_or_else(|| {
            MnemopiError::NotFound(format!(
                "contribution blob `{blob_ref}` not found in scope `{scope_key}`"
            ))
        })?;
        let actual_hex = hex::encode(Sha256::digest(&bytes));
        if actual_hex != stored_hex {
            return Err(MnemopiError::Internal(format!(
                "contribution blob integrity mismatch for `{blob_ref}`"
            )));
        }
        Ok(bytes)
    }

    /// Hard-delete ALL rows across EVERY table (including `fts_episodes`) for `scope`, and remove
    /// their bytes from the index and the write-ahead log.
    pub fn delete_scope_hard(&self, scope: &ExecutionContextScope) -> Result<(), MnemopiError> {
        let skey = scope_key(scope);
        let scope_json = serde_json::to_string(scope)?;
        let now_i64 = u64_to_i64(now_unix_ms(), "deleted_at_ms")?;

        let mut conn = self.lock()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        // 1. Delete FTS5 index entries for all episodes in this scope BEFORE deleting episodic_memory.
        tx.execute(
            "DELETE FROM fts_episodes
             WHERE episode_id IN (SELECT id FROM episodic_memory WHERE scope_key = ?1)",
            params![skey],
        )?;

        // 2. Hard-delete from all dependent tables for this scope.
        tx.execute(
            "DELETE FROM reward_ledger WHERE scope_key = ?1",
            params![skey],
        )?;
        tx.execute(
            "DELETE FROM belief_ledger WHERE scope_key = ?1",
            params![skey],
        )?;
        // Beliefs of other scopes can cite episodes of this one.
        let episode_ids: Vec<String> = tx
            .prepare("SELECT id FROM episodic_memory WHERE scope_key = ?1")?
            .query_map(params![skey], |row| row.get(0))?
            .collect::<Result<_, _>>()?;
        BeliefLedger::remove_episodes_tx(&tx, &episode_ids)?;
        tx.execute("DELETE FROM triples WHERE scope_key = ?1", params![skey])?;
        tx.execute("DELETE FROM facts WHERE scope_key = ?1", params![skey])?;
        tx.execute(
            "DELETE FROM episodic_memory WHERE scope_key = ?1",
            params![skey],
        )?;
        tx.execute(
            "DELETE FROM working_memory WHERE scope_key = ?1",
            params![skey],
        )?;
        tx.execute(
            "DELETE FROM contribution_blobs WHERE scope_key = ?1",
            params![skey],
        )?;
        tx.execute(
            "DELETE FROM retention_log WHERE scope_key = ?1",
            params![skey],
        )?;

        if let ExecutionContextScope::Session {
            session_id,
            branch_id,
        } = scope
        {
            let sid_i64 = u64_to_i64(session_id.as_u64(), "session_id")?;
            let bid_i64 = u64_to_i64(branch_id.as_u64(), "branch_id")?;
            remove_retained_of_branch_tx(&tx, sid_i64, bid_i64)?;
        }

        // 3. Record deletion tombstone.
        tx.execute(
            "INSERT INTO deleted_scopes (scope_key, scope_json, deleted_at_ms)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(scope_key) DO UPDATE SET deleted_at_ms = excluded.deleted_at_ms",
            params![skey, scope_json, now_i64],
        )?;
        // The clock can have been set back since the last deletion, which must stay in force.
        tx.execute(
            "INSERT INTO scope_erasures (scope_key, erased_at_ms) VALUES (?1, ?2)
             ON CONFLICT(scope_key) DO UPDATE
                 SET erased_at_ms = MAX(scope_erasures.erased_at_ms, excluded.erased_at_ms)",
            params![skey, now_i64],
        )?;
        merge_fts_index_tx(&tx)?;

        tx.commit()?;
        truncate_wal(&conn)
    }

    /// Return whether a scope currently has a deletion tombstone.
    pub fn is_scope_deleted(&self, scope: &ExecutionContextScope) -> Result<bool, MnemopiError> {
        let skey = scope_key(scope);
        let conn = self.lock()?;
        let found: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM deleted_scopes WHERE scope_key = ?1",
                params![skey],
                |row| row.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    /// Inspect row counts across every table for `scope` (plus matching FTS5 entries).
    pub fn scope_counts(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<ScopeTableCounts, MnemopiError> {
        self.scope_counts_for_key(&scope_key(scope))
    }

    /// Inspect row counts across every table for a raw `scope_key`.
    pub fn scope_counts_for_key(&self, skey: &str) -> Result<ScopeTableCounts, MnemopiError> {
        let conn = self.lock()?;
        let count_where = |table: &str| -> Result<usize, MnemopiError> {
            let sql = format!("SELECT COUNT(*) FROM {table} WHERE scope_key = ?1");
            let count: i64 = conn.query_row(&sql, params![skey], |row| row.get(0))?;
            Ok(usize::try_from(count).unwrap_or(0))
        };
        let fts_count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM fts_episodes f
             JOIN episodic_memory e ON e.id = f.episode_id
             WHERE e.scope_key = ?1",
            params![skey],
            |row| row.get(0),
        )?;

        Ok(ScopeTableCounts {
            working_memory: count_where("working_memory")?,
            episodic_memory: count_where("episodic_memory")?,
            fts_episodes: usize::try_from(fts_count).unwrap_or(0),
            facts: count_where("facts")?,
            triples: count_where("triples")?,
            belief_ledger: count_where("belief_ledger")?,
            reward_ledger: count_where("reward_ledger")?,
            contribution_blobs: count_where("contribution_blobs")?,
            retention_log: count_where("retention_log")?,
        })
    }

    /// Total number of rows currently indexed in `fts_episodes` across all scopes.
    pub fn fts_total_count(&self) -> Result<usize, MnemopiError> {
        let conn = self.lock()?;
        let count: i64 =
            conn.query_row("SELECT COUNT(*) FROM fts_episodes", [], |row| row.get(0))?;
        Ok(usize::try_from(count).unwrap_or(0))
    }
}
