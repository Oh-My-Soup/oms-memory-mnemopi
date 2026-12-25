//! Database file permissions, schema and migrations.

use std::{
    path::Path,
    sync::{Mutex, PoisonError},
    thread,
    time::{Duration, Instant},
};

use oms_platform_user::private;
use rusqlite::{
    Connection, ErrorCode, OptionalExtension, Transaction, TransactionBehavior, params,
};

use super::{
    embedding::{DEFAULT_EMBEDDING_DIM, EmbeddingFingerprint, encode_f32_blob, hash_ngram_embed},
    error::MnemopiError,
    rows::{now_unix_ms, u64_to_i64},
};

/// How long to wait for a database that another connection has locked.
const BUSY_TIMEOUT: Duration = Duration::from_secs(5);
/// Pause between two attempts to switch a locked database to WAL mode.
const BUSY_PAUSE: Duration = Duration::from_millis(5);

/// Held while [`prepare_private_sqlite_file`] has a database file open. Closing any descriptor of a
/// file drops all POSIX locks that the process holds on it, including those of a SQLite connection
/// that another thread opened in the meantime.
static CREATE_LOCK: Mutex<()> = Mutex::new(());

/// Refuse a symlinked database, and create a missing one for this user alone before SQLite opens
/// it. SQLite itself would create it with the default permissions.
pub(super) fn prepare_private_sqlite_file(path: &Path) -> Result<(), MnemopiError> {
    if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err(MnemopiError::InvalidArgument(format!(
            "refusing to open symlinked SQLite database `{}`",
            path.display()
        )));
    }

    let _guard = CREATE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    // Close the file here, before the guard is released.
    let created = private::create_new_file(path).map(drop);
    match created {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(MnemopiError::Internal(format!(
            "failed to create SQLite database `{}`: {error}",
            path.display()
        ))),
    }
}

/// Restrict a database that already existed, and its WAL and SHM files, to this user.
pub(super) fn harden_sqlite_db_files(path: &Path) -> Result<(), MnemopiError> {
    private::restrict_existing(path).map_err(|error| {
        MnemopiError::Internal(format!(
            "failed to set 0o600 on SQLite database `{}`: {error}",
            path.display()
        ))
    })?;
    for suffix in ["-wal", "-shm"] {
        let mut sidecar = path.as_os_str().to_os_string();
        sidecar.push(suffix);
        let sidecar_path = Path::new(&sidecar);
        if std::fs::symlink_metadata(sidecar_path).is_ok_and(|meta| meta.is_file()) {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "best effort: SQLite may remove a sidecar between the stat and the chmod"
            )]
            let _ = private::restrict_existing(sidecar_path);
        }
    }
    Ok(())
}

/// Older builds logged which exchanges they were given, but not their text.
fn add_retained_text_column(conn: &Connection) -> Result<(), MnemopiError> {
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let has_column: bool = tx.query_row(
        "SELECT EXISTS (
             SELECT 1 FROM pragma_table_info('retention_log') WHERE name = 'retained_text'
         )",
        [],
        |row| row.get(0),
    )?;
    if !has_column {
        tx.execute(
            "ALTER TABLE retention_log ADD COLUMN retained_text TEXT",
            [],
        )?;
    }
    tx.execute(
        "CREATE INDEX IF NOT EXISTS idx_retention_scope
             ON retention_log(scope_key, retained_at_ms)",
        [],
    )?;
    tx.commit()?;
    Ok(())
}

/// Merge the full-text index. FTS5 only marks deleted entries, and this removes their words.
pub(crate) fn merge_fts_index_tx(tx: &Transaction<'_>) -> Result<(), MnemopiError> {
    tx.execute(
        "INSERT INTO fts_episodes (fts_episodes) VALUES ('optimize')",
        [],
    )?;
    Ok(())
}

/// Write the whole WAL back and empty it, so that deleted content is not left in it.
pub(crate) fn truncate_wal(conn: &Connection) -> Result<(), MnemopiError> {
    let busy: i64 = conn.query_row("PRAGMA wal_checkpoint(TRUNCATE);", [], |row| row.get(0))?;
    if busy != 0 {
        return Err(MnemopiError::Internal(
            "the memory was deleted, but another process is reading the database, so old bytes can remain in its write-ahead log until every process has closed it".to_owned(),
        ));
    }
    Ok(())
}

/// Switch the database to WAL mode and return the mode that it has now.
///
/// SQLite does not use its busy timeout for this switch. It fails at once while another connection
/// does the same or closes, so wait here.
fn enable_wal(conn: &Connection) -> rusqlite::Result<String> {
    let start = Instant::now();
    loop {
        match conn.query_row("PRAGMA journal_mode = WAL;", [], |row| row.get(0)) {
            Err(error) if is_locked(&error) && start.elapsed() < BUSY_TIMEOUT => {
                thread::sleep(BUSY_PAUSE);
            }
            switched => return switched,
        }
    }
}

fn is_locked(error: &rusqlite::Error) -> bool {
    matches!(
        error.sqlite_error_code(),
        Some(ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked)
    )
}

pub(super) fn configure_and_init_schema(
    conn: &Connection,
    expect_wal: bool,
) -> Result<(), MnemopiError> {
    let mode = enable_wal(conn)?;
    if expect_wal && !mode.eq_ignore_ascii_case("wal") {
        return Err(MnemopiError::Internal(format!(
            "failed to enable WAL mode; got `{mode}`"
        )));
    }
    conn.execute_batch(
        "PRAGMA synchronous = FULL;
         PRAGMA fullfsync = ON;
         PRAGMA checkpoint_fullfsync = ON;
         PRAGMA foreign_keys = ON;
         PRAGMA secure_delete = ON;
         PRAGMA busy_timeout = 5000;

         BEGIN IMMEDIATE;

         CREATE TABLE IF NOT EXISTS working_memory (
             id              TEXT PRIMARY KEY,
             scope_key       TEXT NOT NULL,
             session_id      TEXT NOT NULL,
             content         TEXT NOT NULL,
             importance      REAL NOT NULL DEFAULT 0.5,
             created_at_ms   INTEGER NOT NULL,
             consolidated    INTEGER NOT NULL DEFAULT 0,
             placement       TEXT NOT NULL DEFAULT 'turn_local_recall',
             metadata_json   TEXT NOT NULL DEFAULT '{}',
             embedding_blob  BLOB NOT NULL,
             binary_vec      BLOB NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_working_scope
             ON working_memory(scope_key, consolidated, created_at_ms);

         CREATE TABLE IF NOT EXISTS episodic_memory (
             id                TEXT PRIMARY KEY,
             scope_key         TEXT NOT NULL,
             content           TEXT NOT NULL,
             tier              TEXT NOT NULL DEFAULT 'episodic',
             importance        REAL NOT NULL DEFAULT 0.5,
             created_at_ms     INTEGER NOT NULL,
             last_accessed_ms  INTEGER NOT NULL,
             access_count      INTEGER NOT NULL DEFAULT 0,
             embedding_blob    BLOB NOT NULL,
             binary_vec        BLOB NOT NULL,
             forgotten         INTEGER NOT NULL DEFAULT 0,
             invalidated       INTEGER NOT NULL DEFAULT 0,
             placement         TEXT NOT NULL DEFAULT 'turn_local_recall',
             content_digest    TEXT NOT NULL,
             blob_ref          TEXT NOT NULL,
             metadata_json     TEXT NOT NULL DEFAULT '{}'
         );
         CREATE INDEX IF NOT EXISTS idx_episodic_scope
             ON episodic_memory(scope_key, forgotten, invalidated, created_at_ms DESC);

         CREATE VIRTUAL TABLE IF NOT EXISTS fts_episodes USING fts5(
             episode_id UNINDEXED,
             content,
             tokenize='porter unicode61'
         );

         CREATE TABLE IF NOT EXISTS facts (
             id             INTEGER PRIMARY KEY AUTOINCREMENT,
             scope_key      TEXT NOT NULL,
             episode_id     TEXT NOT NULL,
             subject        TEXT NOT NULL,
             predicate      TEXT NOT NULL,
             object         TEXT NOT NULL,
             confidence     REAL NOT NULL DEFAULT 0.8,
             created_at_ms  INTEGER NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_facts_scope_subject
             ON facts(scope_key, lower(subject));
         CREATE INDEX IF NOT EXISTS idx_facts_episode
             ON facts(episode_id);

         CREATE TABLE IF NOT EXISTS triples (
             id             INTEGER PRIMARY KEY AUTOINCREMENT,
             scope_key      TEXT NOT NULL,
             episode_id     TEXT NOT NULL,
             subject        TEXT NOT NULL,
             predicate      TEXT NOT NULL,
             object         TEXT NOT NULL,
             weight         REAL NOT NULL DEFAULT 1.0,
             created_at_ms  INTEGER NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_triples_scope_subject
             ON triples(scope_key, lower(subject));
         CREATE INDEX IF NOT EXISTS idx_triples_scope_object
             ON triples(scope_key, lower(object));
         CREATE INDEX IF NOT EXISTS idx_triples_episode
             ON triples(episode_id);

         CREATE TABLE IF NOT EXISTS belief_ledger (
             belief_id                 TEXT PRIMARY KEY,
             scope_key                 TEXT NOT NULL,
             claim_key                 TEXT NOT NULL,
             stance                    TEXT NOT NULL,
             evidence_digest           TEXT NOT NULL,
             status                    TEXT NOT NULL,
             superseded_by             TEXT,
             supporting_episodes_json  TEXT NOT NULL DEFAULT '[]',
             episode_id                TEXT NOT NULL,
             surprise_score            REAL NOT NULL DEFAULT 0.0,
             confidence                REAL NOT NULL DEFAULT 0.5,
             authority                 TEXT NOT NULL DEFAULT 'user',
             is_correction             INTEGER NOT NULL DEFAULT 0,
             created_at_ms             INTEGER NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_belief_scope_claim
             ON belief_ledger(scope_key, claim_key, status);
         CREATE INDEX IF NOT EXISTS idx_belief_episode
             ON belief_ledger(scope_key, episode_id);

         CREATE TABLE IF NOT EXISTS reward_ledger (
             episode_id     TEXT PRIMARY KEY,
             scope_key      TEXT NOT NULL,
             successes      INTEGER NOT NULL DEFAULT 0,
             trials         INTEGER NOT NULL DEFAULT 0,
             updated_at_ms  INTEGER NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_reward_scope
             ON reward_ledger(scope_key);

         CREATE TABLE IF NOT EXISTS retention_log (
             idempotency_key    TEXT PRIMARY KEY,
             scope_key          TEXT NOT NULL,
             session_id         INTEGER NOT NULL,
             branch_id          INTEGER NOT NULL,
             exchange_entry_id  INTEGER NOT NULL,
             module_id          TEXT NOT NULL,
             payload_ref        TEXT NOT NULL,
             record_json        TEXT NOT NULL,
             retained_at_ms     INTEGER NOT NULL,
             retained_text      TEXT
         );
         CREATE INDEX IF NOT EXISTS idx_retention_session
             ON retention_log(session_id, branch_id);

         CREATE TABLE IF NOT EXISTS deleted_scopes (
             scope_key      TEXT PRIMARY KEY,
             scope_json     TEXT NOT NULL,
             deleted_at_ms  INTEGER NOT NULL
         );

         -- Unlike `deleted_scopes`, a row stays when the scope gets new content. It keeps
         -- exchanges from before the deletion out, which can still be on their way.
         CREATE TABLE IF NOT EXISTS scope_erasures (
             scope_key      TEXT PRIMARY KEY,
             erased_at_ms   INTEGER NOT NULL
         );

         -- Active embedding provider/model/dimension fingerprint persisted across restarts
         -- so provider/model/dimension changes cleanly trigger re-indexing.
         CREATE TABLE IF NOT EXISTS embedding_metadata (
             singleton_key       TEXT PRIMARY KEY CHECK (singleton_key = 'active'),
             provider_id         TEXT NOT NULL,
             model_id            TEXT NOT NULL,
             dimensions          INTEGER NOT NULL,
             fingerprint_sha256  TEXT NOT NULL,
             updated_at_ms       INTEGER NOT NULL
         );

         COMMIT;",
    )?;
    create_blob_table(conn)?;
    add_retained_text_column(conn)?;
    keep_one_active_belief(conn)?;
    add_embedding_metadata_columns(conn)
}

/// Add additive embedding fingerprint columns to `episodic_memory` on pre-existing databases
/// that lack them, and backfill deterministic fingerprints from stored `embedding_blob` byte
/// lengths.
fn add_embedding_metadata_columns(conn: &Connection) -> Result<(), MnemopiError> {
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let columns = tx
        .prepare("PRAGMA table_info(episodic_memory)")?
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<Result<Vec<_>, _>>()?;
    let has_column = |name: &str| columns.iter().any(|column| column == name);

    if !has_column("embedding_provider") {
        tx.execute(
            "ALTER TABLE episodic_memory ADD COLUMN embedding_provider TEXT NOT NULL DEFAULT 'hash-ngram:v1'",
            [],
        )?;
    }
    if !has_column("embedding_model") {
        tx.execute(
            "ALTER TABLE episodic_memory ADD COLUMN embedding_model TEXT NOT NULL DEFAULT 'hash-ngram-128'",
            [],
        )?;
    }
    if !has_column("embedding_dim") {
        tx.execute(
            "ALTER TABLE episodic_memory ADD COLUMN embedding_dim INTEGER NOT NULL DEFAULT 128",
            [],
        )?;
    }
    if !has_column("embedding_fingerprint") {
        tx.execute(
            "ALTER TABLE episodic_memory ADD COLUMN embedding_fingerprint TEXT NOT NULL DEFAULT ''",
            [],
        )?;
    }

    let default_fp = EmbeddingFingerprint::hash_ngram(DEFAULT_EMBEDDING_DIM);
    let default_dim_i64 = i64::try_from(DEFAULT_EMBEDDING_DIM).unwrap_or(128);
    let missing_rows: Vec<(String, i64)> = {
        let mut stmt = tx.prepare(
            "SELECT id, LENGTH(embedding_blob) / 4
             FROM episodic_memory
             WHERE embedding_fingerprint = ''",
        )?;
        let rows = stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?;
        rows.collect::<Result<Vec<_>, _>>()?
    };

    for (episode_id, raw_dim) in missing_rows {
        let dim = usize::try_from(raw_dim).unwrap_or(0);
        let fp = if raw_dim == default_dim_i64 {
            default_fp.clone()
        } else {
            EmbeddingFingerprint::external(dim)
        };
        let dim_i64 = i64::try_from(fp.dimensions).unwrap_or(0);
        tx.execute(
            "UPDATE episodic_memory
             SET embedding_provider = ?1,
                 embedding_model = ?2,
                 embedding_dim = ?3,
                 embedding_fingerprint = ?4
             WHERE id = ?5",
            params![
                fp.provider_id,
                fp.model_id,
                dim_i64,
                fp.fingerprint_sha256,
                episode_id,
            ],
        )?;
    }

    tx.execute(
        "CREATE INDEX IF NOT EXISTS idx_episodic_embedding_fp
             ON episodic_memory(scope_key, embedding_fingerprint)",
        [],
    )?;

    // Add per-row embedding provenance columns to `working_memory` so consolidation preserves
    // each staged item's true vector fingerprint instead of mis-stamping pre-existing or
    // concurrently-staged rows.
    let wm_columns = tx
        .prepare("PRAGMA table_info(working_memory)")?
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<Result<Vec<_>, _>>()?;
    let wm_has_column = |name: &str| wm_columns.iter().any(|column| column == name);

    if !wm_has_column("embedding_provider") {
        tx.execute(
            "ALTER TABLE working_memory ADD COLUMN embedding_provider TEXT NOT NULL DEFAULT 'hash-ngram:v1'",
            [],
        )?;
    }
    if !wm_has_column("embedding_model") {
        tx.execute(
            "ALTER TABLE working_memory ADD COLUMN embedding_model TEXT NOT NULL DEFAULT 'hash-ngram-128'",
            [],
        )?;
    }
    if !wm_has_column("embedding_dim") {
        tx.execute(
            "ALTER TABLE working_memory ADD COLUMN embedding_dim INTEGER NOT NULL DEFAULT 128",
            [],
        )?;
    }
    if !wm_has_column("embedding_fingerprint") {
        tx.execute(
            "ALTER TABLE working_memory ADD COLUMN embedding_fingerprint TEXT NOT NULL DEFAULT ''",
            [],
        )?;
    }

    let missing_wm_rows: Vec<(String, String, Vec<u8>)> = {
        let mut stmt = tx.prepare(
            "SELECT id, content, embedding_blob
             FROM working_memory
             WHERE embedding_fingerprint = ''",
        )?;
        let rows = stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
        rows.collect::<Result<Vec<_>, _>>()?
    };

    for (wm_id, content, emb_blob) in missing_wm_rows {
        let expected_hash_blob =
            encode_f32_blob(&hash_ngram_embed(&content, DEFAULT_EMBEDDING_DIM));
        let fp = if emb_blob == expected_hash_blob {
            default_fp.clone()
        } else {
            EmbeddingFingerprint::external(emb_blob.len() / 4)
        };
        let dim_i64 = i64::try_from(fp.dimensions).unwrap_or(0);
        tx.execute(
            "UPDATE working_memory
             SET embedding_provider = ?1,
                 embedding_model = ?2,
                 embedding_dim = ?3,
                 embedding_fingerprint = ?4
             WHERE id = ?5",
            params![
                fp.provider_id,
                fp.model_id,
                dim_i64,
                fp.fingerprint_sha256,
                wm_id,
            ],
        )?;
    }

    // Seed `embedding_metadata` when upgrading an existing database that already contains active
    // episodes so the first provider switch accurately reports model_changed / dimension_changed.
    let has_active_meta: bool = tx.query_row(
        "SELECT EXISTS (SELECT 1 FROM embedding_metadata WHERE singleton_key = 'active')",
        [],
        |row| row.get(0),
    )?;
    if !has_active_meta {
        let dominant_fp: Option<(String, String, i64, String)> = tx
            .query_row(
                "SELECT embedding_provider, embedding_model, embedding_dim, embedding_fingerprint
                 FROM episodic_memory
                 WHERE forgotten = 0
                   AND invalidated = 0
                   AND embedding_fingerprint != ''
                 GROUP BY embedding_provider, embedding_model, embedding_dim, embedding_fingerprint
                 ORDER BY COUNT(*) DESC, MAX(created_at_ms) DESC, embedding_fingerprint ASC
                 LIMIT 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .optional()?;
        if let Some((provider_id, model_id, dim_i64, fingerprint_sha256)) = dominant_fp {
            let ts_i64 = u64_to_i64(now_unix_ms(), "updated_at_ms")?;
            tx.execute(
                "INSERT OR IGNORE INTO embedding_metadata
                    (singleton_key, provider_id, model_id, dimensions, fingerprint_sha256, updated_at_ms)
                 VALUES ('active', ?1, ?2, ?3, ?4, ?5)",
                params![provider_id, model_id, dim_i64, fingerprint_sha256, ts_i64],
            )?;
        }
    }

    tx.commit()?;
    Ok(())
}

/// Create the table of the texts that prompts get. In the first build a text belonged to one scope
/// only, so give each scope that uses it a copy. Otherwise one scope would delete it for all.
fn create_blob_table(conn: &Connection) -> Result<(), MnemopiError> {
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let is_shared: bool = tx.query_row(
        "SELECT EXISTS (
             SELECT 1 FROM pragma_table_info('contribution_blobs')
             WHERE name = 'scope_key' AND pk = 0
         )",
        [],
        |row| row.get(0),
    )?;
    if is_shared {
        tx.execute_batch("ALTER TABLE contribution_blobs RENAME TO shared_blobs;")?;
    }

    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS contribution_blobs (
             scope_key   TEXT NOT NULL,
             blob_ref    TEXT NOT NULL,
             sha256_hex  TEXT NOT NULL,
             bytes       BLOB NOT NULL,
             PRIMARY KEY (scope_key, blob_ref)
         );",
    )?;
    if is_shared {
        tx.execute_batch(
            "INSERT INTO contribution_blobs (scope_key, blob_ref, sha256_hex, bytes)
             SELECT scope_key, blob_ref, sha256_hex, bytes FROM shared_blobs;

             INSERT OR IGNORE INTO contribution_blobs (scope_key, blob_ref, sha256_hex, bytes)
             SELECT e.scope_key, b.blob_ref, b.sha256_hex, b.bytes
             FROM episodic_memory e
             JOIN shared_blobs b ON b.blob_ref = e.blob_ref
             WHERE e.forgotten = 0;

             DROP TABLE shared_blobs;",
        )?;
    }

    tx.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_blobs_scope
             ON contribution_blobs(scope_key);
         CREATE INDEX IF NOT EXISTS idx_blobs_ref
             ON contribution_blobs(blob_ref);",
    )?;
    tx.commit()?;
    Ok(())
}

/// Bring the beliefs of older builds up to date: add the columns that they lack, write each status
/// in one spelling, and allow one active belief for a claim. Of several active ones the newest stays.
///
/// All of it is one transaction, because two processes can open an old database at the same time.
fn keep_one_active_belief(conn: &Connection) -> Result<(), MnemopiError> {
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let columns = tx
        .prepare("PRAGMA table_info(belief_ledger)")?
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<Result<Vec<_>, _>>()?;
    let has_column = |name: &str| columns.iter().any(|column| column == name);
    if !has_column("superseded_by") {
        tx.execute(
            "ALTER TABLE belief_ledger ADD COLUMN superseded_by TEXT",
            [],
        )?;
    }
    if !has_column("supporting_episodes_json") {
        tx.execute(
            "ALTER TABLE belief_ledger ADD COLUMN supporting_episodes_json TEXT NOT NULL DEFAULT '[]'",
            [],
        )?;
    }
    tx.execute_batch(
        "UPDATE belief_ledger
         SET status = 'Active'
         WHERE lower(status) = 'active' AND status != 'Active';

         UPDATE belief_ledger
         SET status = 'Superseded'
         WHERE lower(status) = 'superseded' AND status != 'Superseded';

         UPDATE belief_ledger
         SET status = 'Contradicted'
         WHERE lower(status) = 'contradicted' AND status != 'Contradicted';

         UPDATE belief_ledger
         SET status = 'Superseded',
             superseded_by = COALESCE(
                 superseded_by,
                 (SELECT k.belief_id
                  FROM belief_ledger k
                  WHERE k.scope_key = belief_ledger.scope_key
                    AND k.claim_key = belief_ledger.claim_key
                    AND lower(k.status) = 'active'
                  ORDER BY k.created_at_ms DESC, k.rowid DESC
                  LIMIT 1)
             )
         WHERE lower(status) = 'active'
           AND EXISTS (
               SELECT 1
               FROM belief_ledger newer
               WHERE newer.scope_key = belief_ledger.scope_key
                 AND newer.claim_key = belief_ledger.claim_key
                 AND lower(newer.status) = 'active'
                 AND (
                     newer.created_at_ms > belief_ledger.created_at_ms
                     OR (newer.created_at_ms = belief_ledger.created_at_ms
                         AND newer.rowid > belief_ledger.rowid)
                 )
           );

         CREATE UNIQUE INDEX IF NOT EXISTS idx_beliefs_single_active
             ON belief_ledger(scope_key, claim_key)
             WHERE lower(status) = 'active';",
    )?;
    tx.commit()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    static IS_WAITING: AtomicBool = AtomicBool::new(false);

    fn wait_for_lock(_attempts: i32) -> bool {
        IS_WAITING.store(true, Ordering::SeqCst);
        thread::sleep(Duration::from_millis(1));
        true
    }

    /// Another process adds the missing columns while this one waits to do the same.
    #[test]
    fn an_old_database_can_be_upgraded_by_two_processes_at_once() {
        let path = std::env::temp_dir().join(format!(
            "oms-mnemopi-upgrade-{}.sqlite",
            uuid::Uuid::new_v4().simple()
        ));
        let first = Connection::open(&path).unwrap();
        configure_and_init_schema(&first, true).unwrap();
        first
            .execute_batch(
                "ALTER TABLE belief_ledger DROP COLUMN superseded_by;
                 ALTER TABLE belief_ledger DROP COLUMN supporting_episodes_json;",
            )
            .unwrap();
        let mut second = Connection::open(&path).unwrap();
        second.busy_handler(Some(wait_for_lock)).unwrap();

        first
            .execute_batch(
                "BEGIN IMMEDIATE;
                 ALTER TABLE belief_ledger ADD COLUMN superseded_by TEXT;
                 ALTER TABLE belief_ledger
                     ADD COLUMN supporting_episodes_json TEXT NOT NULL DEFAULT '[]';",
            )
            .unwrap();
        let upgrade = thread::spawn(move || keep_one_active_belief(&second));
        while !IS_WAITING.load(Ordering::SeqCst) && !upgrade.is_finished() {
            thread::sleep(Duration::from_millis(1));
        }
        first.execute_batch("COMMIT;").unwrap();
        upgrade.join().unwrap().unwrap();

        drop(first);
        std::fs::remove_file(&path).unwrap();
    }
}
