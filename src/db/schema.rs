//! Database file permissions, schema and migrations.

use std::{
    path::Path,
    sync::{Mutex, PoisonError},
};

use rusqlite::{Connection, Transaction, TransactionBehavior};

use super::error::MnemopiError;

/// Held while [`prepare_private_sqlite_file`] has a database file open. Closing any descriptor of a
/// file drops all POSIX locks that the process holds on it, including those of a SQLite connection
/// that another thread opened in the meantime.
static CREATE_LOCK: Mutex<()> = Mutex::new(());

/// Refuse a symlinked database, and create a missing one with mode `0o600` before SQLite opens it.
/// SQLite itself would create it with the umask permissions.
pub(super) fn prepare_private_sqlite_file(path: &Path) -> Result<(), MnemopiError> {
    if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err(MnemopiError::InvalidArgument(format!(
            "refusing to open symlinked SQLite database `{}`",
            path.display()
        )));
    }

    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let _guard = CREATE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    // Close the file here, before the guard is released.
    let created = options.open(path).map(drop);
    match created {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(MnemopiError::Internal(format!(
            "failed to create SQLite database `{}`: {error}",
            path.display()
        ))),
    }
}

/// Set mode `0o600` on a database that already existed, and on its WAL and SHM files.
pub(super) fn harden_sqlite_db_files(path: &Path) -> Result<(), MnemopiError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).map_err(
            |error| {
                MnemopiError::Internal(format!(
                    "failed to set 0o600 on SQLite database `{}`: {error}",
                    path.display()
                ))
            },
        )?;
        for suffix in ["-wal", "-shm"] {
            let mut sidecar = path.as_os_str().to_os_string();
            sidecar.push(suffix);
            let sidecar_path = Path::new(&sidecar);
            if std::fs::symlink_metadata(sidecar_path).is_ok_and(|meta| meta.is_file()) {
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "best effort: SQLite may remove a sidecar between the stat and the chmod"
                )]
                let _ =
                    std::fs::set_permissions(sidecar_path, std::fs::Permissions::from_mode(0o600));
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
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

/// Write the whole WAL back and empty it, so that deleted content is not left in it.
pub(super) fn truncate_wal(conn: &Connection) -> Result<(), MnemopiError> {
    let busy: i64 = conn.query_row("PRAGMA wal_checkpoint(TRUNCATE);", [], |row| row.get(0))?;
    if busy != 0 {
        return Err(MnemopiError::Internal(
            "the memory was deleted, but another process is reading the database, so old bytes can remain in its write-ahead log; delete the scope again".to_owned(),
        ));
    }
    Ok(())
}

pub(super) fn configure_and_init_schema(
    conn: &Connection,
    expect_wal: bool,
) -> Result<(), MnemopiError> {
    let mode: String = conn.query_row("PRAGMA journal_mode = WAL;", [], |row| row.get(0))?;
    if expect_wal && !mode.eq_ignore_ascii_case("wal") {
        return Err(MnemopiError::Internal(format!(
            "failed to enable WAL mode; got `{mode}`"
        )));
    }
    conn.execute_batch(
        "PRAGMA synchronous = FULL;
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

         CREATE TABLE IF NOT EXISTS contribution_blobs (
             scope_key   TEXT NOT NULL,
             blob_ref    TEXT NOT NULL,
             sha256_hex  TEXT NOT NULL,
             bytes       BLOB NOT NULL,
             PRIMARY KEY (scope_key, blob_ref)
         );
         CREATE INDEX IF NOT EXISTS idx_blobs_scope
             ON contribution_blobs(scope_key);
         CREATE INDEX IF NOT EXISTS idx_blobs_ref
             ON contribution_blobs(blob_ref);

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

         COMMIT;",
    )?;
    add_retained_text_column(conn)?;

    // Idempotent H29 schema migration: ensure `superseded_by` and `supporting_episodes_json`
    // exist on pre-existing DBs, normalize status casing, safely supersede any older duplicate
    // active rows per `(scope_key, claim_key)`, and enforce the single-active-belief invariant
    // via a partial unique index.
    let existing_belief_cols: Vec<String> = {
        let mut stmt = conn.prepare("PRAGMA table_info(belief_ledger)")?;
        let cols: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<Result<Vec<_>, _>>()?;
        cols
    };
    if !existing_belief_cols
        .iter()
        .any(|column| column == "superseded_by")
    {
        conn.execute(
            "ALTER TABLE belief_ledger ADD COLUMN superseded_by TEXT",
            [],
        )?;
    }
    if !existing_belief_cols
        .iter()
        .any(|column| column == "supporting_episodes_json")
    {
        conn.execute(
            "ALTER TABLE belief_ledger ADD COLUMN supporting_episodes_json TEXT NOT NULL DEFAULT '[]'",
            [],
        )?;
    }
    conn.execute_batch(
        "BEGIN IMMEDIATE;

         UPDATE belief_ledger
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
             WHERE lower(status) = 'active';

         COMMIT;",
    )?;
    Ok(())
}
