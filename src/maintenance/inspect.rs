//! Read-only `/memory` inspection operations: `view`, `stats`, `diagnose`, and `queue_status`.

use std::collections::{BTreeMap, BTreeSet};

use oms_contracts::{ContentDigest, ExecutionContextScope};
use rusqlite::{Transaction, TransactionBehavior, params};
use sha2::{Digest, Sha256};

use super::{
    MAX_DIAGNOSE_ISSUES, MAX_MAINTENANCE_OUTPUT_BYTES, MAX_QUEUE_SCOPES, MAX_VIEW_BELIEFS,
    MAX_VIEW_LIMIT, MemoryQueueStatus, MemoryViewEntry, MemoryViewReport, MnemopiDiagnosticsReport,
    MnemopiStatsReport,
};
use crate::{
    MnemopiMemorySystem,
    beliefs::{BeliefLedger, BeliefRecord, EpisodeBeliefStatus},
    db::{
        EXCHANGE_TIER, MnemopiError, decode_f32_blob, read_active_embedding_fingerprint, scope_key,
    },
    lifecycle::MemoryVisibilityScope,
    rewards::RewardLedger,
    tools::{MAX_PREVIEW_BYTES, truncate_utf8_bytes},
};

const REQUIRED_SCHEMA_TABLES: &[&str] = &[
    "working_memory",
    "episodic_memory",
    "fts_episodes",
    "facts",
    "triples",
    "belief_ledger",
    "reward_ledger",
    "retention_log",
    "contribution_blobs",
    "deleted_scopes",
    "scope_erasures",
    "embedding_metadata",
];

const REQUIRED_EPISODE_EMBEDDING_COLUMNS: &[&str] = &[
    "embedding_blob",
    "binary_vec",
    "embedding_provider",
    "embedding_model",
    "embedding_dim",
    "embedding_fingerprint",
];

struct ViewEpisodeRow {
    id: String,
    content: String,
    tier: String,
    importance: f64,
    created_at_ms: u64,
    last_accessed_ms: u64,
    access_count: u64,
    embedding_model: String,
    embedding_dim: usize,
}

impl MnemopiMemorySystem {
    /// `/memory view`: list recent active memories, active beliefs, and pending working counts
    /// for `(project_scope, visibility)` along with a bounded Markdown summary.
    pub fn view(
        &self,
        project_scope: &ExecutionContextScope,
        visibility: MemoryVisibilityScope,
        limit: usize,
    ) -> Result<MemoryViewReport, MnemopiError> {
        let bounded_limit = limit.clamp(1, MAX_VIEW_LIMIT);
        let limit_i64 = i64::try_from(bounded_limit).unwrap_or(100);
        let targets = visibility.resolve_read_targets(project_scope);
        let scopes_queried: Vec<String> = targets.iter().map(|(_, skey)| skey.clone()).collect();

        let conn = self.store.lock()?;
        let mut entries: Vec<MemoryViewEntry> = Vec::new();
        let mut active_beliefs: Vec<BeliefRecord> = Vec::new();
        let mut pending_working_count = 0_usize;

        for (tag, skey) in &targets {
            let pending: i64 = conn.query_row(
                "SELECT COUNT(*) FROM working_memory WHERE scope_key = ?1 AND consolidated = 0",
                params![skey],
                |row| row.get(0),
            )?;
            pending_working_count =
                pending_working_count.saturating_add(usize::try_from(pending).unwrap_or(0));

            let raw_rows: Vec<ViewEpisodeRow> = {
                let mut stmt = conn.prepare(
                    "SELECT id, content, tier, importance, created_at_ms, last_accessed_ms,
                            access_count, embedding_model, embedding_dim
                     FROM episodic_memory
                     WHERE scope_key = ?1
                       AND tier != ?2
                       AND forgotten = 0
                       AND invalidated = 0
                     ORDER BY created_at_ms DESC, id ASC
                     LIMIT ?3",
                )?;
                let rows = stmt.query_map(params![skey, EXCHANGE_TIER, limit_i64], |row| {
                    Ok(ViewEpisodeRow {
                        id: row.get::<_, String>(0)?,
                        content: row.get::<_, String>(1)?,
                        tier: row.get::<_, String>(2)?,
                        importance: row.get::<_, f64>(3)?,
                        created_at_ms: u64::try_from(row.get::<_, i64>(4)?).unwrap_or(0),
                        last_accessed_ms: u64::try_from(row.get::<_, i64>(5)?).unwrap_or(0),
                        access_count: u64::try_from(row.get::<_, i64>(6)?).unwrap_or(0),
                        embedding_model: row.get::<_, String>(7)?,
                        embedding_dim: usize::try_from(row.get::<_, i64>(8)?).unwrap_or(0),
                    })
                })?;
                rows.collect::<Result<Vec<_>, _>>()?
            };

            let ep_ids: Vec<String> = raw_rows.iter().map(|row| row.id.clone()).collect();
            let belief_map = BeliefLedger::project_episode_statuses(&conn, skey, &ep_ids)?;
            let reward_map = RewardLedger::list_for_scope(&conn, skey)?;

            for row in raw_rows {
                let (preview, _) = truncate_utf8_bytes(&row.content, MAX_PREVIEW_BYTES, "…");
                let belief_status = belief_map
                    .get(&row.id)
                    .copied()
                    .unwrap_or(EpisodeBeliefStatus::Neutral);
                let (reward_successes, reward_trials) = reward_map
                    .get(&row.id)
                    .map_or((0, 0), |entry| (entry.successes, entry.trials));
                entries.push(MemoryViewEntry {
                    uri: format!("memory://entry/{}", row.id),
                    id: row.id,
                    visibility: *tag,
                    scope_key: skey.clone(),
                    content_preview: preview,
                    tier: row.tier,
                    importance: row.importance,
                    created_at_ms: row.created_at_ms,
                    last_accessed_ms: row.last_accessed_ms,
                    access_count: row.access_count,
                    belief_status,
                    embedding_model: row.embedding_model,
                    embedding_dim: row.embedding_dim,
                    reward_successes,
                    reward_trials,
                });
            }

            let scope_beliefs = BeliefLedger::list_active_beliefs(&conn, skey)?;
            for belief in scope_beliefs {
                if active_beliefs.len() < MAX_VIEW_BELIEFS {
                    active_beliefs.push(belief);
                }
            }
        }

        entries.sort_by(|lhs, rhs| {
            rhs.created_at_ms
                .cmp(&lhs.created_at_ms)
                .then_with(|| lhs.id.cmp(&rhs.id))
        });
        entries.truncate(bounded_limit);

        let mut lines = vec![format!(
            "# Mnemopi Memory View (scope: {visibility}, {} entries, {} active beliefs, {} pending working)",
            entries.len(),
            active_beliefs.len(),
            pending_working_count
        )];
        for entry in &entries {
            lines.push(format!(
                "- [{}] {} ({}) salience={:.2} emb={}({}d) rewards={}/{}\n  {}",
                entry.visibility,
                entry.id,
                entry.uri,
                entry.importance,
                entry.embedding_model,
                entry.embedding_dim,
                entry.reward_successes,
                entry.reward_trials,
                entry.content_preview
            ));
        }
        if !active_beliefs.is_empty() {
            lines.push(String::new());
            lines.push("## Active Beliefs".to_owned());
            for belief in &active_beliefs {
                lines.push(format!(
                    "- {} = {} (conf={:.2}, authority={})",
                    belief.claim_key,
                    belief.stance,
                    belief.confidence,
                    belief.authority.as_str()
                ));
            }
        }
        let (rendered_markdown, truncated) = truncate_utf8_bytes(
            &lines.join("\n"),
            MAX_MAINTENANCE_OUTPUT_BYTES,
            "\n… [truncated]",
        );

        Ok(MemoryViewReport {
            visibility,
            scopes_queried,
            entries,
            active_beliefs,
            pending_working_count,
            rendered_markdown,
            truncated,
        })
    }

    /// `/memory stats`: collect consistent WAL snapshot statistics across all Mnemopi tables,
    /// beliefs, rewards, blobs, and embedding fingerprints.
    pub fn stats(&self) -> Result<MnemopiStatsReport, MnemopiError> {
        let configured_embedding = self.embedding_provider.fingerprint();
        let configured_dim_i64 = i64::try_from(configured_embedding.dimensions).unwrap_or(0);

        let mut conn = self.store.lock()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Deferred)?;

        let total_working_memory = query_count_u64(&tx, "SELECT COUNT(*) FROM working_memory")?;
        let pending_working_memory = query_count_u64(
            &tx,
            "SELECT COUNT(*) FROM working_memory WHERE consolidated = 0",
        )?;
        let consolidated_working_memory =
            total_working_memory.saturating_sub(pending_working_memory);

        let total_episodes = query_count_u64(&tx, "SELECT COUNT(*) FROM episodic_memory")?;
        let active_episodes = query_count_u64(
            &tx,
            "SELECT COUNT(*) FROM episodic_memory WHERE forgotten = 0 AND invalidated = 0",
        )?;
        let forgotten_episodes = query_count_u64(
            &tx,
            "SELECT COUNT(*) FROM episodic_memory WHERE forgotten = 1",
        )?;
        let invalidated_episodes = query_count_u64(
            &tx,
            "SELECT COUNT(*) FROM episodic_memory WHERE invalidated = 1",
        )?;
        let fts_indexed_episodes = query_count_u64(&tx, "SELECT COUNT(*) FROM fts_episodes")?;
        let facts_count = query_count_u64(&tx, "SELECT COUNT(*) FROM facts")?;
        let triples_count = query_count_u64(&tx, "SELECT COUNT(*) FROM triples")?;

        let beliefs_total = query_count_u64(&tx, "SELECT COUNT(*) FROM belief_ledger")?;
        let beliefs_active = query_count_u64(
            &tx,
            "SELECT COUNT(*) FROM belief_ledger WHERE lower(status) = 'active'",
        )?;
        let beliefs_contradicted = query_count_u64(
            &tx,
            "SELECT COUNT(*) FROM belief_ledger WHERE lower(status) = 'contradicted'",
        )?;
        let beliefs_superseded = query_count_u64(
            &tx,
            "SELECT COUNT(*) FROM belief_ledger WHERE lower(status) = 'superseded'",
        )?;

        let reward_entries = query_count_u64(&tx, "SELECT COUNT(*) FROM reward_ledger")?;
        let contribution_blobs = query_count_u64(&tx, "SELECT COUNT(*) FROM contribution_blobs")?;
        let contribution_blob_bytes = query_count_u64(
            &tx,
            "SELECT COALESCE(SUM(LENGTH(bytes)), 0) FROM contribution_blobs",
        )?;
        let retention_log_count = query_count_u64(&tx, "SELECT COUNT(*) FROM retention_log")?;
        let deleted_scopes_count = query_count_u64(&tx, "SELECT COUNT(*) FROM deleted_scopes")?;
        let distinct_scopes = query_count_u64(
            &tx,
            "SELECT COUNT(*) FROM (
                 SELECT scope_key FROM episodic_memory
                 UNION
                 SELECT scope_key FROM working_memory
             )",
        )?;

        let active_embedding = read_active_embedding_fingerprint(&tx)?;
        let stale_embedding_episodes_i64: i64 = tx.query_row(
            "SELECT COUNT(*)
             FROM episodic_memory
             WHERE forgotten = 0
               AND invalidated = 0
               AND (embedding_fingerprint != ?1 OR embedding_dim != ?2)",
            params![configured_embedding.fingerprint_sha256, configured_dim_i64],
            |row| row.get(0),
        )?;
        let stale_embedding_episodes = u64::try_from(stale_embedding_episodes_i64).unwrap_or(0);

        let sqlite_page_count = query_count_u64(&tx, "PRAGMA page_count;")?;
        let sqlite_freelist_count = query_count_u64(&tx, "PRAGMA freelist_count;")?;
        let journal_mode: String = tx.query_row("PRAGMA journal_mode;", [], |row| row.get(0))?;

        tx.commit()?;

        Ok(MnemopiStatsReport {
            total_working_memory,
            pending_working_memory,
            consolidated_working_memory,
            total_episodes,
            active_episodes,
            forgotten_episodes,
            invalidated_episodes,
            fts_indexed_episodes,
            facts_count,
            triples_count,
            beliefs_total,
            beliefs_active,
            beliefs_contradicted,
            beliefs_superseded,
            reward_entries,
            contribution_blobs,
            contribution_blob_bytes,
            retention_log_count,
            deleted_scopes_count,
            distinct_scopes,
            active_embedding,
            configured_embedding,
            stale_embedding_episodes,
            sqlite_page_count,
            sqlite_freelist_count,
            journal_mode,
        })
    }

    /// `/memory diagnose`: run read-only SQLite integrity, schema, blob SHA-256, FTS5 parity,
    /// single-active-belief invariant, and embedding fingerprint consistency diagnostics.
    pub fn diagnose(&self) -> Result<MnemopiDiagnosticsReport, MnemopiError> {
        let configured_fp = self.embedding_provider.fingerprint();
        let mut conn = self.store.lock()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Deferred)?;

        let mut issues = Vec::new();
        let mut corrupt_blobs = Vec::new();

        let integrity_row: String =
            tx.query_row("PRAGMA integrity_check;", [], |row| row.get(0))?;
        let integrity_ok = integrity_row.eq_ignore_ascii_case("ok");
        if !integrity_ok {
            push_issue(
                &mut issues,
                format!("SQLite integrity_check failed: {integrity_row}"),
            );
        }

        let mut fk_violations = 0_usize;
        {
            let mut stmt = tx.prepare("PRAGMA foreign_key_check;")?;
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, Option<i64>>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })?;
            for row in rows {
                let (table, rowid, parent) = row?;
                fk_violations = fk_violations.saturating_add(1);
                push_issue(
                    &mut issues,
                    format!(
                        "foreign_key_check violation on `{table}` rowid {rowid:?} -> `{parent}`"
                    ),
                );
            }
        }

        let mut missing_schema_items = 0_usize;
        for &table in REQUIRED_SCHEMA_TABLES {
            let exists: bool = tx.query_row(
                "SELECT EXISTS (
                     SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?1
                 )",
                params![table],
                |row| row.get(0),
            )?;
            if !exists {
                missing_schema_items = missing_schema_items.saturating_add(1);
                push_issue(&mut issues, format!("missing required table `{table}`"));
            }
        }
        let ep_columns: BTreeSet<String> = {
            let mut stmt = tx.prepare("PRAGMA table_info(episodic_memory)")?;
            let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
            rows.collect::<Result<BTreeSet<_>, _>>()?
        };
        for &col in REQUIRED_EPISODE_EMBEDDING_COLUMNS {
            if !ep_columns.contains(col) {
                missing_schema_items = missing_schema_items.saturating_add(1);
                push_issue(
                    &mut issues,
                    format!("missing required column `episodic_memory.{col}`"),
                );
            }
        }

        {
            let mut stmt = tx.prepare(
                "SELECT scope_key, blob_ref, sha256_hex, bytes
                 FROM contribution_blobs
                 ORDER BY scope_key ASC, blob_ref ASC",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, Vec<u8>>(3)?,
                ))
            })?;
            for row in rows {
                let (skey, blob_ref, stored_hex, bytes) = row?;
                let actual_hex = hex::encode(Sha256::digest(&bytes));
                let expected_ref = format!("blob:sha256:{actual_hex}");
                if actual_hex != stored_hex || blob_ref != expected_ref {
                    if corrupt_blobs.len() < MAX_DIAGNOSE_ISSUES {
                        corrupt_blobs.push(blob_ref.clone());
                    }
                    push_issue(
                        &mut issues,
                        format!(
                            "contribution blob `{blob_ref}` in scope `{skey}` failed SHA-256 verification"
                        ),
                    );
                }
            }
        }

        let orphaned_blobs_u64 = query_count_u64(
            &tx,
            "SELECT COUNT(*) FROM contribution_blobs b
             WHERE NOT EXISTS (
                 SELECT 1 FROM episodic_memory e
                 WHERE e.scope_key = b.scope_key AND e.blob_ref = b.blob_ref
             )",
        )?;
        let orphaned_blobs = usize::try_from(orphaned_blobs_u64).unwrap_or(usize::MAX);
        if orphaned_blobs > 0 {
            push_issue(
                &mut issues,
                format!("{orphaned_blobs} orphaned contribution_blobs row(s) detected"),
            );
        }

        let missing_fts_u64 = query_count_u64(
            &tx,
            "SELECT COUNT(*) FROM episodic_memory e
             WHERE e.forgotten = 0 AND e.invalidated = 0
               AND NOT EXISTS (SELECT 1 FROM fts_episodes f WHERE f.episode_id = e.id)",
        )?;
        let orphan_fts_u64 = query_count_u64(
            &tx,
            "SELECT COUNT(*) FROM fts_episodes f
             WHERE NOT EXISTS (
                 SELECT 1 FROM episodic_memory e
                 WHERE e.id = f.episode_id AND e.forgotten = 0 AND e.invalidated = 0
             )",
        )?;
        let missing_fts_episodes = usize::try_from(missing_fts_u64).unwrap_or(usize::MAX);
        let orphan_fts_episodes = usize::try_from(orphan_fts_u64).unwrap_or(usize::MAX);
        let fts_in_sync = missing_fts_episodes == 0 && orphan_fts_episodes == 0;
        if missing_fts_episodes > 0 {
            push_issue(
                &mut issues,
                format!("{missing_fts_episodes} active episode(s) missing from fts_episodes"),
            );
        }
        if orphan_fts_episodes > 0 {
            push_issue(
                &mut issues,
                format!(
                    "{orphan_fts_episodes} orphan or inactive entry/entries lingering in fts_episodes"
                ),
            );
        }

        let dup_active_beliefs = query_count_u64(
            &tx,
            "SELECT COUNT(*) FROM (
                 SELECT scope_key, claim_key
                 FROM belief_ledger
                 WHERE lower(status) = 'active'
                 GROUP BY scope_key, claim_key
                 HAVING COUNT(*) > 1
             )",
        )?;
        let duplicate_active_belief_slots =
            usize::try_from(dup_active_beliefs).unwrap_or(usize::MAX);
        if duplicate_active_belief_slots > 0 {
            push_issue(
                &mut issues,
                format!(
                    "{duplicate_active_belief_slots} belief claim slot(s) have multiple active rows"
                ),
            );
        }

        let stored_fp = read_active_embedding_fingerprint(&tx)?;
        let mut metadata_mismatch = false;
        if let Some(ref persisted) = stored_fp {
            if persisted != &configured_fp {
                metadata_mismatch = true;
                push_issue(
                    &mut issues,
                    format!(
                        "active embedding metadata mismatch: stored={} ({}d) vs configured={} ({}d)",
                        persisted.model_id,
                        persisted.dimensions,
                        configured_fp.model_id,
                        configured_fp.dimensions
                    ),
                );
            }
        }

        let mut mismatched_embedding_episodes = 0_usize;
        let mut corrupt_episode_digests = 0_usize;
        {
            let mut stmt = tx.prepare(
                "SELECT id, content, content_digest, embedding_blob, embedding_dim, embedding_fingerprint
                 FROM episodic_memory
                 WHERE forgotten = 0 AND invalidated = 0
                 ORDER BY id ASC",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, Vec<u8>>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, String>(5)?,
                ))
            })?;
            for row in rows {
                let (ep_id, content, stored_digest, emb_blob, emb_dim_i64, emb_fp) = row?;
                let actual_digest = ContentDigest::sha256_of(content.as_bytes());
                if stored_digest != actual_digest.as_hex() {
                    corrupt_episode_digests = corrupt_episode_digests.saturating_add(1);
                    push_issue(
                        &mut issues,
                        format!("episode `{ep_id}` content_digest mismatch"),
                    );
                }

                let decoded = decode_f32_blob(&emb_blob);
                let blob_valid = emb_blob.len() % 4 == 0
                    && !decoded.is_empty()
                    && decoded.len() == usize::try_from(emb_dim_i64).unwrap_or(usize::MAX)
                    && decoded.iter().all(|value| value.is_finite());
                let fp_matches = emb_fp == configured_fp.fingerprint_sha256
                    && decoded.len() == configured_fp.dimensions;

                if !blob_valid || !fp_matches {
                    mismatched_embedding_episodes = mismatched_embedding_episodes.saturating_add(1);
                }
            }
        }
        if mismatched_embedding_episodes > 0 {
            push_issue(
                &mut issues,
                format!(
                    "{mismatched_embedding_episodes} active episode(s) have stale or mismatched embeddings for provider `{}` ({}d); run rebuild_embeddings",
                    configured_fp.provider_id, configured_fp.dimensions
                ),
            );
        }

        tx.commit()?;

        let embedding_rebuild_needed = metadata_mismatch || mismatched_embedding_episodes > 0;
        let healthy = integrity_ok
            && fk_violations == 0
            && missing_schema_items == 0
            && fts_in_sync
            && duplicate_active_belief_slots == 0
            && !embedding_rebuild_needed
            && corrupt_blobs.is_empty()
            && orphaned_blobs == 0
            && corrupt_episode_digests == 0;

        Ok(MnemopiDiagnosticsReport {
            healthy,
            integrity_ok,
            embedding_rebuild_needed,
            missing_schema_items,
            duplicate_active_belief_slots,
            corrupt_blobs,
            orphaned_blobs,
            missing_fts_episodes,
            orphan_fts_episodes,
            mismatched_embedding_episodes,
            issues,
        })
    }

    /// `/memory queue_status`: inspect pending unconsolidated working memory items and stale
    /// embedding vectors awaiting `sync` or `rebuild_embeddings`.
    ///
    /// Scope isolation semantics:
    /// - `(Some(project_scope), visibility)`: inspects only the scope(s) resolved for
    ///   `(project_scope, visibility)` (strictly isolated from sibling project workspaces).
    /// - `(None, MemoryVisibilityScope::Global)`: inspects strictly
    ///   [`ExecutionContextScope::UserGlobal`] (`"user:global"`) without exposing any private
    ///   project workspace.
    /// - `(None, MemoryVisibilityScope::Project)`: fails closed with
    ///   [`MnemopiError::InvalidArgument`] because a project-scoped query requires an explicit
    ///   `project_scope`.
    /// - `(None, MemoryVisibilityScope::Combined)`: explicit database-wide unfiltered scan
    ///   across all scopes; `pending_by_scope` is bounded to the first [`MAX_QUEUE_SCOPES`]
    ///   scopes in ascending order while `pending_working_items`,
    ///   `oldest_pending_created_at_ms`, and `stale_embedding_episodes` reflect the full
    ///   database.
    pub fn queue_status(
        &self,
        project_scope: Option<&ExecutionContextScope>,
        visibility: MemoryVisibilityScope,
    ) -> Result<MemoryQueueStatus, MnemopiError> {
        let active_fp = self.embedding_provider.fingerprint();
        let active_dim_i64 = i64::try_from(active_fp.dimensions).unwrap_or(0);
        let scope_filter_keys: Option<Vec<String>> = match (project_scope, visibility) {
            (Some(ps), vis) => Some(
                vis.resolve_read_targets(ps)
                    .into_iter()
                    .map(|(_, skey)| skey)
                    .collect(),
            ),
            (None, MemoryVisibilityScope::Global) => {
                Some(vec![scope_key(&ExecutionContextScope::UserGlobal)])
            }
            (None, MemoryVisibilityScope::Project) => {
                return Err(MnemopiError::InvalidArgument(
                    "queue_status requires project_scope when visibility is MemoryVisibilityScope::Project"
                        .to_owned(),
                ));
            }
            (None, MemoryVisibilityScope::Combined) => None,
        };

        let mut conn = self.store.lock()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Deferred)?;
        let stored_fp = read_active_embedding_fingerprint(&tx)?;

        let mut pending_by_scope = BTreeMap::new();
        let mut pending_working_items = 0_usize;
        let mut oldest_pending_created_at_ms: Option<u64> = None;
        let mut stale_embedding_episodes = 0_usize;

        if let Some(keys) = scope_filter_keys {
            for skey in keys {
                let (cnt_i64, oldest_opt): (i64, Option<i64>) = tx.query_row(
                    "SELECT COUNT(*), MIN(created_at_ms)
                     FROM working_memory
                     WHERE scope_key = ?1 AND consolidated = 0",
                    params![skey],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )?;
                let cnt = usize::try_from(cnt_i64).unwrap_or(0);
                if cnt > 0 && pending_by_scope.len() < MAX_QUEUE_SCOPES {
                    pending_by_scope.insert(skey.clone(), cnt);
                }
                pending_working_items = pending_working_items.saturating_add(cnt);
                if let Some(oldest_i64) = oldest_opt {
                    let oldest_u64 = u64::try_from(oldest_i64).unwrap_or(0);
                    oldest_pending_created_at_ms = Some(match oldest_pending_created_at_ms {
                        Some(prev) => prev.min(oldest_u64),
                        None => oldest_u64,
                    });
                }

                let stale_i64: i64 = tx.query_row(
                    "SELECT COUNT(*)
                     FROM episodic_memory
                     WHERE scope_key = ?1
                       AND forgotten = 0
                       AND invalidated = 0
                       AND (embedding_fingerprint != ?2 OR embedding_dim != ?3)",
                    params![skey, active_fp.fingerprint_sha256, active_dim_i64],
                    |row| row.get(0),
                )?;
                stale_embedding_episodes = stale_embedding_episodes
                    .saturating_add(usize::try_from(stale_i64).unwrap_or(0));
            }
        } else {
            let cap = i64::try_from(MAX_QUEUE_SCOPES).unwrap_or(256);
            {
                let mut stmt = tx.prepare(
                    "SELECT scope_key, COUNT(*)
                     FROM working_memory
                     WHERE consolidated = 0
                     GROUP BY scope_key
                     ORDER BY scope_key ASC
                     LIMIT ?1",
                )?;
                let rows = stmt.query_map([cap], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
                })?;
                for row in rows {
                    let (skey, cnt_i64) = row?;
                    let cnt = usize::try_from(cnt_i64).unwrap_or(0);
                    pending_by_scope.insert(skey, cnt);
                }
            }
            let (total_pending_i64, oldest_opt): (i64, Option<i64>) = tx.query_row(
                "SELECT COUNT(*), MIN(created_at_ms)
                 FROM working_memory
                 WHERE consolidated = 0",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            pending_working_items = usize::try_from(total_pending_i64).unwrap_or(0);
            oldest_pending_created_at_ms =
                oldest_opt.map(|oldest_i64| u64::try_from(oldest_i64).unwrap_or(0));

            let stale_i64: i64 = tx.query_row(
                "SELECT COUNT(*)
                 FROM episodic_memory
                 WHERE forgotten = 0
                   AND invalidated = 0
                   AND (embedding_fingerprint != ?1 OR embedding_dim != ?2)",
                params![active_fp.fingerprint_sha256, active_dim_i64],
                |row| row.get(0),
            )?;
            stale_embedding_episodes = usize::try_from(stale_i64).unwrap_or(0);
        }

        tx.commit()?;

        let rebuild_recommended =
            stale_embedding_episodes > 0 || stored_fp.as_ref().is_some_and(|fp| fp != &active_fp);

        Ok(MemoryQueueStatus {
            pending_working_items,
            pending_by_scope,
            oldest_pending_created_at_ms,
            stale_embedding_episodes,
            active_embedding_fingerprint: active_fp,
            stored_embedding_fingerprint: stored_fp,
            rebuild_recommended,
        })
    }
}

fn query_count_u64(tx: &Transaction<'_>, sql: &str) -> Result<u64, MnemopiError> {
    let count: i64 = tx.query_row(sql, [], |row| row.get(0))?;
    Ok(u64::try_from(count).unwrap_or(0))
}

fn push_issue(issues: &mut Vec<String>, message: String) {
    if issues.len() < MAX_DIAGNOSE_ISSUES {
        issues.push(message);
    }
}
