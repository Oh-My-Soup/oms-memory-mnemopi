//! Mutating `/memory` maintenance operations: `sync` and `rebuild_embeddings`.

use std::collections::BTreeSet;

use oms_contracts::ExecutionContextScope;
use oms_sdk::CancelSignal;
use rusqlite::{Connection, TransactionBehavior, params};

use super::{EmbeddingRebuildReport, MemorySyncReport, RebuildEmbeddingsOptions};
use crate::{
    MnemopiMemorySystem,
    consolidate::consolidate_with_fingerprint,
    db::{
        MnemopiError, decode_f32_blob, encode_binary_sign_vector, encode_f32_blob, now_unix_ms,
        read_active_embedding_fingerprint, update_episode_embedding_tx,
        write_active_embedding_fingerprint_tx,
    },
    embeddings::{DEFAULT_EMBEDDING_BATCH_SIZE, MAX_EMBEDDING_BATCH_SIZE},
    lifecycle::MemoryVisibilityScope,
};

impl MnemopiMemorySystem {
    /// `/memory sync`: consolidate all pending working memory items across
    /// `(project_scope, visibility)`, repair FTS5 drift, and refresh any stale embeddings.
    pub async fn sync(
        &self,
        project_scope: &ExecutionContextScope,
        visibility: MemoryVisibilityScope,
    ) -> Result<MemorySyncReport, MnemopiError> {
        self.sync_cancellable(project_scope, visibility, &CancelSignal::never())
            .await
    }

    /// Cancellable variant of [`Self::sync`].
    pub async fn sync_cancellable(
        &self,
        project_scope: &ExecutionContextScope,
        visibility: MemoryVisibilityScope,
        cancel: &CancelSignal,
    ) -> Result<MemorySyncReport, MnemopiError> {
        let targets = visibility.resolve_read_targets(project_scope);
        let scope_keys: Vec<String> = targets.into_iter().map(|(_, skey)| skey).collect();
        let active_fp = self.embedding_provider.fingerprint();

        // Pre-embed any pending working_memory rows in bounded pages using the active
        // EmbeddingProvider so consolidation promotes them with fresh dense vectors.
        let page_limit_i64 = i64::try_from(MAX_EMBEDDING_BATCH_SIZE).unwrap_or(128);
        for skey in &scope_keys {
            let mut last_wm_id: Option<String> = None;
            loop {
                if cancel.is_cancelled() {
                    return Err(MnemopiError::Internal("memory sync cancelled".to_owned()));
                }
                let pending_rows: Vec<(String, String)> = {
                    let conn = self.store.lock()?;
                    let mut stmt = conn.prepare(
                        "SELECT id, content
                         FROM working_memory
                         WHERE scope_key = ?1
                           AND consolidated = 0
                           AND (?2 IS NULL OR id > ?2)
                         ORDER BY id ASC
                         LIMIT ?3",
                    )?;
                    let rows = stmt.query_map(
                        params![skey, last_wm_id.as_deref(), page_limit_i64],
                        |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)),
                    )?;
                    rows.collect::<Result<Vec<_>, _>>()?
                };
                if pending_rows.is_empty() {
                    break;
                }
                let reached_end = pending_rows.len() < MAX_EMBEDDING_BATCH_SIZE;
                last_wm_id = pending_rows.last().map(|(wm_id, _)| wm_id.clone());

                let texts: Vec<String> =
                    pending_rows.iter().map(|(_, text)| text.clone()).collect();
                let vectors = self
                    .embedding_provider
                    .embed_batch_cancellable(&texts, cancel)
                    .await?;
                if vectors.len() != pending_rows.len() {
                    return Err(MnemopiError::Internal(format!(
                        "embedding provider returned {} vectors for {} pending working items",
                        vectors.len(),
                        pending_rows.len()
                    )));
                }
                let mut conn = self.store.lock()?;
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                for ((wm_id, _), vector) in pending_rows.iter().zip(&vectors) {
                    let blob = encode_f32_blob(vector);
                    let bin = encode_binary_sign_vector(vector);
                    tx.execute(
                        "UPDATE working_memory SET embedding_blob = ?1, binary_vec = ?2 WHERE id = ?3",
                        params![blob, bin, wm_id],
                    )?;
                }
                tx.commit()?;
                if reached_end {
                    break;
                }
            }
        }

        let mut report = MemorySyncReport {
            scopes_synced: scope_keys.clone(),
            ..MemorySyncReport::default()
        };

        {
            let mut db_conn = self.store.lock()?;
            for skey in &scope_keys {
                let consolidation_report =
                    consolidate_with_fingerprint(&mut db_conn, skey, Some(&active_fp))?;
                report.total_promoted_episodes = report
                    .total_promoted_episodes
                    .saturating_add(consolidation_report.promoted_episode_ids.len());
                report.total_extracted_facts = report
                    .total_extracted_facts
                    .saturating_add(consolidation_report.extracted_facts);
                report.total_extracted_triples = report
                    .total_extracted_triples
                    .saturating_add(consolidation_report.extracted_triples);
                report.total_beliefs_recorded = report
                    .total_beliefs_recorded
                    .saturating_add(consolidation_report.beliefs_recorded);
                report.total_contradictions_detected = report
                    .total_contradictions_detected
                    .saturating_add(consolidation_report.contradictions_detected);
                report
                    .consolidation_reports
                    .insert(skey.clone(), consolidation_report);

                let repaired = repair_fts_for_scope(&mut db_conn, skey)?;
                report.fts_entries_repaired = report.fts_entries_repaired.saturating_add(repaired);
            }
        }

        // Re-embed any remaining stale episodes in the synced scope(s).
        let rebuild_opts = RebuildEmbeddingsOptions {
            scope_filter: Some((project_scope.clone(), visibility)),
            force: false,
            batch_size: DEFAULT_EMBEDDING_BATCH_SIZE,
        };
        let rebuild = self
            .rebuild_embeddings_with_options(&rebuild_opts, cancel)
            .await?;
        report.episodes_reembedded = rebuild.episodes_reembedded;

        Ok(report)
    }

    /// `/memory rebuild_embeddings`: re-embed all active episodes whose stored embedding
    /// fingerprint or dimensionality differs from the active [`crate::embeddings::EmbeddingProvider`]
    /// and update `embedding_metadata`.
    pub async fn rebuild_embeddings(&self) -> Result<EmbeddingRebuildReport, MnemopiError> {
        self.rebuild_embeddings_with_options(
            &RebuildEmbeddingsOptions::default(),
            &CancelSignal::never(),
        )
        .await
    }

    /// Rebuild persisted episode embeddings with explicit scope filter, `force` mode, batch size,
    /// and cooperative cancellation.
    pub async fn rebuild_embeddings_with_options(
        &self,
        options: &RebuildEmbeddingsOptions,
        cancel: &CancelSignal,
    ) -> Result<EmbeddingRebuildReport, MnemopiError> {
        let active_fp = self.embedding_provider.fingerprint();
        let batch_size = options.batch_size.clamp(1, MAX_EMBEDDING_BATCH_SIZE);
        let batch_limit_i64 = i64::try_from(batch_size).unwrap_or(32);

        let allowed_scopes: Option<BTreeSet<String>> =
            options.scope_filter.as_ref().map(|(proj, vis)| {
                vis.resolve_read_targets(proj)
                    .into_iter()
                    .map(|(_, skey)| skey)
                    .collect()
            });

        let previous_fingerprint = {
            let conn = self.store.lock()?;
            read_active_embedding_fingerprint(&conn)?
        };
        let model_changed = previous_fingerprint.as_ref().is_some_and(|prev| {
            prev.model_id != active_fp.model_id || prev.provider_id != active_fp.provider_id
        });
        let dimension_changed = previous_fingerprint
            .as_ref()
            .is_some_and(|prev| prev.dimensions != active_fp.dimensions);

        let mut last_id: Option<String> = None;
        let mut episodes_scanned = 0_usize;
        let mut episodes_reembedded = 0_usize;
        let mut episodes_skipped = 0_usize;
        let mut batches_executed = 0_usize;

        loop {
            if cancel.is_cancelled() {
                return Err(MnemopiError::Internal(
                    "rebuild_embeddings cancelled".to_owned(),
                ));
            }
            let page: Vec<(String, String, String, Vec<u8>, i64, String)> = {
                let conn = self.store.lock()?;
                let mut stmt = conn.prepare(
                    "SELECT id, scope_key, content, embedding_blob, embedding_dim, embedding_fingerprint
                     FROM episodic_memory
                     WHERE forgotten = 0
                       AND invalidated = 0
                       AND (?1 IS NULL OR id > ?1)
                     ORDER BY id ASC
                     LIMIT ?2",
                )?;
                let rows = stmt.query_map(params![last_id.as_deref(), batch_limit_i64], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, Vec<u8>>(3)?,
                        row.get::<_, i64>(4)?,
                        row.get::<_, String>(5)?,
                    ))
                })?;
                rows.collect::<Result<Vec<_>, _>>()?
            };

            if page.is_empty() {
                break;
            }
            let reached_end = page.len() < batch_size;
            last_id = page.last().map(|row| row.0.clone());

            let mut to_embed_ids = Vec::new();
            let mut to_embed_texts = Vec::new();

            for (ep_id, skey, content, emb_blob, emb_dim_i64, emb_fp) in page {
                if let Some(ref allowed) = allowed_scopes {
                    if !allowed.contains(&skey) {
                        continue;
                    }
                }
                episodes_scanned = episodes_scanned.saturating_add(1);

                let already_current = !options.force
                    && emb_fp == active_fp.fingerprint_sha256
                    && usize::try_from(emb_dim_i64).ok() == Some(active_fp.dimensions)
                    && emb_blob.len() == active_fp.dimensions.saturating_mul(4)
                    && decode_f32_blob(&emb_blob)
                        .iter()
                        .all(|value| value.is_finite());

                if already_current {
                    episodes_skipped = episodes_skipped.saturating_add(1);
                } else {
                    to_embed_ids.push(ep_id);
                    to_embed_texts.push(content);
                }
            }

            if !to_embed_ids.is_empty() {
                let vectors = self
                    .embedding_provider
                    .embed_batch_cancellable(&to_embed_texts, cancel)
                    .await?;
                if vectors.len() != to_embed_ids.len() {
                    return Err(MnemopiError::Internal(format!(
                        "embedding provider returned {} vectors for {} episodes",
                        vectors.len(),
                        to_embed_ids.len()
                    )));
                }
                if cancel.is_cancelled() {
                    return Err(MnemopiError::Internal(
                        "rebuild_embeddings cancelled before batch commit".to_owned(),
                    ));
                }
                let mut conn = self.store.lock()?;
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                for (ep_id, vector) in to_embed_ids.iter().zip(&vectors) {
                    if vector.len() != active_fp.dimensions {
                        return Err(MnemopiError::Internal(format!(
                            "embedding provider produced dimension {} for episode `{ep_id}`, expected {}",
                            vector.len(),
                            active_fp.dimensions
                        )));
                    }
                    if update_episode_embedding_tx(&tx, ep_id, vector, &active_fp)? {
                        episodes_reembedded = episodes_reembedded.saturating_add(1);
                    }
                }
                tx.commit()?;
                batches_executed = batches_executed.saturating_add(1);
            }

            if reached_end {
                break;
            }
        }

        // Persist the active fingerprint in `embedding_metadata` whenever we ran a full rebuild
        // or when zero stale episodes remain across the database.
        {
            let mut conn = self.store.lock()?;
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let remaining_stale_i64: i64 = tx.query_row(
                "SELECT COUNT(*)
                 FROM episodic_memory
                 WHERE forgotten = 0
                   AND invalidated = 0
                   AND (embedding_fingerprint != ?1 OR embedding_dim != ?2)",
                params![
                    active_fp.fingerprint_sha256,
                    i64::try_from(active_fp.dimensions).unwrap_or(0)
                ],
                |row| row.get(0),
            )?;
            if allowed_scopes.is_none() || remaining_stale_i64 == 0 {
                write_active_embedding_fingerprint_tx(&tx, &active_fp, now_unix_ms())?;
            }
            tx.commit()?;
        }

        Ok(EmbeddingRebuildReport {
            previous_fingerprint,
            active_fingerprint: active_fp,
            model_changed,
            dimension_changed,
            episodes_scanned,
            episodes_reembedded,
            episodes_skipped,
            batches_executed,
        })
    }
}

fn repair_fts_for_scope(conn: &mut Connection, skey: &str) -> Result<usize, MnemopiError> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let removed_inactive = tx.execute(
        "DELETE FROM fts_episodes
         WHERE episode_id IN (
             SELECT id FROM episodic_memory
             WHERE scope_key = ?1 AND (forgotten = 1 OR invalidated = 1)
         )",
        params![skey],
    )?;
    let removed_dangling = tx.execute(
        "DELETE FROM fts_episodes
         WHERE NOT EXISTS (
             SELECT 1 FROM episodic_memory e WHERE e.id = fts_episodes.episode_id
         )",
        [],
    )?;
    let inserted = tx.execute(
        "INSERT INTO fts_episodes (episode_id, content)
         SELECT e.id, e.content
         FROM episodic_memory e
         WHERE e.scope_key = ?1
           AND e.forgotten = 0
           AND e.invalidated = 0
           AND NOT EXISTS (SELECT 1 FROM fts_episodes f WHERE f.episode_id = e.id)",
        params![skey],
    )?;
    tx.commit()?;
    Ok(removed_inactive
        .saturating_add(removed_dangling)
        .saturating_add(inserted))
}
