//! Transactional belief detachment (`remove_episodes_tx`, `remove_episode_claim_tx`,
//! `invalidate_episode_tx`) and replaced-belief reactivation when a deleting edit removes the
//! last supporting episode behind a superseding or contradicting belief.

use std::{collections::BTreeSet, slice};

use rusqlite::{Transaction, params};

use super::{BeliefLedger, BeliefStatus, parse_supporting_episodes};
use crate::db::MnemopiError;

/// How [`detach_episodes_tx`] handles a belief row whose last supporting episode is removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EpisodeRemovalMode {
    /// Delete the row once no supporting episodes remain (used by `Forget`, content updates, and
    /// retention removal) and reactivate the newest live belief it replaced if the claim slot is
    /// now empty.
    DeleteIfEmpty,
    /// Transition an `Active` row to `Superseded` once no supporting episodes remain (used by
    /// `Invalidate`).
    SupersedeActiveIfEmpty,
}

struct AffectedBeliefRow {
    belief_id: String,
    scope_key: String,
    claim_key: String,
    primary_episode_id: String,
    supporting_json: String,
    status_str: String,
}

impl BeliefLedger {
    /// Detach removed episodes from every referencing belief row, preserving any row that still
    /// has surviving supporting episodes, deleting rows with none left, and reactivating any live
    /// belief previously replaced by a deleted belief when no other active belief exists for that
    /// claim slot.
    ///
    /// Episode ids are unique across scopes, so the rows of every scope are searched.
    pub(crate) fn remove_episodes_tx(
        tx: &Transaction<'_>,
        episode_ids: &[String],
    ) -> Result<(), MnemopiError> {
        detach_episodes_tx(
            tx,
            None,
            episode_ids,
            None,
            None,
            EpisodeRemovalMode::DeleteIfEmpty,
        )
    }

    /// Detach `episode_id` solely from beliefs matching `claim_key` in `scope_key`, leaving all
    /// other beliefs supported by `episode_id` (such as text-derived user beliefs) intact.
    pub(crate) fn remove_episode_claim_tx(
        tx: &Transaction<'_>,
        scope_key: &str,
        episode_id: &str,
        claim_key: &str,
    ) -> Result<(), MnemopiError> {
        let episode_id = episode_id.to_owned();
        detach_episodes_tx(
            tx,
            Some(scope_key),
            slice::from_ref(&episode_id),
            Some(claim_key),
            None,
            EpisodeRemovalMode::DeleteIfEmpty,
        )
    }

    /// Detach `episode_id` solely from beliefs matching `claim_key` in `scope_key` whose canonical
    /// stance differs from `keep_stance`, preventing an episode from contradicting itself when an
    /// explicit belief overrides a prior stance while preserving matching-stance provenance.
    pub(crate) fn remove_episode_claim_except_stance_tx(
        tx: &Transaction<'_>,
        scope_key: &str,
        episode_id: &str,
        claim_key: &str,
        keep_stance: &str,
    ) -> Result<(), MnemopiError> {
        let episode_id = episode_id.to_owned();
        detach_episodes_tx(
            tx,
            Some(scope_key),
            slice::from_ref(&episode_id),
            Some(claim_key),
            Some(keep_stance),
            EpisodeRemovalMode::DeleteIfEmpty,
        )
    }

    /// Detach an invalidated episode from every referencing belief row, superseding an active
    /// belief only once no surviving supporting episodes remain.
    pub(crate) fn invalidate_episode_tx(
        tx: &Transaction<'_>,
        episode_id: &str,
    ) -> Result<(), MnemopiError> {
        let episode_id = episode_id.to_owned();
        detach_episodes_tx(
            tx,
            None,
            slice::from_ref(&episode_id),
            None,
            None,
            EpisodeRemovalMode::SupersedeActiveIfEmpty,
        )
    }
}

fn detach_episodes_tx(
    tx: &Transaction<'_>,
    scope_key: Option<&str>,
    episode_ids: &[String],
    claim_key_filter: Option<&str>,
    exclude_stance: Option<&str>,
    mode: EpisodeRemovalMode,
) -> Result<(), MnemopiError> {
    if episode_ids.is_empty() {
        return Ok(());
    }
    let removed: BTreeSet<&str> = episode_ids.iter().map(String::as_str).collect();
    let ids_json = serde_json::to_string(episode_ids)?;

    let affected: Vec<AffectedBeliefRow> = {
        let mut stmt = tx.prepare(
            "SELECT belief_id, scope_key, claim_key, episode_id, supporting_episodes_json, status
             FROM belief_ledger
             WHERE (?1 IS NULL OR scope_key = ?1)
               AND (?3 IS NULL OR claim_key = ?3)
               AND (?4 IS NULL OR stance != ?4)
               AND (
                   episode_id IN (SELECT value FROM json_each(?2))
                   OR (
                       supporting_episodes_json != '[]'
                       AND json_valid(supporting_episodes_json)
                       AND json_type(supporting_episodes_json) = 'array'
                       AND EXISTS (
                           SELECT 1
                           FROM json_each(supporting_episodes_json)
                           WHERE value IN (SELECT value FROM json_each(?2))
                       )
                   )
               )",
        )?;
        let rows = stmt.query_map(
            params![scope_key, ids_json, claim_key_filter, exclude_stance],
            |row| {
                Ok(AffectedBeliefRow {
                    belief_id: row.get(0)?,
                    scope_key: row.get(1)?,
                    claim_key: row.get(2)?,
                    primary_episode_id: row.get(3)?,
                    supporting_json: row.get(4)?,
                    status_str: row.get(5)?,
                })
            },
        )?;
        rows.collect::<Result<Vec<_>, _>>()?
    };

    let mut emptied_slots: BTreeSet<(String, String)> = BTreeSet::new();

    for row in affected {
        let surviving = surviving_episodes_tx(tx, &row, &removed)?;
        if let Some(fallback_episode_id) = surviving.last() {
            let next_episode_id = if surviving.contains(&row.primary_episode_id) {
                row.primary_episode_id.as_str()
            } else {
                fallback_episode_id.as_str()
            };
            let next_supporting_json = serde_json::to_string(&surviving)?;
            tx.execute(
                "UPDATE belief_ledger
                 SET episode_id = ?1, supporting_episodes_json = ?2
                 WHERE belief_id = ?3",
                params![next_episode_id, next_supporting_json, row.belief_id],
            )?;
            continue;
        }

        match mode {
            EpisodeRemovalMode::DeleteIfEmpty => {
                delete_belief_tx(tx, &row)?;
                emptied_slots.insert((row.scope_key, row.claim_key));
            }
            EpisodeRemovalMode::SupersedeActiveIfEmpty => {
                let status = BeliefStatus::parse(&row.status_str)?;
                if status == BeliefStatus::Active {
                    tx.execute(
                        "UPDATE belief_ledger
                         SET status = ?1, supporting_episodes_json = '[]'
                         WHERE belief_id = ?2",
                        params![BeliefStatus::Superseded.as_str(), row.belief_id],
                    )?;
                } else if row.supporting_json != "[]" {
                    tx.execute(
                        "UPDATE belief_ledger
                         SET supporting_episodes_json = '[]'
                         WHERE belief_id = ?1",
                        params![row.belief_id],
                    )?;
                }
            }
        }
    }

    // Only after all deletions, because a belief that takes the place of a deleted one can be
    // deleted by the same call.
    for (skey, claim_key) in emptied_slots {
        reactivate_replaced_belief_if_slot_empty_tx(tx, &skey, &claim_key)?;
    }

    Ok(())
}

/// Episodes that still support a belief once those in `removed` do not. Older builds left forgotten,
/// invalidated and deleted episodes in the list, so each one is looked up.
fn surviving_episodes_tx(
    tx: &Transaction<'_>,
    row: &AffectedBeliefRow,
    removed: &BTreeSet<&str>,
) -> Result<Vec<String>, MnemopiError> {
    let mut is_live = tx.prepare_cached(
        "SELECT 1 FROM episodic_memory WHERE id = ?1 AND forgotten = 0 AND invalidated = 0",
    )?;
    let mut candidates = parse_supporting_episodes(&row.belief_id, &row.supporting_json)?;
    candidates.push(row.primary_episode_id.clone());

    let mut surviving = Vec::with_capacity(candidates.len());
    for episode_id in candidates {
        if removed.contains(episode_id.as_str()) || surviving.contains(&episode_id) {
            continue;
        }

        if is_live.exists(params![episode_id])? {
            surviving.push(episode_id);
        }
    }
    Ok(surviving)
}

/// Delete a belief. The beliefs that it replaced now count as replaced by its own successor.
///
/// Without a successor they keep the ID of the deleted belief, by which
/// [`reactivate_replaced_belief_if_slot_empty_tx`] recognizes them.
fn delete_belief_tx(tx: &Transaction<'_>, row: &AffectedBeliefRow) -> Result<(), MnemopiError> {
    let successor: Option<String> = tx.query_row(
        "DELETE FROM belief_ledger WHERE belief_id = ?1 RETURNING superseded_by",
        params![row.belief_id],
        |deleted| deleted.get(0),
    )?;
    let Some(successor) = successor else {
        return Ok(());
    };

    tx.execute(
        "UPDATE belief_ledger SET superseded_by = ?1
         WHERE scope_key = ?2 AND claim_key = ?3 AND superseded_by = ?4",
        params![successor, row.scope_key, row.claim_key, row.belief_id],
    )?;
    Ok(())
}

/// If `(scope_key, claim_key)` has no `Active` belief, restore the most recent one whose
/// replacement was deleted and that still has at least one live (non-forgotten, non-invalidated)
/// supporting episode, which can belong to another scope.
///
/// A belief whose replacement was only invalidated stays replaced, because invalidating a belief
/// does not bring back what it corrected.
fn reactivate_replaced_belief_if_slot_empty_tx(
    tx: &Transaction<'_>,
    scope_key: &str,
    claim_key: &str,
) -> Result<(), MnemopiError> {
    let has_active: bool = tx.query_row(
        "SELECT EXISTS(
             SELECT 1 FROM belief_ledger
             WHERE scope_key = ?1 AND claim_key = ?2 AND lower(status) = 'active'
         )",
        params![scope_key, claim_key],
        |row| row.get::<_, i64>(0).map(|flag| flag != 0),
    )?;
    if has_active {
        return Ok(());
    }

    let candidate: Option<String> = {
        let mut stmt = tx.prepare(
            "SELECT b.belief_id
             FROM belief_ledger b
             WHERE b.scope_key = ?1
               AND b.claim_key = ?2
               AND b.superseded_by IS NOT NULL
               AND NOT EXISTS (
                   SELECT 1 FROM belief_ledger newer WHERE newer.belief_id = b.superseded_by
               )
               AND (
                   EXISTS (
                       SELECT 1 FROM episodic_memory e
                       WHERE e.id = b.episode_id
                         AND e.forgotten = 0
                         AND e.invalidated = 0
                   )
                   OR (
                       b.supporting_episodes_json != '[]'
                       AND json_valid(b.supporting_episodes_json)
                       AND json_type(b.supporting_episodes_json) = 'array'
                       AND EXISTS (
                           SELECT 1
                           FROM json_each(b.supporting_episodes_json) je
                           JOIN episodic_memory e ON e.id = je.value
                           WHERE e.forgotten = 0 AND e.invalidated = 0
                       )
                   )
               )
             ORDER BY b.created_at_ms DESC, b.rowid DESC
             LIMIT 1",
        )?;
        let mut rows = stmt.query(params![scope_key, claim_key])?;
        match rows.next()? {
            Some(row) => Some(row.get::<_, String>(0)?),
            None => None,
        }
    };

    if let Some(restored_id) = candidate {
        tx.execute(
            "UPDATE belief_ledger
             SET status = ?1, superseded_by = NULL
             WHERE belief_id = ?2",
            params![BeliefStatus::Active.as_str(), restored_id],
        )?;
    }
    Ok(())
}
