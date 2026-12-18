//! Reward ledger and Wilson Score Lower Bound reranker
//! (parity with `mnemopi/src/core/rewards.ts`).

use crate::db::{i64_to_u64, now_unix_ms, u64_to_i64, MnemopiError};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// 95% two-sided normal quantile (`z = 1.96`) used in Wilson score intervals.
pub const WILSON_Z_95: f64 = 1.96;

/// Compute the Wilson Score Lower Bound for `successes` out of `trials` with z-score `z`.
///
/// Matches the exact formula in `mnemopi/src/core/rewards.ts`:
/// `(wins + z^2 / 2 - z * sqrt(n * p * (1 - p) + z^2 / 4)) / (n + z^2)`.
/// Returns `0.0` when `trials == 0`.
pub fn wilson_lower_bound(successes: u64, trials: u64, z: f64) -> f64 {
    if trials == 0 || !z.is_finite() || z < 0.0 {
        return 0.0;
    }
    let wins = successes.min(trials) as f64;
    let count = trials as f64;
    let p = wins / count;
    let z2 = z * z;
    let radius = z * (count * p * (1.0 - p) + z2 / 4.0).max(0.0).sqrt();
    ((wins + z2 / 2.0 - radius) / (count + z2)).clamp(0.0, 1.0)
}

/// Compute the Wilson Score Upper Bound for `successes` out of `trials` with z-score `z`.
/// Returns `1.0` when `trials == 0`.
pub fn wilson_upper_bound(successes: u64, trials: u64, z: f64) -> f64 {
    if trials == 0 || !z.is_finite() || z < 0.0 {
        return 1.0;
    }
    let wins = successes.min(trials) as f64;
    let count = trials as f64;
    let p = wins / count;
    let z2 = z * z;
    let radius = z * (count * p * (1.0 - p) + z2 / 4.0).max(0.0).sqrt();
    ((wins + z2 / 2.0 + radius) / (count + z2)).clamp(0.0, 1.0)
}

/// Compute a smooth Wilson-interval rerank multiplier for an episode.
///
/// - Unrewarded episodes (`trials == 0`) receive a neutral `1.0` multiplier.
/// - Positively rewarded episodes are boosted proportionally to `wilson_lower_bound(successes, trials, z)`.
/// - Consistently failing episodes are penalized proportionally to `wilson_lower_bound(failures, trials, z)`.
pub fn reward_rerank_multiplier(successes: u64, trials: u64, z: f64) -> f64 {
    if trials == 0 {
        return 1.0;
    }
    let s = successes.min(trials);
    let failures = trials - s;
    let success_lb = wilson_lower_bound(s, trials, z);
    let failure_lb = wilson_lower_bound(failures, trials, z);
    (1.0 + 0.75 * success_lb - 0.50 * failure_lb).clamp(0.25, 2.0)
}

/// Persisted reward record for an episode with derived Wilson score statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RewardEntry {
    pub episode_id: String,
    pub scope_key: String,
    pub successes: u64,
    pub trials: u64,
    pub updated_at_ms: u64,
    pub wilson_lower: f64,
    pub multiplier: f64,
}

impl RewardEntry {
    fn from_counts(
        episode_id: String,
        scope_key: String,
        successes: u64,
        trials: u64,
        updated_at_ms: u64,
    ) -> Self {
        let wilson_lower = wilson_lower_bound(successes, trials, WILSON_Z_95);
        let multiplier = reward_rerank_multiplier(successes, trials, WILSON_Z_95);
        Self {
            episode_id,
            scope_key,
            successes,
            trials,
            updated_at_ms,
            wilson_lower,
            multiplier,
        }
    }
}

/// Stateless operations over the SQLite `reward_ledger` table.
pub struct RewardLedger;

impl RewardLedger {
    /// Record a binary outcome (`success = true` or `false`) for `episode_id`.
    pub fn record_outcome(
        conn: &mut Connection,
        scope_key: &str,
        episode_id: &str,
        success: bool,
        now_ms: Option<u64>,
    ) -> Result<RewardEntry, MnemopiError> {
        if scope_key.trim().is_empty() || episode_id.trim().is_empty() {
            return Err(MnemopiError::InvalidArgument(
                "scope_key and episode_id must not be empty".to_owned(),
            ));
        }
        let ts = now_ms.unwrap_or_else(now_unix_ms);
        let ts_i64 = u64_to_i64(ts, "updated_at_ms")?;
        let inc_success: i64 = if success { 1 } else { 0 };

        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO reward_ledger (episode_id, scope_key, successes, trials, updated_at_ms)
             VALUES (?1, ?2, ?3, 1, ?4)
             ON CONFLICT(episode_id) DO UPDATE SET
                 scope_key = excluded.scope_key,
                 successes = successes + excluded.successes,
                 trials = trials + 1,
                 updated_at_ms = excluded.updated_at_ms",
            params![episode_id, scope_key, inc_success, ts_i64],
        )?;
        let (succ_i64, trials_i64, updated_i64): (i64, i64, i64) = tx.query_row(
            "SELECT successes, trials, updated_at_ms FROM reward_ledger WHERE episode_id = ?1",
            params![episode_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        tx.commit()?;

        Ok(RewardEntry::from_counts(
            episode_id.to_owned(),
            scope_key.to_owned(),
            i64_to_u64(succ_i64, "successes")?,
            i64_to_u64(trials_i64, "trials")?,
            i64_to_u64(updated_i64, "updated_at_ms")?,
        ))
    }

    /// Fetch reward statistics for a single episode.
    pub fn get_entry(
        conn: &Connection,
        episode_id: &str,
    ) -> Result<Option<RewardEntry>, MnemopiError> {
        let row: Option<(String, i64, i64, i64)> = conn
            .query_row(
                "SELECT scope_key, successes, trials, updated_at_ms
                 FROM reward_ledger WHERE episode_id = ?1",
                params![episode_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;
        match row {
            None => Ok(None),
            Some((scope_key, succ, trials, updated)) => Ok(Some(RewardEntry::from_counts(
                episode_id.to_owned(),
                scope_key,
                i64_to_u64(succ, "successes")?,
                i64_to_u64(trials, "trials")?,
                i64_to_u64(updated, "updated_at_ms")?,
            ))),
        }
    }

    /// Fetch reward entries for all episodes within `scope_key`.
    pub fn list_for_scope(
        conn: &Connection,
        scope_key: &str,
    ) -> Result<BTreeMap<String, RewardEntry>, MnemopiError> {
        let mut stmt = conn.prepare(
            "SELECT episode_id, scope_key, successes, trials, updated_at_ms
             FROM reward_ledger WHERE scope_key = ?1",
        )?;
        let rows = stmt.query_map(params![scope_key], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, i64>(4)?,
            ))
        })?;
        let mut map = BTreeMap::new();
        for row in rows {
            let (ep_id, skey, succ, trials, updated) = row?;
            let entry = RewardEntry::from_counts(
                ep_id.clone(),
                skey,
                i64_to_u64(succ, "successes")?,
                i64_to_u64(trials, "trials")?,
                i64_to_u64(updated, "updated_at_ms")?,
            );
            map.insert(ep_id, entry);
        }
        Ok(map)
    }
}
