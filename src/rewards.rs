//! Reward ledger and Wilson Score Lower Bound reranker
//! (parity with `mnemopi/src/core/rewards.ts`).

use std::collections::BTreeMap;

use oms_mnemopi_kernel::{RewardCounter, SCORE_SCALE};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};

use crate::db::{MnemopiError, i64_to_u64, now_unix_ms, u64_to_i64};

/// 95% two-sided normal quantile (`z = 1.96`) used in Wilson score intervals.
pub const WILSON_Z_95: f64 = 1.96;

/// Neutral Laplace prior helpful count (`Beta(1, 1)`) for verified kernel reward scoring.
const KERNEL_PRIOR_HELPFUL: u64 = 1;
/// Neutral Laplace prior total count (`Beta(1, 1)`) for verified kernel reward scoring.
const KERNEL_PRIOR_TOTAL: u64 = 2;
/// Conservative uncertainty penalty margin in basis points (`15.00%`) for kernel reward scoring.
const KERNEL_SAFETY_MARGIN_BP: u64 = 1_500;

/// Compute the Verus-verified conservative lower-bound reward score in basis points (`0..=10_000`)
/// directly via [`oms_mnemopi_kernel::RewardCounter::conservative_reward_score_bp`].
pub fn conservative_reward_score_bp(successes: u64, trials: u64) -> u64 {
    let helpful = successes.min(trials);
    let harmful = trials.saturating_sub(helpful);
    let counter = RewardCounter::from_counts(helpful, harmful);
    counter
        .conservative_reward_score_bp(
            KERNEL_PRIOR_HELPFUL,
            KERNEL_PRIOR_TOTAL,
            KERNEL_SAFETY_MARGIN_BP,
        )
        .unwrap_or(0)
        .min(SCORE_SCALE)
}

/// Compute the Wilson Score Lower Bound for `successes` out of `trials` with z-score `z`.
///
/// Matches the exact formula in `mnemopi/src/core/rewards.ts`:
/// `(wins + z^2 / 2 - z * sqrt(n * p * (1 - p) + z^2 / 4)) / (n + z^2)`.
/// Returns `0.0` when `trials == 0`.
#[expect(
    clippy::cast_precision_loss,
    reason = "counts only lose precision above 2^53 and feed an approximate statistic"
)]
pub fn wilson_lower_bound(successes: u64, trials: u64, z: f64) -> f64 {
    if trials == 0 || !z.is_finite() || z < 0.0 {
        return 0.0;
    }
    let wins = successes.min(trials) as f64;
    let count = trials as f64;
    let proportion = wins / count;
    let z2 = z * z;
    let radius = z
        * (count * proportion * (1.0 - proportion) + z2 / 4.0)
            .max(0.0)
            .sqrt();
    ((wins + z2 / 2.0 - radius) / (count + z2)).clamp(0.0, 1.0)
}

/// Compute the Wilson Score Upper Bound for `successes` out of `trials` with z-score `z`.
/// Returns `1.0` when `trials == 0`.
#[expect(
    clippy::cast_precision_loss,
    reason = "counts only lose precision above 2^53 and feed an approximate statistic"
)]
pub fn wilson_upper_bound(successes: u64, trials: u64, z: f64) -> f64 {
    if trials == 0 || !z.is_finite() || z < 0.0 {
        return 1.0;
    }
    let wins = successes.min(trials) as f64;
    let count = trials as f64;
    let proportion = wins / count;
    let z2 = z * z;
    let radius = z
        * (count * proportion * (1.0 - proportion) + z2 / 4.0)
            .max(0.0)
            .sqrt();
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
    let helpful = successes.min(trials);
    let failures = trials - helpful;
    let success_lb = wilson_lower_bound(helpful, trials, z);
    let failure_lb = wilson_lower_bound(failures, trials, z);
    (1.0 + 0.75 * success_lb - 0.50 * failure_lb).clamp(0.25, 2.0)
}

/// Persisted reward record for an episode with derived Wilson score & verified kernel statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RewardEntry {
    pub episode_id: String,
    pub scope_key: String,
    pub successes: u64,
    pub trials: u64,
    pub updated_at_ms: u64,
    pub wilson_lower: f64,
    pub multiplier: f64,
    /// Verus-verified conservative lower-bound reward score in basis points (`0..=10_000`).
    #[serde(default)]
    pub conservative_score_bp: u64,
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
        let conservative_score_bp = conservative_reward_score_bp(successes, trials);
        Self {
            episode_id,
            scope_key,
            successes,
            trials,
            updated_at_ms,
            wilson_lower,
            multiplier,
            conservative_score_bp,
        }
    }
}

/// Stateless operations over the SQLite `reward_ledger` table.
pub struct RewardLedger;

impl RewardLedger {
    /// Record a binary outcome (`success = true` or `false`) for `episode_id` using the
    /// Verus-verified non-wrapping [`oms_mnemopi_kernel::RewardCounter`].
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

        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let existing: Option<(i64, i64)> = tx
            .query_row(
                "SELECT successes, trials FROM reward_ledger WHERE episode_id = ?1",
                params![episode_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let (prev_successes, prev_trials) = match existing {
            Some((stored_successes, stored_trials)) => (
                i64_to_u64(stored_successes, "successes")?,
                i64_to_u64(stored_trials, "trials")?,
            ),
            None => (0, 0),
        };

        let prev_helpful = prev_successes.min(prev_trials);
        let prev_harmful = prev_trials.saturating_sub(prev_helpful);
        let mut counter = RewardCounter::from_counts(prev_helpful, prev_harmful);
        if success {
            counter.record_helpful().map_err(|error| {
                MnemopiError::InvalidArgument(format!("reward counter overflow: {error:?}"))
            })?;
        } else {
            counter.record_harmful().map_err(|error| {
                MnemopiError::InvalidArgument(format!("reward counter overflow: {error:?}"))
            })?;
        }
        let new_trials = counter
            .helpful
            .checked_add(counter.harmful)
            .ok_or_else(|| {
                MnemopiError::InvalidArgument("reward trials counter overflow".to_owned())
            })?;
        let new_succ_i64 = u64_to_i64(counter.helpful, "successes")?;
        let new_trials_i64 = u64_to_i64(new_trials, "trials")?;

        tx.execute(
            "INSERT INTO reward_ledger (episode_id, scope_key, successes, trials, updated_at_ms)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(episode_id) DO UPDATE SET
                 scope_key = excluded.scope_key,
                 successes = excluded.successes,
                 trials = excluded.trials,
                 updated_at_ms = excluded.updated_at_ms",
            params![episode_id, scope_key, new_succ_i64, new_trials_i64, ts_i64],
        )?;
        tx.commit()?;

        Ok(RewardEntry::from_counts(
            episode_id.to_owned(),
            scope_key.to_owned(),
            counter.helpful,
            new_trials,
            ts,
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
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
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
        let rows = stmt.query_map(params![scope_key], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, i64>(3)?,
                row.get::<_, i64>(4)?,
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
