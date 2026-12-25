//! Belief ledger, contradiction detection, surprise scoring, and episode belief
//! projection (parity with `mnemopi/src/core/beliefs.ts`).

use std::{
    collections::{BTreeMap, BTreeSet},
    slice,
};

use oms_mnemopi_kernel::{
    BeliefEpoch as KernelBeliefEpoch, BeliefId as KernelBeliefId,
    BeliefLedgerState as KernelBeliefLedger, BeliefStatus as KernelBeliefStatus, MAX_CONFIDENCE_BP,
    SubjectSlotHash,
};
use rusqlite::{Connection, Transaction, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::db::{MnemopiError, canonical_text, now_unix_ms, sanitize_finite_f64, u64_to_i64};

/// Compute the deterministic 64-bit [`SubjectSlotHash`] for a normalized `(scope_key, claim_key)`
/// belief slot used by the verified [`oms_mnemopi_kernel::BeliefLedgerState`] reducer.
pub fn subject_slot_hash(scope_key: &str, claim_key: &str) -> SubjectSlotHash {
    let mut hasher = Sha256::new();
    hasher.update(scope_key.as_bytes());
    hasher.update(b"\x00");
    hasher.update(claim_key.as_bytes());
    let [b0, b1, b2, b3, b4, b5, b6, b7, ..] = <[u8; 32]>::from(hasher.finalize());
    SubjectSlotHash::new(u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]))
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is clamped to 0..=1 before scaling by MAX_CONFIDENCE_BP"
)]
fn confidence_to_bp(confidence: f64) -> u16 {
    let clamped = sanitize_finite_f64(confidence, 0.5, 0.0, 1.0);
    let bp = (clamped * f64::from(MAX_CONFIDENCE_BP)).round();
    (bp as u16).min(MAX_CONFIDENCE_BP)
}

fn kernel_status_to_db(status: KernelBeliefStatus) -> BeliefStatus {
    match status {
        KernelBeliefStatus::Active => BeliefStatus::Active,
        KernelBeliefStatus::Superseded { .. } | KernelBeliefStatus::Retracted { .. } => {
            BeliefStatus::Superseded
        }
        KernelBeliefStatus::Contradicted { .. } => BeliefStatus::Contradicted,
    }
}

/// Lifecycle status of a claim recorded in `belief_ledger`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BeliefStatus {
    Active,
    Superseded,
    Contradicted,
}

impl BeliefStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "Active",
            Self::Superseded => "Superseded",
            Self::Contradicted => "Contradicted",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, MnemopiError> {
        match raw {
            "Active" | "active" => Ok(Self::Active),
            "Superseded" | "superseded" => Ok(Self::Superseded),
            "Contradicted" | "contradicted" => Ok(Self::Contradicted),
            other => Err(MnemopiError::Internal(format!(
                "corrupt belief status `{other}`"
            ))),
        }
    }
}

/// Authority level of an observed belief claim (mirrors `beliefs.ts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BeliefAuthority {
    User,
    Tool,
    Inferred,
}

impl BeliefAuthority {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Tool => "tool",
            Self::Inferred => "inferred",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw {
            "tool" => Self::Tool,
            "inferred" => Self::Inferred,
            _ => Self::User,
        }
    }

    /// Veracity weight matching `beliefs.ts` (`user = 1.0`, `tool` w/ evidence `= 0.9`, `inferred = 0.5`).
    pub fn reliability(self, has_evidence: bool) -> f64 {
        match self {
            Self::User => 1.0,
            Self::Tool if has_evidence => 0.9,
            Self::Tool => 0.8,
            Self::Inferred => 0.5,
        }
    }
}

/// Projected belief status for an entire episode during recall suppression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpisodeBeliefStatus {
    /// Episode has at least one active belief and no contradicted/superseded beliefs.
    Active,
    /// Episode has no recorded beliefs.
    Neutral,
    /// Episode has a superseded belief and should be suppressed/demoted in recall.
    Superseded,
    /// Episode has a contradicted belief and should be suppressed/demoted in recall.
    Contradicted,
}

impl EpisodeBeliefStatus {
    /// Returns `true` if the episode carries a contradicted or superseded belief.
    pub const fn is_suppressed(self) -> bool {
        matches!(self, Self::Contradicted | Self::Superseded)
    }
}

/// Input to record a belief claim in [`BeliefLedger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BeliefObservation {
    pub scope_key: String,
    pub claim_key: String,
    pub stance: String,
    pub evidence_digest: String,
    pub episode_id: String,
    pub authority: BeliefAuthority,
    pub is_correction: bool,
    pub created_at_ms: Option<u64>,
}

impl BeliefObservation {
    /// Construct a user-authority belief observation with an automatically hashed evidence digest.
    pub fn new(
        scope_key: impl Into<String>,
        claim_key: impl Into<String>,
        stance: impl Into<String>,
        episode_id: impl Into<String>,
    ) -> Self {
        let claim = claim_key.into();
        let stance_s = stance.into();
        let ep = episode_id.into();
        let digest = hex::encode(Sha256::digest(
            format!("{claim}:{stance_s}:{ep}").as_bytes(),
        ));
        Self {
            scope_key: scope_key.into(),
            claim_key: claim,
            stance: stance_s,
            evidence_digest: digest,
            episode_id: ep,
            authority: BeliefAuthority::User,
            is_correction: false,
            created_at_ms: None,
        }
    }
}

/// Persisted belief entry from `belief_ledger`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeliefRecord {
    pub belief_id: String,
    pub scope_key: String,
    pub claim_key: String,
    pub stance: String,
    pub evidence_digest: String,
    pub status: BeliefStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    pub episode_id: String,
    pub surprise_score: f64,
    pub confidence: f64,
    pub authority: BeliefAuthority,
    pub is_correction: bool,
    pub created_at_ms: u64,
}

/// Result of recording a belief observation, reporting any detected contradictions or supersessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeliefObserveOutcome {
    pub belief: BeliefRecord,
    pub confirmation: bool,
    pub contradicted_belief_ids: Vec<String>,
    pub superseded_belief_ids: Vec<String>,
    pub surprise_score: f64,
}

/// How [`BeliefLedger::detach_episodes_tx`] handles a belief row whose last supporting episode is
/// removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EpisodeRemovalMode {
    /// Delete the row once no supporting episodes remain (used by `Forget` and retention removal).
    DeleteIfEmpty,
    /// Transition an `Active` row to `Superseded` once no supporting episodes remain (used by
    /// `Invalidate`).
    SupersedeActiveIfEmpty,
}

fn parse_supporting_episodes(
    belief_id: &str,
    supporting_json: &str,
) -> Result<Vec<String>, MnemopiError> {
    serde_json::from_str(supporting_json).map_err(|error| {
        MnemopiError::Internal(format!(
            "corrupt supporting episodes for belief `{belief_id}`: {error}"
        ))
    })
}

/// Stateless operations over the SQLite `belief_ledger` table.
pub struct BeliefLedger;

impl BeliefLedger {
    /// Observe a claim, detecting confirmations, contradictions, and corrections atomically.
    ///
    /// - Matching active stance confirms the belief and increases confidence via the bounded
    ///   veracity update `conf += (1 - conf) * reliability * 0.3`.
    /// - Conflicting active stance computes `surprise_score = prior_confidence * reliability`
    ///   and marks conflicting prior active beliefs as `Contradicted` (or `Superseded` when
    ///   `is_correction == true`), ensuring stale episodes are suppressed in recall.
    pub fn observe(
        conn: &mut Connection,
        obs: BeliefObservation,
    ) -> Result<BeliefObserveOutcome, MnemopiError> {
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let outcome = Self::observe_tx(&tx, obs)?;
        tx.commit()?;
        Ok(outcome)
    }

    /// [`Self::observe`] as a part of a larger transaction.
    pub(crate) fn observe_tx(
        tx: &Transaction<'_>,
        obs: BeliefObservation,
    ) -> Result<BeliefObserveOutcome, MnemopiError> {
        let claim_key = canonical_text(&obs.claim_key);
        let stance = canonical_text(&obs.stance);
        if obs.scope_key.trim().is_empty() || claim_key.is_empty() || stance.is_empty() {
            return Err(MnemopiError::InvalidArgument(
                "scope_key, claim_key, and stance must not be empty".to_owned(),
            ));
        }
        let created_at_ms = obs.created_at_ms.unwrap_or_else(now_unix_ms);
        let created_i64 = u64_to_i64(created_at_ms, "created_at_ms")?;
        let rel = obs.authority.reliability(!obs.evidence_digest.is_empty());

        let existing_active: Vec<BeliefRecord> = {
            let mut stmt = tx.prepare(
                "SELECT belief_id, scope_key, claim_key, stance, evidence_digest, status,
                        superseded_by, episode_id, surprise_score, confidence, authority,
                        is_correction, created_at_ms
                 FROM belief_ledger
                 WHERE scope_key = ?1 AND claim_key = ?2 AND lower(status) = 'active'
                 ORDER BY created_at_ms ASC, belief_id ASC",
            )?;
            let rows = stmt.query_map(params![obs.scope_key, claim_key], map_belief_row)?;
            let mut list = Vec::new();
            for row in rows {
                list.push(row?);
            }
            list
        };

        // Drive the Verus-verified `oms_mnemopi_kernel::BeliefLedgerState` reducer to enforce
        // monotonic IDs, bounded confidence basis points, causal ordering, and the Single Active
        // Uncontested Slot Invariant for `(scope_key, claim_key)`.
        let slot_hash = subject_slot_hash(&obs.scope_key, &claim_key);
        let mut kernel = KernelBeliefLedger::new(KernelBeliefEpoch::new(0));
        let mut seeded_ids: Vec<(String, KernelBeliefId)> =
            Vec::with_capacity(existing_active.len());
        for row in &existing_active {
            let kid = kernel
                .assert_superseding_belief(slot_hash, confidence_to_bp(row.confidence))
                .map_err(|error| {
                    MnemopiError::Internal(format!("mnemopi kernel belief seed failed: {error:?}"))
                })?;
            seeded_ids.push((row.belief_id.clone(), kid));
        }

        let mut confirmation = false;
        let mut prior_same: Option<&BeliefRecord> = None;
        let mut prior_conflict_conf: f64 = 0.0;
        let mut conflicting_ids: Vec<(String, KernelBeliefId)> = Vec::new();

        for (row, &(_, kid)) in existing_active.iter().zip(seeded_ids.iter()) {
            if row.stance == stance {
                if row.evidence_digest != obs.evidence_digest || row.episode_id != obs.episode_id {
                    confirmation = true;
                }
                if prior_same.is_none_or(|prev| row.confidence >= prev.confidence) {
                    prior_same = Some(row);
                }
            } else {
                prior_conflict_conf = prior_conflict_conf.max(row.confidence);
                conflicting_ids.push((row.belief_id.clone(), kid));
            }
        }

        let mut contradicted_belief_ids = Vec::new();
        let mut superseded_belief_ids = Vec::new();

        let (belief, surprise_score) = if !conflicting_ids.is_empty() {
            // Conflict inside the same claim slot: surprise = prior_confidence * reliability.
            let surprise = prior_conflict_conf * rel;
            let new_confidence = (0.5 * rel).clamp(0.0, 1.0);
            let new_conf_bp = confidence_to_bp(new_confidence);

            let active_target_kid = kernel
                .active_belief_for_slot(slot_hash)
                .map(|entry| entry.id);

            let new_kid = if obs.is_correction {
                kernel.assert_superseding_belief(slot_hash, new_conf_bp)
            } else if let Some(target_kid) = active_target_kid {
                kernel.assert_contradicting_belief(target_kid, slot_hash, new_conf_bp)
            } else {
                kernel.assert_superseding_belief(slot_hash, new_conf_bp)
            }
            .map_err(|error| {
                MnemopiError::Internal(format!("mnemopi kernel belief revision failed: {error:?}"))
            })?;

            if !kernel.check_inv() {
                return Err(MnemopiError::Internal(
                    "mnemopi kernel belief ledger invariant check failed".to_owned(),
                ));
            }
            let recallable = kernel.filter_recallable_belief_ids();
            if recallable != [new_kid] {
                return Err(MnemopiError::Internal(
                    "mnemopi kernel single-active recall invariant violated".to_owned(),
                ));
            }

            let belief_id = format!("bel_{}", uuid::Uuid::new_v4().simple());

            // Transition prior active rows BEFORE inserting the new Active row so the
            // SQLite `idx_beliefs_single_active` partial unique index holds atomically.
            for (old_id, old_kid) in &conflicting_ids {
                let kernel_entry = kernel.get_belief(*old_kid).ok_or_else(|| {
                    MnemopiError::Internal("missing prior belief in kernel ledger".to_owned())
                })?;
                if !kernel_entry.status.is_suppressed() {
                    return Err(MnemopiError::Internal(
                        "conflicting prior belief was not suppressed by kernel".to_owned(),
                    ));
                }
                let next_status = kernel_status_to_db(kernel_entry.status);
                tx.execute(
                    "UPDATE belief_ledger
                     SET status = ?1, superseded_by = ?2
                     WHERE belief_id = ?3",
                    params![next_status.as_str(), belief_id, old_id],
                )?;
                if next_status == BeliefStatus::Superseded {
                    superseded_belief_ids.push(old_id.clone());
                } else {
                    contradicted_belief_ids.push(old_id.clone());
                }
            }

            tx.execute(
                "INSERT INTO belief_ledger
                    (belief_id, scope_key, claim_key, stance, evidence_digest, status,
                     superseded_by, episode_id, surprise_score, confidence, authority,
                     is_correction, created_at_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, ?7, ?8, ?9, ?10, ?11, ?12)",
                params![
                    belief_id,
                    obs.scope_key,
                    claim_key,
                    stance,
                    obs.evidence_digest,
                    BeliefStatus::Active.as_str(),
                    obs.episode_id,
                    surprise,
                    new_confidence,
                    obs.authority.as_str(),
                    i64::from(obs.is_correction),
                    created_i64,
                ],
            )?;

            (
                BeliefRecord {
                    belief_id,
                    scope_key: obs.scope_key,
                    claim_key,
                    stance,
                    evidence_digest: obs.evidence_digest,
                    status: BeliefStatus::Active,
                    superseded_by: None,
                    episode_id: obs.episode_id,
                    surprise_score: surprise,
                    confidence: new_confidence,
                    authority: obs.authority,
                    is_correction: obs.is_correction,
                    created_at_ms,
                },
                surprise,
            )
        } else if let Some(prev) = prior_same {
            // Matching-stance confirmation reinforces the single active belief in place
            // after validating the transition via the verified `oms_mnemopi_kernel` reducer,
            // guaranteeing strictly ONE `Active` row per `(scope_key, claim_key)`.
            let new_confidence = if confirmation {
                (prev.confidence + (1.0 - prev.confidence) * rel * 0.3).clamp(0.0, 1.0)
            } else {
                prev.confidence
            };
            let new_conf_bp = confidence_to_bp(new_confidence);
            let new_kid = kernel
                .assert_superseding_belief(slot_hash, new_conf_bp)
                .map_err(|error| {
                    MnemopiError::Internal(format!(
                        "mnemopi kernel confirmation transition failed: {error:?}"
                    ))
                })?;
            if !kernel.check_inv() {
                return Err(MnemopiError::Internal(
                    "mnemopi kernel belief ledger invariant check failed".to_owned(),
                ));
            }
            let recallable = kernel.filter_recallable_belief_ids();
            if recallable != [new_kid] {
                return Err(MnemopiError::Internal(
                    "mnemopi kernel single-active confirmation invariant violated".to_owned(),
                ));
            }

            let updated_created_ms = prev.created_at_ms.max(created_at_ms);
            let updated_created_i64 = u64_to_i64(updated_created_ms, "created_at_ms")?;

            // Track all supporting episode IDs (prior primary + prior supporting + new confirming
            // episode) so all confirming episodes remain Active while active and are uniformly
            // suppressed if this belief is later contradicted or superseded.
            let prev_supporting_json: String = tx.query_row(
                "SELECT supporting_episodes_json FROM belief_ledger WHERE belief_id = ?1",
                params![prev.belief_id],
                |row| row.get(0),
            )?;
            let mut supporting = parse_supporting_episodes(&prev.belief_id, &prev_supporting_json)?;
            if !supporting.contains(&prev.episode_id) {
                supporting.push(prev.episode_id.clone());
            }
            if !supporting.contains(&obs.episode_id) {
                supporting.push(obs.episode_id.clone());
            }
            let supporting_json = serde_json::to_string(&supporting)?;

            // Reinforce the existing active row in place (preserving single-active invariant).
            tx.execute(
                "UPDATE belief_ledger
                 SET evidence_digest = ?1,
                     episode_id = ?2,
                     supporting_episodes_json = ?3,
                     confidence = ?4,
                     authority = ?5,
                     is_correction = ?6,
                     created_at_ms = ?7,
                     status = 'Active',
                     superseded_by = NULL
                 WHERE belief_id = ?8",
                params![
                    obs.evidence_digest,
                    obs.episode_id,
                    supporting_json,
                    new_confidence,
                    obs.authority.as_str(),
                    i64::from(obs.is_correction),
                    updated_created_i64,
                    prev.belief_id,
                ],
            )?;

            (
                BeliefRecord {
                    belief_id: prev.belief_id.clone(),
                    scope_key: obs.scope_key,
                    claim_key,
                    stance,
                    evidence_digest: obs.evidence_digest,
                    status: BeliefStatus::Active,
                    superseded_by: None,
                    episode_id: obs.episode_id,
                    surprise_score: 0.0,
                    confidence: new_confidence,
                    authority: obs.authority,
                    is_correction: obs.is_correction,
                    created_at_ms: updated_created_ms,
                },
                0.0,
            )
        } else {
            // Fresh belief assertion for an empty claim slot.
            let new_confidence = (0.5 * rel).clamp(0.0, 1.0);
            let new_conf_bp = confidence_to_bp(new_confidence);
            let new_kid = kernel
                .assert_superseding_belief(slot_hash, new_conf_bp)
                .map_err(|error| {
                    MnemopiError::Internal(format!(
                        "mnemopi kernel belief insert failed: {error:?}"
                    ))
                })?;
            if !kernel.check_inv() {
                return Err(MnemopiError::Internal(
                    "mnemopi kernel belief ledger invariant check failed".to_owned(),
                ));
            }
            let recallable = kernel.filter_recallable_belief_ids();
            if recallable != [new_kid] {
                return Err(MnemopiError::Internal(
                    "mnemopi kernel single-active insert invariant violated".to_owned(),
                ));
            }

            let belief_id = format!("bel_{}", uuid::Uuid::new_v4().simple());
            tx.execute(
                "INSERT INTO belief_ledger
                    (belief_id, scope_key, claim_key, stance, evidence_digest, status,
                     superseded_by, episode_id, surprise_score, confidence, authority,
                     is_correction, created_at_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, ?7, ?8, ?9, ?10, ?11, ?12)",
                params![
                    belief_id,
                    obs.scope_key,
                    claim_key,
                    stance,
                    obs.evidence_digest,
                    BeliefStatus::Active.as_str(),
                    obs.episode_id,
                    0.0_f64,
                    new_confidence,
                    obs.authority.as_str(),
                    i64::from(obs.is_correction),
                    created_i64,
                ],
            )?;

            (
                BeliefRecord {
                    belief_id,
                    scope_key: obs.scope_key,
                    claim_key,
                    stance,
                    evidence_digest: obs.evidence_digest,
                    status: BeliefStatus::Active,
                    superseded_by: None,
                    episode_id: obs.episode_id,
                    surprise_score: 0.0,
                    confidence: new_confidence,
                    authority: obs.authority,
                    is_correction: obs.is_correction,
                    created_at_ms,
                },
                0.0,
            )
        };

        Ok(BeliefObserveOutcome {
            belief,
            confirmation,
            contradicted_belief_ids,
            superseded_belief_ids,
            surprise_score,
        })
    }

    /// Detach removed episodes from every referencing belief row, preserving any row that still
    /// has surviving supporting episodes and deleting rows with none left.
    pub(crate) fn remove_episodes_tx(
        tx: &Transaction<'_>,
        scope_key: Option<&str>,
        episode_ids: &[String],
    ) -> Result<(), MnemopiError> {
        Self::detach_episodes_tx(
            tx,
            scope_key,
            episode_ids,
            EpisodeRemovalMode::DeleteIfEmpty,
        )
    }

    /// Detach an invalidated episode from every referencing belief row in `scope_key`, superseding
    /// an active belief only once no surviving supporting episodes remain.
    pub(crate) fn invalidate_episode_tx(
        tx: &Transaction<'_>,
        scope_key: &str,
        episode_id: &str,
    ) -> Result<(), MnemopiError> {
        let episode_id = episode_id.to_owned();
        Self::detach_episodes_tx(
            tx,
            Some(scope_key),
            slice::from_ref(&episode_id),
            EpisodeRemovalMode::SupersedeActiveIfEmpty,
        )
    }

    fn detach_episodes_tx(
        tx: &Transaction<'_>,
        scope_key: Option<&str>,
        episode_ids: &[String],
        mode: EpisodeRemovalMode,
    ) -> Result<(), MnemopiError> {
        if episode_ids.is_empty() {
            return Ok(());
        }
        let removed: BTreeSet<&str> = episode_ids.iter().map(String::as_str).collect();
        let ids_json = serde_json::to_string(episode_ids)?;

        let affected: Vec<(String, String, String, String)> = if let Some(skey) = scope_key {
            let mut stmt = tx.prepare(
                "SELECT belief_id, episode_id, supporting_episodes_json, status
                 FROM belief_ledger
                 WHERE scope_key = ?1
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
            let rows = stmt.query_map(params![skey, ids_json], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })?;
            rows.collect::<Result<Vec<_>, _>>()?
        } else {
            let mut stmt = tx.prepare(
                "SELECT belief_id, episode_id, supporting_episodes_json, status
                 FROM belief_ledger
                 WHERE (
                       episode_id IN (SELECT value FROM json_each(?1))
                       OR (
                           supporting_episodes_json != '[]'
                           AND json_valid(supporting_episodes_json)
                           AND json_type(supporting_episodes_json) = 'array'
                           AND EXISTS (
                               SELECT 1
                               FROM json_each(supporting_episodes_json)
                               WHERE value IN (SELECT value FROM json_each(?1))
                           )
                       )
                   )",
            )?;
            let rows = stmt.query_map(params![ids_json], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })?;
            rows.collect::<Result<Vec<_>, _>>()?
        };

        for (belief_id, primary_episode_id, supporting_json, status_str) in affected {
            let supporting = parse_supporting_episodes(&belief_id, &supporting_json)?;
            let mut surviving = Vec::with_capacity(supporting.len().saturating_add(1));
            for ep_id in supporting {
                if !removed.contains(ep_id.as_str()) && !surviving.contains(&ep_id) {
                    surviving.push(ep_id);
                }
            }
            if !removed.contains(primary_episode_id.as_str())
                && !surviving.contains(&primary_episode_id)
            {
                surviving.push(primary_episode_id.clone());
            }

            if let Some(fallback_episode_id) = surviving.last() {
                let next_episode_id = if removed.contains(primary_episode_id.as_str()) {
                    fallback_episode_id.as_str()
                } else {
                    primary_episode_id.as_str()
                };
                let next_supporting_json = serde_json::to_string(&surviving)?;
                tx.execute(
                    "UPDATE belief_ledger
                     SET episode_id = ?1, supporting_episodes_json = ?2
                     WHERE belief_id = ?3",
                    params![next_episode_id, next_supporting_json, belief_id],
                )?;
            } else {
                match mode {
                    EpisodeRemovalMode::DeleteIfEmpty => {
                        tx.execute(
                            "DELETE FROM belief_ledger WHERE belief_id = ?1",
                            params![belief_id],
                        )?;
                    }
                    EpisodeRemovalMode::SupersedeActiveIfEmpty => {
                        let status = BeliefStatus::parse(&status_str)?;
                        if status == BeliefStatus::Active {
                            tx.execute(
                                "UPDATE belief_ledger
                                 SET status = ?1, supporting_episodes_json = '[]'
                                 WHERE belief_id = ?2",
                                params![BeliefStatus::Superseded.as_str(), belief_id],
                            )?;
                        } else if supporting_json != "[]" {
                            tx.execute(
                                "UPDATE belief_ledger
                                 SET supporting_episodes_json = '[]'
                                 WHERE belief_id = ?1",
                                params![belief_id],
                            )?;
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Explicitly update the status of a belief record.
    pub fn mark_status(
        conn: &Connection,
        belief_id: &str,
        status: BeliefStatus,
    ) -> Result<bool, MnemopiError> {
        let changed = conn.execute(
            "UPDATE belief_ledger SET status = ?1 WHERE belief_id = ?2",
            params![status.as_str(), belief_id],
        )?;
        Ok(changed > 0)
    }

    /// Project belief statuses onto a set of episode IDs within `scope_key`.
    ///
    /// Priority: `Contradicted` > `Superseded` > `Active` > `Neutral`.
    pub fn project_episode_statuses(
        conn: &Connection,
        scope_key: &str,
        episode_ids: &[String],
    ) -> Result<BTreeMap<String, EpisodeBeliefStatus>, MnemopiError> {
        let mut out = BTreeMap::new();
        if episode_ids.is_empty() {
            return Ok(out);
        }
        let mut stmt = conn.prepare(
            "SELECT episode_id, supporting_episodes_json, status
             FROM belief_ledger
             WHERE scope_key = ?1",
        )?;
        let mut by_episode: BTreeMap<String, Vec<BeliefStatus>> = BTreeMap::new();
        let rows = stmt.query_map(params![scope_key], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        })?;
        for row in rows {
            let (ep_id, supporting_json, status_str) = row?;
            let status = BeliefStatus::parse(&status_str)?;
            by_episode.entry(ep_id).or_default().push(status);
            if let Ok(extra_eps) = serde_json::from_str::<Vec<String>>(&supporting_json) {
                for sup_ep in extra_eps {
                    by_episode.entry(sup_ep).or_default().push(status);
                }
            }
        }

        for ep_id in episode_ids {
            let projected = match by_episode.get(ep_id) {
                None => EpisodeBeliefStatus::Neutral,
                Some(statuses) => {
                    if statuses.contains(&BeliefStatus::Contradicted) {
                        EpisodeBeliefStatus::Contradicted
                    } else if statuses.contains(&BeliefStatus::Superseded) {
                        EpisodeBeliefStatus::Superseded
                    } else if statuses.contains(&BeliefStatus::Active) {
                        EpisodeBeliefStatus::Active
                    } else {
                        EpisodeBeliefStatus::Neutral
                    }
                }
            };
            out.insert(ep_id.clone(), projected);
        }
        Ok(out)
    }

    /// List all beliefs for `scope_key`.
    pub fn list_beliefs(
        conn: &Connection,
        scope_key: &str,
    ) -> Result<Vec<BeliefRecord>, MnemopiError> {
        let mut stmt = conn.prepare(
            "SELECT belief_id, scope_key, claim_key, stance, evidence_digest, status,
                    superseded_by, episode_id, surprise_score, confidence, authority,
                    is_correction, created_at_ms
             FROM belief_ledger
             WHERE scope_key = ?1
             ORDER BY created_at_ms ASC, belief_id ASC",
        )?;
        let rows = stmt.query_map(params![scope_key], map_belief_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// List only `Active` beliefs for `scope_key`.
    pub fn list_active_beliefs(
        conn: &Connection,
        scope_key: &str,
    ) -> Result<Vec<BeliefRecord>, MnemopiError> {
        let mut stmt = conn.prepare(
            "SELECT belief_id, scope_key, claim_key, stance, evidence_digest, status,
                    superseded_by, episode_id, surprise_score, confidence, authority,
                    is_correction, created_at_ms
             FROM belief_ledger
             WHERE scope_key = ?1 AND lower(status) = 'active'
             ORDER BY confidence DESC, created_at_ms DESC, belief_id ASC",
        )?;
        let rows = stmt.query_map(params![scope_key], map_belief_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// List `Active` beliefs in `scope_key` supported by at least one episode in `episode_ids`.
    pub(crate) fn list_active_beliefs_for_episodes(
        conn: &Connection,
        scope_key: &str,
        episode_ids: &[&str],
    ) -> Result<Vec<BeliefRecord>, MnemopiError> {
        if episode_ids.is_empty() {
            return Ok(Vec::new());
        }
        let ids_json = serde_json::to_string(episode_ids)?;
        let mut stmt = conn.prepare(
            "SELECT belief_id, scope_key, claim_key, stance, evidence_digest, status,
                    superseded_by, episode_id, surprise_score, confidence, authority,
                    is_correction, created_at_ms
             FROM belief_ledger
             WHERE scope_key = ?1
               AND lower(status) = 'active'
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
               )
             ORDER BY confidence DESC, created_at_ms DESC, belief_id ASC",
        )?;
        let rows = stmt.query_map(params![scope_key, ids_json], map_belief_row)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    /// List non-`Active` (historical) beliefs in `scope_key` either supported by an episode in
    /// `episode_ids` or sharing a `claim_key` in `claim_keys`.
    pub(crate) fn list_historical_beliefs_for_episodes_or_claims(
        conn: &Connection,
        scope_key: &str,
        episode_ids: &[&str],
        claim_keys: &[&str],
    ) -> Result<Vec<BeliefRecord>, MnemopiError> {
        if episode_ids.is_empty() && claim_keys.is_empty() {
            return Ok(Vec::new());
        }
        let ids_json = serde_json::to_string(episode_ids)?;
        let claims_json = serde_json::to_string(claim_keys)?;
        let mut stmt = conn.prepare(
            "SELECT belief_id, scope_key, claim_key, stance, evidence_digest, status,
                    superseded_by, episode_id, surprise_score, confidence, authority,
                    is_correction, created_at_ms
             FROM belief_ledger
             WHERE scope_key = ?1
               AND lower(status) != 'active'
               AND (
                   claim_key IN (SELECT value FROM json_each(?3))
                   OR episode_id IN (SELECT value FROM json_each(?2))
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
               )
             ORDER BY created_at_ms DESC, belief_id ASC",
        )?;
        let rows = stmt.query_map(params![scope_key, ids_json, claims_json], map_belief_row)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }
}

fn map_belief_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<BeliefRecord> {
    let status_str: String = row.get(5)?;
    let status = BeliefStatus::parse(&status_str).map_err(|error| {
        rusqlite::Error::FromSqlConversionFailure(5, rusqlite::types::Type::Text, Box::new(error))
    })?;
    let authority_str: String = row.get(10)?;
    let is_corr: i64 = row.get(11)?;
    Ok(BeliefRecord {
        belief_id: row.get(0)?,
        scope_key: row.get(1)?,
        claim_key: row.get(2)?,
        stance: row.get(3)?,
        evidence_digest: row.get(4)?,
        status,
        superseded_by: row.get(6)?,
        episode_id: row.get(7)?,
        surprise_score: row.get(8)?,
        confidence: row.get(9)?,
        authority: BeliefAuthority::parse(&authority_str),
        is_correction: is_corr != 0,
        created_at_ms: u64::try_from(row.get::<_, i64>(12)?).unwrap_or(0),
    })
}
