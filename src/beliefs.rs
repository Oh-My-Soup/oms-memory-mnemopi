//! Belief ledger, contradiction detection, surprise scoring, and episode belief
//! projection (parity with `mnemopi/src/core/beliefs.ts`).

use crate::db::{canonical_text, now_unix_ms, u64_to_i64, MnemopiError};
use rusqlite::{params, Connection, TransactionBehavior};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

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

        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let existing_active: Vec<BeliefRecord> = {
            let mut stmt = tx.prepare(
                "SELECT belief_id, scope_key, claim_key, stance, evidence_digest, status,
                        episode_id, surprise_score, confidence, authority, is_correction, created_at_ms
                 FROM belief_ledger
                 WHERE scope_key = ?1 AND claim_key = ?2 AND status = 'Active'
                 ORDER BY created_at_ms ASC, belief_id ASC",
            )?;
            let rows = stmt.query_map(params![obs.scope_key, claim_key], map_belief_row)?;
            let mut list = Vec::new();
            for row in rows {
                list.push(row?);
            }
            list
        };

        let mut confirmation = false;
        let mut prior_same_conf: Option<f64> = None;
        let mut prior_conflict_conf: f64 = 0.0;
        let mut conflicting_ids: Vec<String> = Vec::new();

        for row in &existing_active {
            if row.stance == stance {
                if row.evidence_digest != obs.evidence_digest || row.episode_id != obs.episode_id {
                    confirmation = true;
                }
                prior_same_conf = Some(prior_same_conf.map_or(row.confidence, |c| c.max(row.confidence)));
            } else {
                prior_conflict_conf = prior_conflict_conf.max(row.confidence);
                conflicting_ids.push(row.belief_id.clone());
            }
        }

        let mut contradicted_belief_ids = Vec::new();
        let mut superseded_belief_ids = Vec::new();

        let (surprise_score, new_confidence) = if !conflicting_ids.is_empty() {
            // Conflict inside the same claim slot: surprise = prior_confidence * reliability.
            let surprise = prior_conflict_conf * rel;
            let next_status = if obs.is_correction {
                BeliefStatus::Superseded
            } else {
                BeliefStatus::Contradicted
            };
            for old_id in &conflicting_ids {
                tx.execute(
                    "UPDATE belief_ledger SET status = ?1 WHERE belief_id = ?2",
                    params![next_status.as_str(), old_id],
                )?;
                if next_status == BeliefStatus::Superseded {
                    superseded_belief_ids.push(old_id.clone());
                } else {
                    contradicted_belief_ids.push(old_id.clone());
                }
            }
            (surprise, (0.5 * rel).clamp(0.0, 1.0))
        } else if let Some(prev_conf) = prior_same_conf {
            // Independent confirmation bounded confidence update (beliefs.ts line 189).
            let updated = if confirmation {
                (prev_conf + (1.0 - prev_conf) * rel * 0.3).clamp(0.0, 1.0)
            } else {
                prev_conf
            };
            (0.0, updated)
        } else {
            (0.0, (0.5 * rel).clamp(0.0, 1.0))
        };

        let belief_id = format!("bel_{}", uuid::Uuid::new_v4().simple());
        tx.execute(
            "INSERT INTO belief_ledger
                (belief_id, scope_key, claim_key, stance, evidence_digest, status, episode_id,
                 surprise_score, confidence, authority, is_correction, created_at_ms)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                belief_id,
                obs.scope_key,
                claim_key,
                stance,
                obs.evidence_digest,
                BeliefStatus::Active.as_str(),
                obs.episode_id,
                surprise_score,
                new_confidence,
                obs.authority.as_str(),
                i64::from(obs.is_correction),
                created_i64,
            ],
        )?;

        tx.commit()?;

        let belief = BeliefRecord {
            belief_id,
            scope_key: obs.scope_key,
            claim_key,
            stance,
            evidence_digest: obs.evidence_digest,
            status: BeliefStatus::Active,
            episode_id: obs.episode_id,
            surprise_score,
            confidence: new_confidence,
            authority: obs.authority,
            is_correction: obs.is_correction,
            created_at_ms,
        };

        Ok(BeliefObserveOutcome {
            belief,
            confirmation,
            contradicted_belief_ids,
            superseded_belief_ids,
            surprise_score,
        })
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
            "SELECT episode_id, status FROM belief_ledger WHERE scope_key = ?1",
        )?;
        let mut by_episode: BTreeMap<String, Vec<BeliefStatus>> = BTreeMap::new();
        let rows = stmt.query_map(params![scope_key], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        for row in rows {
            let (ep_id, status_str) = row?;
            let status = BeliefStatus::parse(&status_str)?;
            by_episode.entry(ep_id).or_default().push(status);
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
                    episode_id, surprise_score, confidence, authority, is_correction, created_at_ms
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
                    episode_id, surprise_score, confidence, authority, is_correction, created_at_ms
             FROM belief_ledger
             WHERE scope_key = ?1 AND status = 'Active'
             ORDER BY confidence DESC, created_at_ms DESC, belief_id ASC",
        )?;
        let rows = stmt.query_map(params![scope_key], map_belief_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }
}

fn map_belief_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<BeliefRecord> {
    let status_str: String = r.get(5)?;
    let status = match status_str.as_str() {
        "Active" | "active" => BeliefStatus::Active,
        "Superseded" | "superseded" => BeliefStatus::Superseded,
        _ => BeliefStatus::Contradicted,
    };
    let authority_str: String = r.get(9)?;
    let is_corr: i64 = r.get(10)?;
    Ok(BeliefRecord {
        belief_id: r.get(0)?,
        scope_key: r.get(1)?,
        claim_key: r.get(2)?,
        stance: r.get(3)?,
        evidence_digest: r.get(4)?,
        status,
        episode_id: r.get(6)?,
        surprise_score: r.get(7)?,
        confidence: r.get(8)?,
        authority: BeliefAuthority::parse(&authority_str),
        is_correction: is_corr != 0,
        created_at_ms: u64::try_from(r.get::<_, i64>(11)?).unwrap_or(0),
    })
}
