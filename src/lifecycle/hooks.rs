//! Turn-completion and tool-outcome lifecycle hooks (`on_turn_completed`, `on_tool_outcome`).

use std::collections::BTreeSet;

use oms_contracts::PromptRegion;
use sha2::{Digest, Sha256};

use super::{
    MAX_HOOK_BELIEFS, MAX_HOOK_EPISODE_IDS, ToolOutcomeHookInput, ToolOutcomeReport,
    TurnCompletedHookInput, TurnCompletedOutcome,
};
use crate::{
    MnemopiMemorySystem,
    beliefs::{BeliefLedger, BeliefObservation},
    consolidate::{
        ConsolidationReport, WorkingMemoryInput, consolidate_with_fingerprint, reflect,
        retain_working,
    },
    db::{MnemopiError, get_episode_conn, now_unix_ms, sanitize_finite_f64},
    recall::RecallOptions,
    rewards::RewardLedger,
    tools::{MAX_CONTENT_BYTES, truncate_utf8_bytes},
};

/// Maximum tool identifier length in bytes accepted by [`ToolOutcomeHookInput`] (`CS-37`).
const MAX_TOOL_ID_BYTES: usize = 128;

impl MnemopiMemorySystem {
    /// Live turn-completion lifecycle hook wiring `retain_working` -> `consolidate` ->
    /// `observe_belief` -> `record_reward` -> optional `reflect` with strict
    /// [`super::MemoryVisibilityScope`] isolation.
    pub async fn on_turn_completed(
        &self,
        input: TurnCompletedHookInput,
    ) -> Result<TurnCompletedOutcome, MnemopiError> {
        if input.recalled_episode_ids.len() > MAX_HOOK_EPISODE_IDS {
            return Err(MnemopiError::InvalidArgument(format!(
                "recalled_episode_ids count {} exceeds maximum {MAX_HOOK_EPISODE_IDS}",
                input.recalled_episode_ids.len()
            )));
        }
        if input.explicit_beliefs.len() > MAX_HOOK_BELIEFS {
            return Err(MnemopiError::InvalidArgument(format!(
                "explicit_beliefs count {} exceeds maximum {MAX_HOOK_BELIEFS}",
                input.explicit_beliefs.len()
            )));
        }

        let (write_visibility, write_scope_key) =
            input.visibility.resolve_write_target(&input.project_scope);
        let authorized_read_keys: BTreeSet<String> = input
            .visibility
            .resolve_read_targets(&input.project_scope)
            .into_iter()
            .map(|(_, skey)| skey)
            .collect();

        let composed_content = compose_turn_text(&input.user_message, &input.assistant_message);
        let (staged_embedding, used_fingerprint) = if let Some(ref text) = composed_content {
            let (vec, fp, _) = self.embed_text_best_effort(text).await;
            (Some(vec), fp)
        } else {
            (None, self.embedding_provider.fingerprint())
        };

        let store = self.store.clone();
        let now_ms = input.now_ms.unwrap_or_else(now_unix_ms);
        let query_embedding_for_reflect = if input.synthesize_reflection {
            let query_seed = composed_content
                .as_deref()
                .unwrap_or(input.user_message.as_str());
            if query_seed.trim().is_empty() {
                None
            } else {
                Some(self.embed_text_best_effort(query_seed).await.0)
            }
        } else {
            None
        };

        let target_scope_key_out = write_scope_key.clone();
        let consolidate_keys: Vec<String> = if input.auto_consolidate {
            input
                .visibility
                .resolve_read_targets(&input.project_scope)
                .into_iter()
                .map(|(_, skey)| skey)
                .collect()
        } else {
            Vec::new()
        };

        tokio::task::spawn_blocking(move || {
            let mut conn = store.lock()?;
            let mut staged_working_id = None;

            if let Some(ref content) = composed_content {
                let mut wm = WorkingMemoryInput::new(
                    &write_scope_key,
                    input.session_id.as_u64().to_string(),
                    content.clone(),
                );
                wm.importance = sanitize_finite_f64(input.importance, 0.65, 0.0, 1.0);
                wm.created_at_ms = Some(now_ms);
                wm.embedding = staged_embedding;
                wm.placement = PromptRegion::TurnLocalRecall;
                wm.metadata = serde_json::json!({
                    "source": "on_turn_completed",
                    "visibility_scope": write_visibility.as_str(),
                    "session_id": input.session_id.as_u64(),
                    "branch_id": input.branch_id.as_u64(),
                    "turn_id": input.turn_id.as_u64(),
                });
                let staged = retain_working(&mut conn, wm)?;
                staged_working_id = Some(staged.id);
            }

            let consolidation = if input.auto_consolidate {
                let mut merged = ConsolidationReport::default();
                for skey in &consolidate_keys {
                    let part =
                        consolidate_with_fingerprint(&mut conn, skey, Some(&used_fingerprint))?;
                    merged
                        .promoted_episode_ids
                        .extend(part.promoted_episode_ids);
                    merged.extracted_facts =
                        merged.extracted_facts.saturating_add(part.extracted_facts);
                    merged.extracted_triples = merged
                        .extracted_triples
                        .saturating_add(part.extracted_triples);
                    merged.beliefs_recorded = merged
                        .beliefs_recorded
                        .saturating_add(part.beliefs_recorded);
                    merged.contradictions_detected = merged
                        .contradictions_detected
                        .saturating_add(part.contradictions_detected);
                }
                Some(merged)
            } else {
                None
            };

            let turn_anchor_id = format!(
                "turn:{}:{}:{}",
                input.session_id.as_u64(),
                input.branch_id.as_u64(),
                input.turn_id.as_u64()
            );
            let same_scope_anchor_id = consolidation
                .as_ref()
                .and_then(|report| report.promoted_episode_ids.last().cloned())
                .or_else(|| staged_working_id.clone())
                .unwrap_or_else(|| turn_anchor_id.clone());

            let mut beliefs_observed = Vec::with_capacity(input.explicit_beliefs.len());
            for claim in &input.explicit_beliefs {
                let (_, belief_skey) = claim.visibility.resolve_write_target(&input.project_scope);
                let anchor_episode_id = if belief_skey == write_scope_key {
                    same_scope_anchor_id.clone()
                } else {
                    turn_anchor_id.clone()
                };
                let digest = hex::encode(Sha256::digest(
                    format!(
                        "{}:{}:{}:{}",
                        belief_skey, claim.claim_key, claim.stance, anchor_episode_id
                    )
                    .as_bytes(),
                ));
                let outcome = BeliefLedger::observe(
                    &mut conn,
                    BeliefObservation {
                        scope_key: belief_skey,
                        claim_key: claim.claim_key.clone(),
                        stance: claim.stance.clone(),
                        evidence_digest: digest,
                        episode_id: anchor_episode_id,
                        authority: claim.authority,
                        is_correction: claim.is_correction,
                        created_at_ms: Some(now_ms),
                    },
                )?;
                beliefs_observed.push(outcome);
            }

            let mut rewards_recorded = Vec::new();
            let mut skipped_reward_episode_ids = Vec::new();
            if let Some(succeeded) = input.turn_succeeded {
                let mut seen = BTreeSet::new();
                for ep_id in &input.recalled_episode_ids {
                    if !seen.insert(ep_id.as_str()) {
                        continue;
                    }
                    let Some(episode) = get_episode_conn(&conn, ep_id)? else {
                        skipped_reward_episode_ids.push(ep_id.clone());
                        continue;
                    };
                    if !authorized_read_keys.contains(&episode.scope_key)
                        || episode.forgotten
                        || episode.invalidated
                    {
                        skipped_reward_episode_ids.push(ep_id.clone());
                        continue;
                    }
                    let reward = RewardLedger::record_outcome(
                        &mut conn,
                        &episode.scope_key,
                        &episode.id,
                        succeeded,
                        Some(now_ms),
                    )?;
                    rewards_recorded.push(reward);
                }
            }

            let reflection = if input.synthesize_reflection {
                let query = composed_content
                    .as_deref()
                    .unwrap_or(input.user_message.as_str());
                let reflect_opts = RecallOptions {
                    query_embedding: query_embedding_for_reflect,
                    now_ms: Some(now_ms),
                    ..RecallOptions::default()
                };
                let summary = reflect(&mut conn, &write_scope_key, query, &reflect_opts)?;
                Some(summary)
            } else {
                None
            };

            Ok(TurnCompletedOutcome {
                target_scope_key: target_scope_key_out,
                visibility: write_visibility,
                staged_working_id,
                consolidation,
                beliefs_observed,
                rewards_recorded,
                skipped_reward_episode_ids,
                reflection,
                embedding_fingerprint: used_fingerprint,
            })
        })
        .await
        .map_err(|error| {
            MnemopiError::Internal(format!("on_turn_completed task failed: {error}"))
        })?
    }

    /// Live tool-outcome lifecycle hook wiring Wilson [`RewardLedger`] updates and optional
    /// tool-authority [`BeliefLedger`] observations with strict scope authorization.
    pub async fn on_tool_outcome(
        &self,
        input: ToolOutcomeHookInput,
    ) -> Result<ToolOutcomeReport, MnemopiError> {
        let tool_id = input.tool_id.trim();
        if tool_id.is_empty()
            || tool_id.len() > MAX_TOOL_ID_BYTES
            || tool_id.chars().any(char::is_control)
        {
            return Err(MnemopiError::InvalidArgument(format!(
                "tool_id must be non-empty, <= {MAX_TOOL_ID_BYTES} bytes, and contain no control characters"
            )));
        }
        if input.recalled_episode_ids.len() > MAX_HOOK_EPISODE_IDS {
            return Err(MnemopiError::InvalidArgument(format!(
                "recalled_episode_ids count {} exceeds maximum {MAX_HOOK_EPISODE_IDS}",
                input.recalled_episode_ids.len()
            )));
        }

        let (write_visibility, write_scope_key) =
            input.visibility.resolve_write_target(&input.project_scope);
        let authorized_read_keys: BTreeSet<String> = input
            .visibility
            .resolve_read_targets(&input.project_scope)
            .into_iter()
            .map(|(_, skey)| skey)
            .collect();

        let trimmed_summary = input.summary.trim();
        let bounded_summary = if input.retain_as_working && !trimmed_summary.is_empty() {
            let (clipped, _) = truncate_utf8_bytes(trimmed_summary, MAX_CONTENT_BYTES, "…");
            Some(clipped)
        } else {
            None
        };

        let (staged_embedding, used_fingerprint) = if let Some(ref summary) = bounded_summary {
            let (vec, fp, _) = self.embed_text_best_effort(summary).await;
            (Some(vec), fp)
        } else {
            (None, self.embedding_provider.fingerprint())
        };

        let store = self.store.clone();
        let tool_id_owned = tool_id.to_owned();
        let now_ms = input.now_ms.unwrap_or_else(now_unix_ms);

        tokio::task::spawn_blocking(move || {
            let mut conn = store.lock()?;

            let mut rewards_recorded = Vec::new();
            let mut skipped_episode_ids = Vec::new();
            let mut seen = BTreeSet::new();
            for ep_id in &input.recalled_episode_ids {
                if !seen.insert(ep_id.as_str()) {
                    continue;
                }
                let Some(episode) = get_episode_conn(&conn, ep_id)? else {
                    skipped_episode_ids.push(ep_id.clone());
                    continue;
                };
                if !authorized_read_keys.contains(&episode.scope_key)
                    || episode.forgotten
                    || episode.invalidated
                {
                    skipped_episode_ids.push(ep_id.clone());
                    continue;
                }
                let entry = RewardLedger::record_outcome(
                    &mut conn,
                    &episode.scope_key,
                    &episode.id,
                    input.succeeded,
                    Some(now_ms),
                )?;
                rewards_recorded.push(entry);
            }

            let mut staged_working_id = None;
            let mut consolidation = None;
            if let Some(summary) = bounded_summary {
                let mut wm = WorkingMemoryInput::new(
                    &write_scope_key,
                    input.session_id.as_u64().to_string(),
                    summary,
                );
                wm.importance = if input.succeeded { 0.65 } else { 0.75 };
                wm.created_at_ms = Some(now_ms);
                wm.embedding = staged_embedding;
                wm.placement = PromptRegion::TurnLocalRecall;
                wm.metadata = serde_json::json!({
                    "source": "on_tool_outcome",
                    "tool_id": tool_id_owned,
                    "succeeded": input.succeeded,
                    "visibility_scope": write_visibility.as_str(),
                    "session_id": input.session_id.as_u64(),
                    "branch_id": input.branch_id.as_u64(),
                    "turn_id": input.turn_id.as_u64(),
                });
                let staged = retain_working(&mut conn, wm)?;
                staged_working_id = Some(staged.id);
                if input.auto_consolidate {
                    let report = consolidate_with_fingerprint(
                        &mut conn,
                        &write_scope_key,
                        Some(&used_fingerprint),
                    )?;
                    consolidation = Some(report);
                }
            }

            let belief_outcome = if let Some(claim) = input.belief_observation {
                let (_, belief_skey) = claim.visibility.resolve_write_target(&input.project_scope);
                let anchor_id = consolidation
                    .as_ref()
                    .and_then(|report| report.promoted_episode_ids.last().cloned())
                    .or_else(|| staged_working_id.clone())
                    .unwrap_or_else(|| {
                        format!(
                            "tool:{}:{}:{}",
                            tool_id_owned,
                            input.session_id.as_u64(),
                            input.turn_id.as_u64()
                        )
                    });
                let digest = hex::encode(Sha256::digest(
                    format!(
                        "{}:{}:{}:{}:{}",
                        belief_skey, tool_id_owned, claim.claim_key, claim.stance, anchor_id
                    )
                    .as_bytes(),
                ));
                let outcome = BeliefLedger::observe(
                    &mut conn,
                    BeliefObservation {
                        scope_key: belief_skey,
                        claim_key: claim.claim_key,
                        stance: claim.stance,
                        evidence_digest: digest,
                        episode_id: anchor_id,
                        authority: claim.authority,
                        is_correction: claim.is_correction,
                        created_at_ms: Some(now_ms),
                    },
                )?;
                Some(outcome)
            } else {
                None
            };

            Ok(ToolOutcomeReport {
                tool_id: tool_id_owned,
                succeeded: input.succeeded,
                rewards_recorded,
                skipped_episode_ids,
                staged_working_id,
                consolidation,
                belief_outcome,
            })
        })
        .await
        .map_err(|error| MnemopiError::Internal(format!("on_tool_outcome task failed: {error}")))?
    }
}

fn compose_turn_text(user_message: &str, assistant_message: &str) -> Option<String> {
    let user_trimmed = user_message.trim();
    let assistant_trimmed = assistant_message.trim();
    let combined = match (user_trimmed.is_empty(), assistant_trimmed.is_empty()) {
        (true, true) => return None,
        (false, true) => user_trimmed.to_owned(),
        (true, false) => assistant_trimmed.to_owned(),
        (false, false) => format!("{user_trimmed}\n{assistant_trimmed}"),
    };
    let (bounded, _) = truncate_utf8_bytes(&combined, MAX_CONTENT_BYTES, "…");
    Some(bounded)
}
