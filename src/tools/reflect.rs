//! `MemoryReflectTool` (`memory_reflect`) — synthesize consolidated reflections and beliefs.

use std::{collections::BTreeMap, fmt};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ContentBlock, MountMode, SchedulingClass, SpeculationClass,
    ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use serde::Deserialize;

use super::{
    EpisodeId, MAX_MEMORY_QUERY_BYTES, MAX_PREVIEW_BYTES, MAX_TOOL_OUTPUT_BYTES, MemoryScope,
    MemoryScopeFilter, MemoryToolScopes, memory_read_footprint, retain::MAX_CONTEXT_BYTES,
    run_blocking_tool, truncate_utf8_bytes, validate_query, validate_text_field,
};
use crate::{
    beliefs::{BeliefLedger, BeliefRecord},
    consolidate::reflect_with_exchanges,
    db::{MnemopiStore, TripleRecord},
    recall::{Exchanges, RecallFilter, RecallHit, RecallOptions},
};

/// Canonical tool identifier advertised by [`MemoryReflectTool`].
pub const MEMORY_REFLECT_TOOL_ID: &str = "memory_reflect";

/// Default `top_k` episodes incorporated per scope during reflection.
pub(crate) const DEFAULT_REFLECT_TOP_K: usize = 10;

/// Hard upper bound on `top_k` episodes per scope during reflection (`CS-37`).
pub(crate) const MAX_REFLECT_TOP_K: usize = 50;

/// Hard upper bound on beliefs returned in a single reflection (`CS-37`).
pub(crate) const MAX_REFLECT_BELIEFS: usize = 50;

/// Hard upper bound on entity triples returned in a single reflection (`CS-37`).
pub(crate) const MAX_REFLECT_TRIPLES: usize = 50;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MemoryReflectInput {
    query: String,
    #[serde(default)]
    context: Option<String>,
    #[serde(default)]
    scope: MemoryScopeFilter,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    include_belief_history: bool,
}

/// Agent-callable [`Tool`] wrapper synthesizing reflections and active beliefs (`memory_reflect`).
#[derive(Clone)]
pub struct MemoryReflectTool {
    store: MnemopiStore,
    scopes: MemoryToolScopes,
}

impl fmt::Debug for MemoryReflectTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MemoryReflectTool")
            .field("scopes", &self.scopes)
            .finish_non_exhaustive()
    }
}

impl MemoryReflectTool {
    /// Construct a new [`MemoryReflectTool`] bound to `store` and `scopes`.
    pub const fn new(store: MnemopiStore, scopes: MemoryToolScopes) -> Self {
        Self { store, scopes }
    }
}

#[async_trait]
impl Tool for MemoryReflectTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: MEMORY_REFLECT_TOOL_ID.to_owned(),
            description: "Synthesize a structured reflection over consolidated episodic memories, active beliefs, and entity triples across `project`, `global`, or `both` scopes.".to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_MEMORY_QUERY_BYTES,
                        "description": "Question or topic to synthesize across long-term memory."
                    },
                    "context": {
                        "type": "string",
                        "maxLength": MAX_CONTEXT_BYTES,
                        "description": "Optional additional context to focus the synthesis."
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["project", "global", "both"],
                        "description": "Memory scope to reflect over (`project`, `global`, or `both`; defaults to `both`)."
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_REFLECT_TOP_K,
                        "description": "Maximum episodes per scope to synthesize (defaults to 10, capped at 50)."
                    },
                    "include_belief_history": {
                        "type": "boolean",
                        "description": "If true, also include contradicted and superseded historical beliefs (defaults to false)."
                    }
                },
                "required": ["query"]
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: Some(memory_read_footprint()),
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![CapabilitySpec::SessionRead {
                session_scope: None,
            }],
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        let input: MemoryReflectInput =
            serde_json::from_value(invocation.arguments_json).map_err(|error| {
                SdkError::InvalidArgument(format!("invalid memory_reflect arguments: {error}"))
            })?;
        let query = validate_query(&input.query).map_err(SdkError::from)?;
        let context_opt = match input.context {
            None => None,
            Some(raw_ctx) if raw_ctx.trim().is_empty() => None,
            Some(raw_ctx) => Some(
                validate_text_field(&raw_ctx, "memory_reflect context", MAX_CONTEXT_BYTES)
                    .map_err(SdkError::from)?,
            ),
        };
        let top_k = match input.top_k {
            None => DEFAULT_REFLECT_TOP_K,
            Some(0) => {
                return Err(SdkError::InvalidArgument(
                    "memory_reflect top_k must be >= 1".to_owned(),
                ));
            }
            Some(value) if value > MAX_REFLECT_TOP_K => {
                return Err(SdkError::InvalidArgument(format!(
                    "memory_reflect top_k {value} exceeds maximum {MAX_REFLECT_TOP_K}"
                )));
            }
            Some(value) => value,
        };
        let scope_filter = input.scope;
        let targets = scope_filter
            .resolve_scope_targets(&self.scopes)
            .map_err(SdkError::from)?;
        let include_history = input.include_belief_history;

        ctx.progress
            .emit(
                format!("reflecting on memories across scope `{scope_filter}`"),
                None,
                None,
            )
            .await?;

        let store = self.store.clone();
        run_blocking_tool(ctx.cancel, move |cancel| {
            let effective_query = match &context_opt {
                Some(extra) => format!("{query}\n{extra}"),
                None => query.clone(),
            };
            let options = RecallOptions {
                top_k,
                ..RecallOptions::default()
            };
            let filter = RecallFilter {
                require_grounded_voice: true,
                ..RecallFilter::default()
            };

            let mut episodes: Vec<(MemoryScope, RecallHit)> = Vec::new();
            let mut active_beliefs: Vec<(MemoryScope, BeliefRecord)> = Vec::new();
            let mut historical_beliefs: Vec<(MemoryScope, BeliefRecord)> = Vec::new();
            let mut triples: Vec<(MemoryScope, TripleRecord)> = Vec::new();

            {
                let mut conn = store.lock().map_err(SdkError::from)?;
                for (logical_scope, skey) in targets {
                    if cancel.is_cancelled() {
                        return Err(SdkError::Cancelled(
                            "memory_reflect cancelled during execution".to_owned(),
                        ));
                    }
                    let summary = reflect_with_exchanges(
                        &mut conn,
                        &skey,
                        &effective_query,
                        &options,
                        Exchanges::None,
                        &filter,
                    )
                    .map_err(SdkError::from)?;
                    let scope_ep_ids: Vec<&str> = summary
                        .episodes
                        .iter()
                        .map(|hit| hit.episode.id.as_str())
                        .collect();
                    let scope_claim_keys: Vec<&str> = summary
                        .active_beliefs
                        .iter()
                        .map(|belief| belief.claim_key.as_str())
                        .collect();
                    if include_history && !scope_ep_ids.is_empty() {
                        let history = BeliefLedger::list_historical_beliefs_for_episodes_or_claims(
                            &conn,
                            &skey,
                            &scope_ep_ids,
                            &scope_claim_keys,
                        )
                        .map_err(SdkError::from)?;
                        for belief in history {
                            historical_beliefs.push((logical_scope, belief));
                        }
                    }
                    for hit in summary.episodes {
                        episodes.push((logical_scope, hit));
                    }
                    for belief in summary.active_beliefs {
                        active_beliefs.push((logical_scope, belief));
                    }
                    for triple in summary.triples {
                        triples.push((logical_scope, triple));
                    }
                }
            }
            if cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "memory_reflect cancelled during execution".to_owned(),
                ));
            }

            let mut lists_truncated = false;

            episodes.sort_by(|lhs, rhs| {
                rhs.1
                    .score
                    .total_cmp(&lhs.1.score)
                    .then_with(|| lhs.1.episode.id.cmp(&rhs.1.episode.id))
            });
            if episodes.len() > top_k {
                lists_truncated = true;
                episodes.truncate(top_k);
            }

            let episode_scores: BTreeMap<&str, f64> = episodes
                .iter()
                .map(|(_, hit)| (hit.episode.id.as_str(), hit.score))
                .collect();

            active_beliefs.sort_by(|lhs, rhs| {
                rhs.1
                    .confidence
                    .total_cmp(&lhs.1.confidence)
                    .then_with(|| rhs.1.created_at_ms.cmp(&lhs.1.created_at_ms))
                    .then_with(|| lhs.1.belief_id.cmp(&rhs.1.belief_id))
            });
            if active_beliefs.len() > MAX_REFLECT_BELIEFS {
                lists_truncated = true;
                active_beliefs.truncate(MAX_REFLECT_BELIEFS);
            }

            historical_beliefs.sort_by(|lhs, rhs| {
                rhs.1
                    .created_at_ms
                    .cmp(&lhs.1.created_at_ms)
                    .then_with(|| lhs.1.belief_id.cmp(&rhs.1.belief_id))
            });
            if historical_beliefs.len() > MAX_REFLECT_BELIEFS {
                lists_truncated = true;
                historical_beliefs.truncate(MAX_REFLECT_BELIEFS);
            }

            // Rank triples belonging to the highest-scoring recalled episodes first so a busy
            // project scope never crowds out relevant global triples.
            triples.sort_by(|lhs, rhs| {
                let lhs_score = episode_scores
                    .get(lhs.1.episode_id.as_str())
                    .copied()
                    .unwrap_or(-1.0);
                let rhs_score = episode_scores
                    .get(rhs.1.episode_id.as_str())
                    .copied()
                    .unwrap_or(-1.0);
                rhs_score
                    .total_cmp(&lhs_score)
                    .then_with(|| rhs.1.weight.total_cmp(&lhs.1.weight))
                    .then_with(|| lhs.1.id.cmp(&rhs.1.id))
            });
            if triples.len() > MAX_REFLECT_TRIPLES {
                lists_truncated = true;
                triples.truncate(MAX_REFLECT_TRIPLES);
            }

            if episodes.is_empty()
                && active_beliefs.is_empty()
                && triples.is_empty()
                && historical_beliefs.is_empty()
            {
                return Ok(ToolOutput {
                    content_blocks: vec![ContentBlock::Text {
                        text: "No relevant information found to reflect on.".to_owned(),
                    }],
                    details_json: serde_json::json!({
                        "query": query,
                        "scope": scope_filter.as_str(),
                        "episodes": [],
                        "active_beliefs": [],
                        "historical_beliefs": [],
                        "triples": [],
                        "truncated": false,
                    }),
                    is_error: false,
                    artifacts: Vec::new(),
                });
            }

            let mut lines = Vec::new();
            lines.push(format!(
                "Reflection for `{query}` (scope: {scope_filter}, {} episodes, {} active beliefs, {} triples):",
                episodes.len(),
                active_beliefs.len(),
                triples.len()
            ));

            let mut episode_details = Vec::with_capacity(episodes.len());
            for (scope, hit) in &episodes {
                let entry_id =
                    EpisodeId::new(hit.episode.id.clone()).map_err(SdkError::from)?;
                let uri = entry_id.memory_uri();
                let (preview, clipped) =
                    truncate_utf8_bytes(&hit.episode.content, MAX_PREVIEW_BYTES, "…");
                lines.push(format!(
                    "- [episode/{scope} {} ({uri}) score={:.4}] {preview}",
                    hit.episode.id, hit.score
                ));
                episode_details.push(serde_json::json!({
                    "id": hit.episode.id,
                    "uri": uri,
                    "scope": scope.as_str(),
                    "scope_key": hit.episode.scope_key,
                    "score": hit.score,
                    "content": preview,
                    "content_truncated": clipped,
                    "belief_status": hit.belief_status,
                }));
            }

            let mut active_belief_details = Vec::with_capacity(active_beliefs.len());
            for (scope, belief) in &active_beliefs {
                lines.push(format!(
                    "- [belief/{scope} {} conf={:.2}] {} = {}",
                    belief.belief_id, belief.confidence, belief.claim_key, belief.stance
                ));
                active_belief_details.push(serde_json::json!({
                    "scope": scope.as_str(),
                    "belief": belief,
                }));
            }

            let mut historical_belief_details = Vec::with_capacity(historical_beliefs.len());
            for (scope, belief) in &historical_beliefs {
                lines.push(format!(
                    "- [belief-history/{scope} {} status={:?}] {} = {}",
                    belief.belief_id, belief.status, belief.claim_key, belief.stance
                ));
                historical_belief_details.push(serde_json::json!({
                    "scope": scope.as_str(),
                    "belief": belief,
                }));
            }

            let mut triple_details = Vec::with_capacity(triples.len());
            for (scope, triple) in &triples {
                lines.push(format!(
                    "- [triple/{scope}] {} {} {}",
                    triple.subject, triple.predicate, triple.object
                ));
                triple_details.push(serde_json::json!({
                    "scope": scope.as_str(),
                    "triple": triple,
                }));
            }

            let raw_text = lines.join("\n");
            let (bounded_text, text_truncated) =
                truncate_utf8_bytes(&raw_text, MAX_TOOL_OUTPUT_BYTES, "\n… [truncated]");
            let truncated = text_truncated || lists_truncated;

            Ok(ToolOutput {
                content_blocks: vec![ContentBlock::Text { text: bounded_text }],
                details_json: serde_json::json!({
                    "query": query,
                    "scope": scope_filter.as_str(),
                    "episodes": episode_details,
                    "active_beliefs": active_belief_details,
                    "historical_beliefs": historical_belief_details,
                    "triples": triple_details,
                    "truncated": truncated,
                }),
                is_error: false,
                artifacts: Vec::new(),
            })
        })
        .await
    }
}
