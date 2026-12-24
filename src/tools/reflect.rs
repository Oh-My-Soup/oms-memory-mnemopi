//! `MemoryReflectTool` (`memory_reflect`) — synthesize consolidated reflections and beliefs.

use std::fmt;

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ContentBlock, ExecutionContextScope, MountMode,
    SchedulingClass, SpeculationClass, ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use serde::Deserialize;

use super::{
    MAX_CONTEXT_BYTES, MAX_MEMORY_QUERY_BYTES, MAX_PREVIEW_BYTES, MAX_TOOL_OUTPUT_BYTES,
    MemoryEntryId, MemoryScope, MemoryScopeFilter, memory_read_footprint, run_blocking_tool,
    truncate_utf8_bytes, validate_query,
};
use crate::{
    beliefs::{BeliefLedger, BeliefRecord, BeliefStatus},
    consolidate::reflect_with_max_exchanges,
    db::{MnemopiStore, TripleRecord},
    recall::{RecallHit, RecallOptions},
};

/// Canonical tool identifier advertised by [`MemoryReflectTool`].
pub const MEMORY_REFLECT_TOOL_ID: &str = "memory_reflect";

/// Default `top_k` episodes incorporated per scope during reflection.
pub const DEFAULT_REFLECT_TOP_K: usize = 10;

/// Hard upper bound on `top_k` episodes per scope during reflection (`CS-37`).
pub const MAX_REFLECT_TOP_K: usize = 50;

/// Hard upper bound on beliefs returned in a single reflection (`CS-37`).
pub const MAX_REFLECT_BELIEFS: usize = 50;

/// Hard upper bound on entity triples returned in a single reflection (`CS-37`).
pub const MAX_REFLECT_TRIPLES: usize = 50;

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
    default_scope: ExecutionContextScope,
}

impl fmt::Debug for MemoryReflectTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MemoryReflectTool")
            .field("default_scope", &self.default_scope)
            .finish_non_exhaustive()
    }
}

impl MemoryReflectTool {
    /// Construct a new [`MemoryReflectTool`] bound to `store` and `default_scope`.
    pub const fn new(store: MnemopiStore, default_scope: ExecutionContextScope) -> Self {
        Self {
            store,
            default_scope,
        }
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
        let query = validate_query(&input.query)?;
        let context_opt = match input.context {
            None => None,
            Some(raw_ctx) => {
                let trimmed = raw_ctx.trim();
                if trimmed.is_empty() {
                    None
                } else if trimmed.len() > MAX_CONTEXT_BYTES {
                    return Err(SdkError::InvalidArgument(format!(
                        "memory_reflect context length {} exceeds maximum {MAX_CONTEXT_BYTES} bytes",
                        trimmed.len()
                    )));
                } else if trimmed
                    .chars()
                    .any(|ch| ch.is_control() && !matches!(ch, '\t' | '\n' | '\r'))
                {
                    return Err(SdkError::InvalidArgument(
                        "memory_reflect context must not contain control characters".to_owned(),
                    ));
                } else {
                    Some(trimmed.to_owned())
                }
            }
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
        let include_history = input.include_belief_history;

        ctx.progress
            .emit(
                format!("reflecting on memories across scope `{scope_filter}`"),
                None,
                None,
            )
            .await?;

        let store = self.store.clone();
        let default_scope = self.default_scope.clone();
        run_blocking_tool(ctx.cancel, move |cancel| {
            let effective_query = match &context_opt {
                Some(extra) => format!("{query}\n{extra}"),
                None => query.clone(),
            };
            let options = RecallOptions {
                top_k,
                ..RecallOptions::default()
            };
            let targets = scope_filter.resolve_scope_targets(&default_scope);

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
                    let summary =
                        reflect_with_max_exchanges(&mut conn, &skey, &effective_query, &options, 0)
                            .map_err(SdkError::from)?;
                    for hit in summary.episodes {
                        episodes.push((logical_scope, hit));
                    }
                    for belief in summary.active_beliefs {
                        active_beliefs.push((logical_scope, belief));
                    }
                    for triple in summary.triples {
                        triples.push((logical_scope, triple));
                    }
                    if include_history {
                        let all_beliefs = BeliefLedger::list_beliefs(&conn, &skey)
                            .map_err(SdkError::from)?;
                        for belief in all_beliefs {
                            if belief.status != BeliefStatus::Active {
                                historical_beliefs.push((logical_scope, belief));
                            }
                        }
                    }
                }
            }
            if cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "memory_reflect cancelled during execution".to_owned(),
                ));
            }

            episodes.sort_by(|lhs, rhs| {
                rhs.1
                    .score
                    .total_cmp(&lhs.1.score)
                    .then_with(|| lhs.1.episode.id.cmp(&rhs.1.episode.id))
            });
            episodes.truncate(top_k);

            active_beliefs.sort_by(|lhs, rhs| {
                rhs.1
                    .confidence
                    .total_cmp(&lhs.1.confidence)
                    .then_with(|| rhs.1.created_at_ms.cmp(&lhs.1.created_at_ms))
                    .then_with(|| lhs.1.belief_id.cmp(&rhs.1.belief_id))
            });
            active_beliefs.truncate(MAX_REFLECT_BELIEFS);

            historical_beliefs.sort_by(|lhs, rhs| {
                rhs.1
                    .created_at_ms
                    .cmp(&lhs.1.created_at_ms)
                    .then_with(|| lhs.1.belief_id.cmp(&rhs.1.belief_id))
            });
            historical_beliefs.truncate(MAX_REFLECT_BELIEFS);

            triples.truncate(MAX_REFLECT_TRIPLES);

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
                    MemoryEntryId::new(hit.episode.id.clone()).map_err(SdkError::from)?;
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
            let (bounded_text, truncated) =
                truncate_utf8_bytes(&raw_text, MAX_TOOL_OUTPUT_BYTES, "\n… [truncated]");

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
