//! `MemoryRecallTool` (`memory_recall`) — 5-voice polyphonic episodic/semantic recall tool.

use std::fmt;

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ContentBlock, ExecutionContextScope, MountMode,
    SchedulingClass, SpeculationClass, ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use serde::Deserialize;

use super::{
    MAX_MEMORY_QUERY_BYTES, MAX_PREVIEW_BYTES, MAX_TAG_BYTES, MAX_TAGS, MAX_TOOL_OUTPUT_BYTES,
    MemoryEntryId, MemoryScope, MemoryScopeFilter, extract_episode_tags, memory_read_footprint,
    normalize_tags, run_blocking_tool, truncate_utf8_bytes, validate_query,
};
use crate::{
    db::{MnemopiStore, now_unix_ms},
    recall::{DEFAULT_TEMPORAL_DECAY_DAYS, RecallHit, RecallOptions, recall_with_few_exchanges},
};

/// Canonical tool identifier advertised by [`MemoryRecallTool`].
pub const MEMORY_RECALL_TOOL_ID: &str = "memory_recall";

/// Default `top_k` limit when callers omit it.
pub const DEFAULT_RECALL_TOP_K: usize = 10;

/// Hard upper bound on `top_k` results returned by `memory_recall` (`CS-37`).
pub const MAX_RECALL_TOP_K: usize = 50;

/// Maximum recency window accepted in `max_age_days` and `temporal_decay_days` (10 years).
const MAX_WINDOW_DAYS: f64 = 3650.0;

/// Milliseconds per 24-hour day.
const MS_PER_DAY: f64 = 86_400_000.0;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MemoryRecallInput {
    query: String,
    #[serde(default)]
    scope: MemoryScopeFilter,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_salience: Option<f64>,
    #[serde(default)]
    max_age_days: Option<f64>,
    #[serde(default)]
    temporal_decay_days: Option<f64>,
    #[serde(default)]
    tags: Option<Vec<String>>,
    #[serde(default)]
    include_suppressed: bool,
}

/// Agent-callable [`Tool`] wrapper executing 5-voice polyphonic recall (`memory_recall`).
#[derive(Clone)]
pub struct MemoryRecallTool {
    store: MnemopiStore,
    default_scope: ExecutionContextScope,
}

impl fmt::Debug for MemoryRecallTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MemoryRecallTool")
            .field("default_scope", &self.default_scope)
            .finish_non_exhaustive()
    }
}

impl MemoryRecallTool {
    /// Construct a new [`MemoryRecallTool`] bound to `store` and `default_scope`.
    pub const fn new(store: MnemopiStore, default_scope: ExecutionContextScope) -> Self {
        Self {
            store,
            default_scope,
        }
    }
}

struct ScopedRecallHit {
    scope: MemoryScope,
    hit: RecallHit,
    tags: Vec<String>,
}

struct ValidatedRecallInput {
    query: String,
    scope: MemoryScopeFilter,
    top_k: usize,
    min_salience: Option<f64>,
    max_age_ms: Option<u64>,
    decay_days: f64,
    filter_tags: Vec<String>,
    include_suppressed: bool,
}

fn validate_recall_input(input: MemoryRecallInput) -> Result<ValidatedRecallInput, SdkError> {
    let query = validate_query(&input.query)?;
    let top_k = match input.top_k {
        None => DEFAULT_RECALL_TOP_K,
        Some(0) => {
            return Err(SdkError::InvalidArgument(
                "memory_recall top_k must be >= 1".to_owned(),
            ));
        }
        Some(value) if value > MAX_RECALL_TOP_K => {
            return Err(SdkError::InvalidArgument(format!(
                "memory_recall top_k {value} exceeds maximum {MAX_RECALL_TOP_K}"
            )));
        }
        Some(value) => value,
    };

    if let Some(min_salience) = input.min_salience {
        if !min_salience.is_finite() || !(0.0..=1.0).contains(&min_salience) {
            return Err(SdkError::InvalidArgument(
                "memory_recall min_salience must be a finite number in [0.0, 1.0]".to_owned(),
            ));
        }
    }

    let max_age_ms = match input.max_age_days {
        None => None,
        Some(days) if !days.is_finite() || !(0.0..=MAX_WINDOW_DAYS).contains(&days) => {
            return Err(SdkError::InvalidArgument(format!(
                "memory_recall max_age_days must be a finite number in [0.0, {MAX_WINDOW_DAYS}]"
            )));
        }
        Some(days) => {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "days is checked finite and in 0.0..=3650.0, so days * 86_400_000 fits easily in u64"
            )]
            let millis = (days * MS_PER_DAY).round() as u64;
            Some(millis)
        }
    };

    let decay_days = match input.temporal_decay_days {
        None => DEFAULT_TEMPORAL_DECAY_DAYS,
        Some(days) if !days.is_finite() || !(0.1..=MAX_WINDOW_DAYS).contains(&days) => {
            return Err(SdkError::InvalidArgument(format!(
                "memory_recall temporal_decay_days must be a finite number in [0.1, {MAX_WINDOW_DAYS}]"
            )));
        }
        Some(days) => days,
    };

    let filter_tags = normalize_tags(input.tags)?;
    Ok(ValidatedRecallInput {
        query,
        scope: input.scope,
        top_k,
        min_salience: input.min_salience,
        max_age_ms,
        decay_days,
        filter_tags,
        include_suppressed: input.include_suppressed,
    })
}

#[async_trait]
impl Tool for MemoryRecallTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: MEMORY_RECALL_TOOL_ID.to_owned(),
            description: "Search episodic and semantic memories using 5-voice polyphonic recall (FTS5, vector, 2-hop graph, facts, temporal decay) with scope (`project`, `global`, `both`), bounded `top_k`, recency, salience, and tag filters. Inspect full entries via `memory://entry/<id>` before editing.".to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_MEMORY_QUERY_BYTES,
                        "description": "Natural language search query over episodic and semantic memories."
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["project", "global", "both"],
                        "description": "Memory scope to search (`project`, `global`, or `both`; defaults to `both`)."
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_RECALL_TOP_K,
                        "description": "Maximum number of memories to return (defaults to 10, capped at 50)."
                    },
                    "min_salience": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Optional minimum importance/salience filter in [0.0, 1.0]."
                    },
                    "max_age_days": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": MAX_WINDOW_DAYS,
                        "description": "Optional recency cutoff in days; excludes memories older than this window."
                    },
                    "temporal_decay_days": {
                        "type": "number",
                        "minimum": 0.1,
                        "maximum": MAX_WINDOW_DAYS,
                        "description": "Optional exponential recency decay constant in days (defaults to 7.0)."
                    },
                    "tags": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": MAX_TAG_BYTES
                        },
                        "maxItems": MAX_TAGS,
                        "description": "Optional tag filter; returned entries must carry at least one matching tag (case-insensitive)."
                    },
                    "include_suppressed": {
                        "type": "boolean",
                        "description": "If true, include contradicted/superseded entries with demoted scores (defaults to false)."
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
        let input: MemoryRecallInput =
            serde_json::from_value(invocation.arguments_json).map_err(|error| {
                SdkError::InvalidArgument(format!("invalid memory_recall arguments: {error}"))
            })?;
        let ValidatedRecallInput {
            query,
            scope: scope_filter,
            top_k,
            min_salience,
            max_age_ms,
            decay_days,
            filter_tags,
            include_suppressed,
        } = validate_recall_input(input)?;

        ctx.progress
            .emit(
                format!("recalling memories across scope `{scope_filter}`"),
                None,
                None,
            )
            .await?;

        let store = self.store.clone();
        let default_scope = self.default_scope.clone();
        run_blocking_tool(ctx.cancel, move |cancel| {
            let now_ms = now_unix_ms();
            let cutoff_ms = max_age_ms.map(|age| now_ms.saturating_sub(age));
            let has_post_filters =
                min_salience.is_some() || cutoff_ms.is_some() || !filter_tags.is_empty();
            let fetch_limit = if has_post_filters {
                MAX_RECALL_TOP_K
            } else {
                top_k
            };

            let options = RecallOptions {
                top_k: fetch_limit,
                now_ms: Some(now_ms),
                temporal_decay_days: decay_days,
                suppress_contradicted: !include_suppressed,
                ..RecallOptions::default()
            };

            let targets = scope_filter.resolve_scope_targets(&default_scope);
            let mut merged: Vec<ScopedRecallHit> = Vec::new();
            {
                let mut conn = store.lock().map_err(SdkError::from)?;
                for (logical_scope, skey) in targets {
                    if cancel.is_cancelled() {
                        return Err(SdkError::Cancelled(
                            "memory_recall cancelled during execution".to_owned(),
                        ));
                    }
                    let hits = recall_with_few_exchanges(&mut conn, &skey, &query, &options, 0)
                        .map_err(SdkError::from)?;
                    for hit in hits {
                        if let Some(min_imp) = min_salience {
                            if hit.episode.importance < min_imp {
                                continue;
                            }
                        }
                        if let Some(min_ts) = cutoff_ms {
                            if hit.episode.created_at_ms < min_ts {
                                continue;
                            }
                        }
                        let ep_tags = extract_episode_tags(&hit.episode.metadata);
                        if !filter_tags.is_empty()
                            && !filter_tags.iter().any(|wanted| ep_tags.contains(wanted))
                        {
                            continue;
                        }
                        merged.push(ScopedRecallHit {
                            scope: logical_scope,
                            hit,
                            tags: ep_tags,
                        });
                    }
                }
            }
            if cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "memory_recall cancelled during execution".to_owned(),
                ));
            }

            merged.sort_by(|lhs, rhs| {
                rhs.hit
                    .score
                    .total_cmp(&lhs.hit.score)
                    .then_with(|| {
                        rhs.hit
                            .episode
                            .created_at_ms
                            .cmp(&lhs.hit.episode.created_at_ms)
                    })
                    .then_with(|| lhs.hit.episode.id.cmp(&rhs.hit.episode.id))
            });
            merged.truncate(top_k);

            if merged.is_empty() {
                return Ok(ToolOutput {
                    content_blocks: vec![ContentBlock::Text {
                        text: "No relevant memories found.".to_owned(),
                    }],
                    details_json: serde_json::json!({
                        "query": query,
                        "scope": scope_filter.as_str(),
                        "count": 0,
                        "truncated": false,
                        "hits": [],
                    }),
                    is_error: false,
                    artifacts: Vec::new(),
                });
            }

            let mut lines = Vec::with_capacity(merged.len().saturating_add(1));
            lines.push(format!(
                "Found {} relevant {} (scope: {}):",
                merged.len(),
                if merged.len() == 1 {
                    "memory"
                } else {
                    "memories"
                },
                scope_filter
            ));

            let mut details_hits = Vec::with_capacity(merged.len());
            for item in &merged {
                let entry_id =
                    MemoryEntryId::new(item.hit.episode.id.clone()).map_err(SdkError::from)?;
                let uri = entry_id.memory_uri();
                let (preview, clipped) =
                    truncate_utf8_bytes(&item.hit.episode.content, MAX_PREVIEW_BYTES, "…");
                let tag_suffix = if item.tags.is_empty() {
                    String::new()
                } else {
                    format!(" tags=[{}]", item.tags.join(", "))
                };
                lines.push(format!(
                    "- [{}] {} ({uri}) score={:.4} salience={:.2}{tag_suffix}\n  {preview}",
                    item.scope, item.hit.episode.id, item.hit.score, item.hit.episode.importance
                ));
                details_hits.push(serde_json::json!({
                    "id": item.hit.episode.id,
                    "uri": uri,
                    "scope": item.scope.as_str(),
                    "scope_key": item.hit.episode.scope_key,
                    "content": preview,
                    "content_truncated": clipped,
                    "importance": item.hit.episode.importance,
                    "score": item.hit.score,
                    "rrf_score": item.hit.rrf_score,
                    "belief_status": item.hit.belief_status,
                    "tags": item.tags,
                    "created_at_ms": item.hit.episode.created_at_ms,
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
                    "count": merged.len(),
                    "truncated": truncated,
                    "hits": details_hits,
                }),
                is_error: false,
                artifacts: Vec::new(),
            })
        })
        .await
    }
}
