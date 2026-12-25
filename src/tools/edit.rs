//! `MemoryEditTool` (`memory_edit`) — update, forget, or invalidate an existing memory entry
//! by typed [`EpisodeId`] with scope isolation, host redaction (`CS-55`), unified SQLite
//! transactions (`CS-85`), and a durable audit trail.

use std::fmt;

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, BranchId, CapabilitySpec, ContentBlock, ContentDigest, ExecutionContextScope,
    LogicalCallId, MountMode, SchedulingClass, SessionId, SpeculationClass, ToolDescriptor,
    ToolInvocation, ToolOutput, TurnId,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use rusqlite::TransactionBehavior;
use serde::{Deserialize, Serialize};

use super::{
    EpisodeId, MAX_EPISODE_ID_LEN, MAX_TOOL_OUTPUT_BYTES, MemoryRedactor, MemoryToolScopes,
    assistant_noted_text, memory_edit_footprint,
    retain::{
        BeliefInput, MAX_CONTENT_BYTES, ValidatedBeliefInput, belief_input_schema_json,
        redact_belief_input, validate_belief_input,
    },
    run_blocking_tool, truncate_utf8_bytes, validate_text_field,
};
use crate::{
    beliefs::{BeliefAuthority, BeliefObserveOutcome},
    consolidate::{
        EpisodeContentUpdate, EpisodeUpdate, forget_episode_tx, invalidate_episode_tx,
        replace_episode_explicit_belief_tx, strip_stale_content_metadata, update_episode_tx,
    },
    db::{
        EXCHANGE_TIER, MnemopiError, MnemopiStore, get_episode_conn, now_unix_ms, scope_key,
        truncate_wal,
    },
};

/// Canonical tool identifier advertised by [`MemoryEditTool`].
pub const MEMORY_EDIT_TOOL_ID: &str = "memory_edit";

/// Maximum number of audit entries retained per memory episode (`CS-37`).
pub(crate) const MAX_AUDIT_TRAIL_ENTRIES: usize = 64;

/// Maximum byte length of an edit audit `reason`.
const MAX_REASON_BYTES: usize = 1024;

/// Default reason recorded when `invalidate` is invoked without an explicit `reason`.
const DEFAULT_INVALIDATION_REASON: &str = "invalidated via memory_edit";

/// Typed audit action recorded inside [`MemoryAuditEntry`] (`CS-83`, `CS-84`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryAuditAction {
    Update,
    Forget,
    Invalidate,
}

impl MemoryAuditAction {
    /// Canonical lowercase action label (`"update"`, `"forget"`, or `"invalidate"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Update => "update",
            Self::Forget => "forget",
            Self::Invalidate => "invalidate",
        }
    }
}

impl fmt::Display for MemoryAuditAction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MemoryEditInput {
    op: MemoryAuditAction,
    id: EpisodeId,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    importance: Option<f64>,
    #[serde(default)]
    belief: Option<BeliefInput>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    replacement_id: Option<EpisodeId>,
}

/// Validated, operation-specific edit payload carrying only fields valid for that variant (`CS-83`).
enum ValidatedEditOp {
    Update {
        content: Option<String>,
        importance: Option<f64>,
        belief: Option<ValidatedBeliefInput>,
    },
    Forget,
    Invalidate {
        replacement_id: Option<EpisodeId>,
    },
}

impl ValidatedEditOp {
    const fn action(&self) -> MemoryAuditAction {
        match self {
            Self::Update { .. } => MemoryAuditAction::Update,
            Self::Forget => MemoryAuditAction::Forget,
            Self::Invalidate { .. } => MemoryAuditAction::Invalidate,
        }
    }

    fn replacement_id(&self) -> Option<EpisodeId> {
        match self {
            Self::Invalidate { replacement_id } => replacement_id.clone(),
            Self::Update { .. } | Self::Forget => None,
        }
    }
}

/// Structured audit record persisted in an edited memory entry's `metadata.audit_trail`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryAuditEntry {
    pub action: MemoryAuditAction,
    pub timestamp_ms: u64,
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub turn_id: TurnId,
    pub logical_call_id: LogicalCallId,
    pub previous_content_digest: ContentDigest,
    pub previous_importance: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replacement_id: Option<EpisodeId>,
}

/// Agent-callable [`Tool`] wrapper for updating, forgetting, or invalidating memories (`memory_edit`).
#[derive(Clone)]
pub struct MemoryEditTool {
    store: MnemopiStore,
    scopes: MemoryToolScopes,
    redactor: MemoryRedactor,
}

impl fmt::Debug for MemoryEditTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MemoryEditTool")
            .field("scopes", &self.scopes)
            .finish_non_exhaustive()
    }
}

impl MemoryEditTool {
    /// Construct a new [`MemoryEditTool`] bound to `store`, `scopes`, and host `redactor`.
    pub fn new(store: MnemopiStore, scopes: MemoryToolScopes, redactor: MemoryRedactor) -> Self {
        Self {
            store,
            scopes,
            redactor,
        }
    }
}

fn redact_raw_edit_input(mut input: MemoryEditInput, redactor: &MemoryRedactor) -> MemoryEditInput {
    input.content = input.content.map(|content| redactor(&content));
    input.reason = input.reason.map(|reason| redactor(&reason));
    input.belief = input
        .belief
        .as_ref()
        .map(|belief| redact_belief_input(belief, redactor));
    input
}

fn validate_edit_input(
    input: MemoryEditInput,
) -> Result<(EpisodeId, ValidatedEditOp, Option<String>), SdkError> {
    let reason = input
        .reason
        .map(|raw_reason| {
            validate_text_field(&raw_reason, "memory_edit reason", MAX_REASON_BYTES)
                .map_err(SdkError::from)
        })
        .transpose()?;

    let validated_op = match input.op {
        MemoryAuditAction::Update => {
            if input.replacement_id.is_some() {
                return Err(SdkError::InvalidArgument(
                    "memory_edit `replacement_id` is only valid for `invalidate`".to_owned(),
                ));
            }
            let new_content = input
                .content
                .map(|raw_content| {
                    validate_text_field(&raw_content, "memory_edit content", MAX_CONTENT_BYTES)
                        .map_err(SdkError::from)
                })
                .transpose()?;
            let new_importance = match input.importance {
                None => None,
                Some(value) if !value.is_finite() || !(0.0..=1.0).contains(&value) => {
                    return Err(SdkError::InvalidArgument(
                        "memory_edit importance must be a finite number in [0.0, 1.0]".to_owned(),
                    ));
                }
                Some(value) => Some(value),
            };
            let new_belief = input
                .belief
                .as_ref()
                .map(|raw_belief| validate_belief_input("memory_edit", raw_belief))
                .transpose()?;
            if new_belief.is_some() && new_content.is_none() {
                return Err(SdkError::InvalidArgument(
                    "memory_edit `belief` requires `content` on `update`".to_owned(),
                ));
            }
            if new_content.is_none() && new_importance.is_none() {
                return Err(SdkError::InvalidArgument(
                    "memory_edit `update` requires `content` or `importance`".to_owned(),
                ));
            }
            ValidatedEditOp::Update {
                content: new_content,
                importance: new_importance,
                belief: new_belief,
            }
        }
        MemoryAuditAction::Forget => {
            if input.content.is_some() {
                return Err(SdkError::InvalidArgument(
                    "memory_edit `content` is only valid for `update`".to_owned(),
                ));
            }
            if input.importance.is_some() {
                return Err(SdkError::InvalidArgument(
                    "memory_edit `importance` is only valid for `update`".to_owned(),
                ));
            }
            if input.belief.is_some() {
                return Err(SdkError::InvalidArgument(
                    "memory_edit `belief` is only valid for `update`".to_owned(),
                ));
            }
            if input.replacement_id.is_some() {
                return Err(SdkError::InvalidArgument(
                    "memory_edit `replacement_id` is only valid for `invalidate`".to_owned(),
                ));
            }
            ValidatedEditOp::Forget
        }
        MemoryAuditAction::Invalidate => {
            if input.content.is_some() {
                return Err(SdkError::InvalidArgument(
                    "memory_edit `content` is only valid for `update`".to_owned(),
                ));
            }
            if input.importance.is_some() {
                return Err(SdkError::InvalidArgument(
                    "memory_edit `importance` is only valid for `update`".to_owned(),
                ));
            }
            if input.belief.is_some() {
                return Err(SdkError::InvalidArgument(
                    "memory_edit `belief` is only valid for `update`".to_owned(),
                ));
            }
            if let Some(replacement) = &input.replacement_id {
                if replacement == &input.id {
                    return Err(SdkError::InvalidArgument(
                        "memory_edit `replacement_id` must differ from target `id`".to_owned(),
                    ));
                }
            }
            ValidatedEditOp::Invalidate {
                replacement_id: input.replacement_id,
            }
        }
    };

    Ok((input.id, validated_op, reason))
}

fn append_audit_trail(
    metadata: serde_json::Value,
    audit_entry: &MemoryAuditEntry,
) -> Result<(serde_json::Map<String, serde_json::Value>, usize), MnemopiError> {
    let mut map = match metadata {
        serde_json::Value::Object(existing) => existing,
        other => {
            return Err(MnemopiError::Internal(format!(
                "corrupt episode metadata: expected JSON object, found {other}"
            )));
        }
    };
    let mut trail = match map.remove("audit_trail") {
        None => Vec::new(),
        Some(serde_json::Value::Array(items)) => items,
        Some(other) => {
            return Err(MnemopiError::Internal(format!(
                "corrupt episode metadata.audit_trail: expected JSON array, found {other}"
            )));
        }
    };
    trail.push(serde_json::to_value(audit_entry)?);
    if trail.len() > MAX_AUDIT_TRAIL_ENTRIES {
        let excess = trail.len().saturating_sub(MAX_AUDIT_TRAIL_ENTRIES);
        trail.drain(..excess);
    }
    let audit_len = trail.len();
    map.insert("audit_trail".to_owned(), serde_json::Value::Array(trail));
    Ok((map, audit_len))
}

#[async_trait]
impl Tool for MemoryEditTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: MEMORY_EDIT_TOOL_ID.to_owned(),
            description: "Update, forget, or invalidate an existing memory entry by typed ID (`ep_...`) with scope isolation and a durable audit trail. Read the full memory with `memory://entry/<id>` before calling `update`.".to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["update", "forget", "invalidate"],
                        "description": "Operation: `update` (replace content and/or importance), `forget` (permanently delete the content and everything derived from it), or `invalidate` (softly supersede and supersede derived beliefs)."
                    },
                    "id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_EPISODE_ID_LEN,
                        "description": "Typed episode ID returned by `memory_recall` or `memory_retain`."
                    },
                    "content": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_CONTENT_BYTES,
                        "description": "Replacement content for `update`."
                    },
                    "importance": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Optional replacement importance in [0.0, 1.0] for `update`."
                    },
                    "belief": belief_input_schema_json(),
                    "reason": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_REASON_BYTES,
                        "description": "Audit trail reason for this edit."
                    },
                    "replacement_id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_EPISODE_ID_LEN,
                        "description": "Optional typed ID of a superseding memory entry for `invalidate`."
                    }
                },
                "required": ["op", "id"]
            }),
            scheduling_class: SchedulingClass::Write,
            conflict_footprint: Some(memory_edit_footprint()),
            approval_severity: ApprovalSeverity::Medium,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![
                CapabilitySpec::SessionRead {
                    session_scope: None,
                },
                CapabilitySpec::SessionAppend {
                    session_scope: None,
                },
            ],
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        let input: MemoryEditInput =
            serde_json::from_value(invocation.arguments_json).map_err(|error| {
                SdkError::InvalidArgument(format!("invalid memory_edit arguments: {error}"))
            })?;

        let redacted_input = redact_raw_edit_input(input, &self.redactor);
        let (entry_id, validated_op, reason) = validate_edit_input(redacted_input)?;
        let action = validated_op.action();

        ctx.progress
            .emit(
                format!("applying memory_edit `{action}` to `{entry_id}`"),
                None,
                None,
            )
            .await?;

        let store = self.store.clone();
        let scopes = self.scopes.clone();
        let session_id = invocation.session_id;
        let branch_id = invocation.branch_id;
        let turn_id = invocation.turn_id;
        let logical_call_id = invocation.logical_call_id;

        run_blocking_tool(ctx.cancel, move |cancel| {
            let global_key = scope_key(&ExecutionContextScope::UserGlobal);
            let now_ms = now_unix_ms();

            let mut conn = store.lock().map_err(SdkError::from)?;
            if cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "memory_edit cancelled before transaction".to_owned(),
                ));
            }
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(MnemopiError::from)
                .map_err(SdkError::from)?;

            let existing = get_episode_conn(&tx, entry_id.as_str())
                .map_err(SdkError::from)?
                .filter(|episode| {
                    !episode.forgotten
                        && episode.tier != EXCHANGE_TIER
                        && scopes.is_accessible(&episode.scope_key)
                })
                .ok_or_else(|| {
                    SdkError::NotFound(format!("memory entry `{entry_id}` not found"))
                })?;

            let audit_reason = match &validated_op {
                ValidatedEditOp::Invalidate { .. } => Some(
                    reason
                        .clone()
                        .unwrap_or_else(|| DEFAULT_INVALIDATION_REASON.to_owned()),
                ),
                ValidatedEditOp::Update { .. } | ValidatedEditOp::Forget => reason.clone(),
            };

            let audit_entry = MemoryAuditEntry {
                action,
                timestamp_ms: now_ms,
                session_id,
                branch_id,
                turn_id,
                logical_call_id,
                previous_content_digest: existing.content_digest.clone(),
                previous_importance: existing.importance,
                reason: audit_reason.clone(),
                replacement_id: validated_op.replacement_id(),
            };

            let mut belief_outcome: Option<BeliefObserveOutcome> = None;
            let audit_trail_len = match validated_op {
                ValidatedEditOp::Update {
                    content,
                    importance,
                    belief,
                } => {
                    if existing.invalidated {
                        return Err(SdkError::InvalidArgument(format!(
                            "cannot update invalidated memory entry `{entry_id}`"
                        )));
                    }
                    let final_importance = importance.unwrap_or(existing.importance);
                    let (mut meta_map, audit_len) =
                        append_audit_trail(existing.metadata.clone(), &audit_entry)
                            .map_err(SdkError::from)?;
                    let content_changed = content
                        .as_deref()
                        .is_some_and(|updated| updated != existing.content);
                    let recalled_text = content
                        .as_deref()
                        .filter(|_| content_changed)
                        .map(assistant_noted_text);

                    let previous_claim_key = existing
                        .metadata
                        .get("belief_claim_key")
                        .and_then(serde_json::Value::as_str);

                    if content_changed {
                        strip_stale_content_metadata(&mut meta_map);
                    }
                    if let Some(new_belief) = &belief {
                        meta_map.insert(
                            "belief_claim_key".to_owned(),
                            serde_json::Value::String(new_belief.claim_key.clone()),
                        );
                    }
                    let new_metadata = serde_json::Value::Object(meta_map);

                    let content_update = if content_changed {
                        content.as_deref().map(|new_content| EpisodeContentUpdate {
                            new_content,
                            new_embedding: None,
                            recalled_text: recalled_text.as_deref(),
                            belief_authority: BeliefAuthority::Inferred,
                            explicit_belief: belief
                                .as_ref()
                                .map(|item| item.as_spec(BeliefAuthority::Inferred, "")),
                        })
                    } else {
                        None
                    };
                    let update = EpisodeUpdate {
                        content: content_update,
                        new_importance: final_importance,
                        new_metadata: &new_metadata,
                        now_ms,
                    };
                    belief_outcome =
                        update_episode_tx(&tx, &existing, &update).map_err(SdkError::from)?;

                    if !content_changed {
                        if let Some(new_belief) = &belief {
                            let spec = new_belief.as_spec(BeliefAuthority::Inferred, "");
                            let outcome = replace_episode_explicit_belief_tx(
                                &tx,
                                &existing,
                                previous_claim_key,
                                &spec,
                                now_ms,
                            )
                            .map_err(SdkError::from)?;
                            belief_outcome = Some(outcome);
                        }
                    }
                    audit_len
                }
                ValidatedEditOp::Forget => {
                    let (mut meta_map, audit_len) =
                        append_audit_trail(existing.metadata.clone(), &audit_entry)
                            .map_err(SdkError::from)?;
                    meta_map.insert("forgotten_at_ms".to_owned(), serde_json::json!(now_ms));
                    if let Some(reason_text) = &audit_reason {
                        meta_map.insert(
                            "forget_reason".to_owned(),
                            serde_json::Value::String(reason_text.clone()),
                        );
                    }
                    let new_metadata = serde_json::Value::Object(meta_map);
                    forget_episode_tx(&tx, &existing, &new_metadata).map_err(SdkError::from)?;
                    audit_len
                }
                ValidatedEditOp::Invalidate { replacement_id } => {
                    if let Some(repl_id) = &replacement_id {
                        let repl = get_episode_conn(&tx, repl_id.as_str())
                            .map_err(SdkError::from)?
                            .filter(|ep| {
                                scopes.is_accessible(&ep.scope_key)
                                    && ep.tier != EXCHANGE_TIER
                                    && !ep.forgotten
                                    && !ep.invalidated
                            })
                            .ok_or_else(|| {
                                SdkError::NotFound(format!(
                                    "replacement memory entry `{repl_id}` not found"
                                ))
                            })?;
                        if existing.scope_key == global_key && repl.scope_key != global_key {
                            return Err(SdkError::InvalidArgument(
                                "global memory entry cannot reference a project-local replacement_id"
                                    .to_owned(),
                            ));
                        }
                    }

                    let (mut meta_map, audit_len) =
                        append_audit_trail(existing.metadata.clone(), &audit_entry)
                            .map_err(SdkError::from)?;
                    meta_map.insert(
                        "invalidation_reason".to_owned(),
                        serde_json::Value::String(
                            audit_reason
                                .clone()
                                .unwrap_or_else(|| DEFAULT_INVALIDATION_REASON.to_owned()),
                        ),
                    );
                    if let Some(repl_id) = &replacement_id {
                        meta_map.insert(
                            "replacement_id".to_owned(),
                            serde_json::Value::String(repl_id.as_str().to_owned()),
                        );
                    }
                    let new_metadata = serde_json::Value::Object(meta_map);
                    invalidate_episode_tx(&tx, &existing, &new_metadata).map_err(SdkError::from)?;
                    audit_len
                }
            };

            if cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "memory_edit cancelled before commit".to_owned(),
                ));
            }
            tx.commit()
                .map_err(MnemopiError::from)
                .map_err(SdkError::from)?;
            if action == MemoryAuditAction::Forget {
                truncate_wal(&conn).map_err(SdkError::from)?;
            }

            let updated = get_episode_conn(&conn, entry_id.as_str()).map_err(SdkError::from)?;
            let uri = entry_id.memory_uri();
            let text = format!(
                "Memory {entry_id} ({uri}) {action} succeeded (audit_entries={audit_trail_len})."
            );
            let (bounded_text, _) = truncate_utf8_bytes(&text, MAX_TOOL_OUTPUT_BYTES, "…");

            Ok(ToolOutput {
                content_blocks: vec![ContentBlock::Text { text: bounded_text }],
                details_json: serde_json::json!({
                    "id": entry_id,
                    "uri": uri,
                    "action": action,
                    "audit_entry": audit_entry,
                    "audit_trail_len": audit_trail_len,
                    "forgotten": updated.as_ref().is_some_and(|ep| ep.forgotten),
                    "invalidated": updated.as_ref().is_some_and(|ep| ep.invalidated),
                    "importance": updated.as_ref().map(|ep| ep.importance),
                    "content_digest": updated.as_ref().map(|ep| ep.content_digest.as_hex()),
                    "belief": belief_outcome,
                }),
                is_error: false,
                artifacts: Vec::new(),
            })
        })
        .await
    }
}
