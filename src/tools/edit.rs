//! `MemoryEditTool` (`memory_edit`) — update, retract (`forget`), or invalidate an existing
//! memory entry by typed [`MemoryEntryId`] with scope isolation and a durable audit trail.

use std::{fmt, slice};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, BlobRef, BranchId, CapabilitySpec, ContentBlock, ContentDigest,
    ExecutionContextScope, LogicalCallId, MountMode, SchedulingClass, SessionId, SpeculationClass,
    ToolDescriptor, ToolInvocation, ToolOutput, TurnId,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use rusqlite::{TransactionBehavior, params};
use serde::{Deserialize, Serialize};

use super::{
    MAX_CONTENT_BYTES, MAX_EXTRACTED_RELATIONS, MAX_MEMORY_ENTRY_ID_LEN, MAX_TOOL_OUTPUT_BYTES,
    MemoryEntryId, memory_edit_footprint, run_blocking_tool, truncate_utf8_bytes,
};
use crate::{
    beliefs::BeliefLedger,
    consolidate::reindex_episode_relations_tx,
    db::{
        DEFAULT_EMBEDDING_DIM, EXCHANGE_TIER, EmbeddingFingerprint, MnemopiError, MnemopiStore,
        encode_binary_sign_vector, encode_f32_blob, get_episode_conn, hash_ngram_embed,
        now_unix_ms, scope_key, u64_to_i64,
    },
};

/// Canonical tool identifier advertised by [`MemoryEditTool`].
pub const MEMORY_EDIT_TOOL_ID: &str = "memory_edit";

/// Maximum number of audit entries retained per memory episode (`CS-37`).
pub const MAX_AUDIT_TRAIL_ENTRIES: usize = 64;

/// Maximum byte length of an edit audit `reason`.
const MAX_REASON_BYTES: usize = 1024;

/// Default reason recorded when `invalidate` is invoked without an explicit `reason`.
const DEFAULT_INVALIDATION_REASON: &str = "invalidated via memory_edit";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum EditOperation {
    Update,
    Retract,
    Forget,
    Invalidate,
}

impl EditOperation {
    const fn canonical_name(self) -> &'static str {
        match self {
            Self::Update => "update",
            Self::Retract | Self::Forget => "retract",
            Self::Invalidate => "invalidate",
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MemoryEditInput {
    op: EditOperation,
    id: MemoryEntryId,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    importance: Option<f64>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    replacement_id: Option<MemoryEntryId>,
}

/// Structured audit record persisted in an edited memory entry's `metadata.audit_trail`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryAuditEntry {
    pub action: String,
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
    pub replacement_id: Option<MemoryEntryId>,
}

/// Agent-callable [`Tool`] wrapper for updating, retracting, or invalidating memories (`memory_edit`).
#[derive(Clone)]
pub struct MemoryEditTool {
    store: MnemopiStore,
    default_scope: ExecutionContextScope,
}

impl fmt::Debug for MemoryEditTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MemoryEditTool")
            .field("default_scope", &self.default_scope)
            .finish_non_exhaustive()
    }
}

impl MemoryEditTool {
    /// Construct a new [`MemoryEditTool`] bound to `store` and `default_scope`.
    pub const fn new(store: MnemopiStore, default_scope: ExecutionContextScope) -> Self {
        Self {
            store,
            default_scope,
        }
    }
}

fn validate_optional_reason(raw: Option<String>) -> Result<Option<String>, SdkError> {
    let Some(reason) = raw else {
        return Ok(None);
    };
    let trimmed = reason.trim();
    if trimmed.is_empty() {
        return Err(SdkError::InvalidArgument(
            "memory_edit reason must not be empty when provided".to_owned(),
        ));
    }
    if trimmed.len() > MAX_REASON_BYTES {
        return Err(SdkError::InvalidArgument(format!(
            "memory_edit reason length {} exceeds maximum {MAX_REASON_BYTES} bytes",
            trimmed.len()
        )));
    }
    if trimmed
        .chars()
        .any(|ch| ch.is_control() && !matches!(ch, '\t' | '\n' | '\r'))
    {
        return Err(SdkError::InvalidArgument(
            "memory_edit reason must not contain control characters".to_owned(),
        ));
    }
    Ok(Some(trimmed.to_owned()))
}

fn append_audit_trail(
    metadata: serde_json::Value,
    audit_entry: &MemoryAuditEntry,
) -> Result<(serde_json::Map<String, serde_json::Value>, usize), MnemopiError> {
    let mut map = match metadata {
        serde_json::Value::Object(existing) => existing,
        _ => serde_json::Map::new(),
    };
    let mut trail = match map.remove("audit_trail") {
        Some(serde_json::Value::Array(items)) => items,
        _ => Vec::new(),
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
            description: "Update, retract (`forget`), or invalidate an existing memory entry by typed ID (`ep_...`) with scope isolation and a durable audit trail. Read the full memory with `memory://entry/<id>` before calling `update`.".to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["update", "retract", "forget", "invalidate"],
                        "description": "Operation: `update` (replace content and/or importance), `retract`/`forget` (permanently hide and purge indexes), or `invalidate` (softly supersede and supersede derived beliefs)."
                    },
                    "id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_MEMORY_ENTRY_ID_LEN,
                        "description": "Typed memory entry ID returned by `memory_recall` or `memory_retain`."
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
                        "description": "Optional replacement salience/importance in [0.0, 1.0] for `update`."
                    },
                    "reason": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_REASON_BYTES,
                        "description": "Audit trail reason for this edit."
                    },
                    "replacement_id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_MEMORY_ENTRY_ID_LEN,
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

        let reason = validate_optional_reason(input.reason)?;

        let new_content = match input.content {
            None => None,
            Some(raw_content) => {
                if input.op != EditOperation::Update {
                    return Err(SdkError::InvalidArgument(
                        "memory_edit `content` is only valid for `update`".to_owned(),
                    ));
                }
                let trimmed = raw_content.trim();
                if trimmed.is_empty() {
                    return Err(SdkError::InvalidArgument(
                        "memory_edit updated content must not be empty".to_owned(),
                    ));
                }
                if trimmed.len() > MAX_CONTENT_BYTES {
                    return Err(SdkError::InvalidArgument(format!(
                        "memory_edit content length {} exceeds maximum {MAX_CONTENT_BYTES} bytes",
                        trimmed.len()
                    )));
                }
                if trimmed
                    .chars()
                    .any(|ch| ch.is_control() && !matches!(ch, '\t' | '\n' | '\r'))
                {
                    return Err(SdkError::InvalidArgument(
                        "memory_edit content must not contain control characters".to_owned(),
                    ));
                }
                Some(trimmed.to_owned())
            }
        };

        let new_importance = match input.importance {
            None => None,
            Some(value) => {
                if input.op != EditOperation::Update {
                    return Err(SdkError::InvalidArgument(
                        "memory_edit `importance` is only valid for `update`".to_owned(),
                    ));
                }
                if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                    return Err(SdkError::InvalidArgument(
                        "memory_edit importance must be a finite number in [0.0, 1.0]".to_owned(),
                    ));
                }
                Some(value)
            }
        };

        if input.op == EditOperation::Update && new_content.is_none() && new_importance.is_none() {
            return Err(SdkError::InvalidArgument(
                "memory_edit `update` requires `content` or `importance`".to_owned(),
            ));
        }

        if let Some(replacement) = &input.replacement_id {
            if input.op != EditOperation::Invalidate {
                return Err(SdkError::InvalidArgument(
                    "memory_edit `replacement_id` is only valid for `invalidate`".to_owned(),
                ));
            }
            if replacement == &input.id {
                return Err(SdkError::InvalidArgument(
                    "memory_edit `replacement_id` must differ from target `id`".to_owned(),
                ));
            }
        }

        ctx.progress
            .emit(
                format!(
                    "applying memory_edit `{}` to `{}`",
                    input.op.canonical_name(),
                    input.id
                ),
                None,
                None,
            )
            .await?;

        let store = self.store.clone();
        let default_scope = self.default_scope.clone();
        let session_id = invocation.session_id;
        let branch_id = invocation.branch_id;
        let turn_id = invocation.turn_id;
        let logical_call_id = invocation.logical_call_id;
        let op = input.op;
        let entry_id = input.id;
        let replacement_id = input.replacement_id;

        run_blocking_tool(ctx.cancel, move |cancel| {
            let project_key = scope_key(&default_scope);
            let global_key = scope_key(&ExecutionContextScope::UserGlobal);
            let is_accessible = |skey: &str| skey == project_key || skey == global_key;

            let now_ms = now_unix_ms();
            let now_i64 = u64_to_i64(now_ms, "timestamp_ms").map_err(SdkError::from)?;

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
                    is_accessible(&episode.scope_key) && episode.tier != EXCHANGE_TIER
                })
                .ok_or_else(|| {
                    SdkError::NotFound(format!("memory entry `{entry_id}` not found"))
                })?;

            let audit_reason = match op {
                EditOperation::Invalidate => Some(
                    reason
                        .clone()
                        .unwrap_or_else(|| DEFAULT_INVALIDATION_REASON.to_owned()),
                ),
                EditOperation::Update | EditOperation::Retract | EditOperation::Forget => {
                    reason.clone()
                }
            };

            let audit_entry = MemoryAuditEntry {
                action: op.canonical_name().to_owned(),
                timestamp_ms: now_ms,
                session_id,
                branch_id,
                turn_id,
                logical_call_id,
                previous_content_digest: existing.content_digest.clone(),
                previous_importance: existing.importance,
                reason: audit_reason.clone(),
                replacement_id: replacement_id.clone(),
            };

            let audit_trail_len = match op {
                EditOperation::Update => {
                    if existing.forgotten || existing.invalidated {
                        return Err(SdkError::InvalidArgument(format!(
                            "cannot update retracted or invalidated memory entry `{entry_id}`"
                        )));
                    }
                    let content_changed = new_content
                        .as_deref()
                        .is_some_and(|updated_text| updated_text != existing.content);
                    let final_content = new_content.unwrap_or_else(|| existing.content.clone());
                    let final_importance = new_importance.unwrap_or(existing.importance);
                    let emb = hash_ngram_embed(&final_content, DEFAULT_EMBEDDING_DIM);
                    let emb_fp = EmbeddingFingerprint::hash_ngram(DEFAULT_EMBEDDING_DIM);
                    let emb_dim_i64 = i64::try_from(emb_fp.dimensions).unwrap_or(128);
                    let emb_blob = encode_f32_blob(&emb);
                    let bin_vec = encode_binary_sign_vector(&emb);
                    let new_digest = ContentDigest::sha256_of(final_content.as_bytes());
                    let new_blob_ref = BlobRef::from_sha256_digest(&new_digest);

                    if content_changed {
                        reindex_episode_relations_tx(
                            &tx,
                            &existing.scope_key,
                            entry_id.as_str(),
                            &final_content,
                            &existing.metadata,
                            now_ms,
                            MAX_EXTRACTED_RELATIONS,
                            true,
                        )
                        .map_err(SdkError::from)?;
                    }

                    let (meta_map, audit_len) =
                        append_audit_trail(existing.metadata, &audit_entry)
                            .map_err(SdkError::from)?;
                    let meta_json = serde_json::to_string(&serde_json::Value::Object(meta_map))
                        .map_err(MnemopiError::from)
                        .map_err(SdkError::from)?;

                    tx.execute(
                        "INSERT OR IGNORE INTO contribution_blobs (scope_key, blob_ref, sha256_hex, bytes)
                         VALUES (?1, ?2, ?3, ?4)",
                        params![
                            existing.scope_key,
                            new_blob_ref.as_str(),
                            new_digest.as_hex(),
                            final_content.as_bytes(),
                        ],
                    )
                    .map_err(MnemopiError::from)
                    .map_err(SdkError::from)?;

                    tx.execute(
                        "UPDATE episodic_memory
                         SET content = ?1, importance = ?2, embedding_blob = ?3, binary_vec = ?4,
                             content_digest = ?5, blob_ref = ?6, last_accessed_ms = ?7,
                             metadata_json = ?8, embedding_provider = ?9, embedding_model = ?10,
                             embedding_dim = ?11, embedding_fingerprint = ?12
                         WHERE id = ?13",
                        params![
                            final_content,
                            final_importance,
                            emb_blob,
                            bin_vec,
                            new_digest.as_hex(),
                            new_blob_ref.as_str(),
                            now_i64,
                            meta_json,
                            emb_fp.provider_id,
                            emb_fp.model_id,
                            emb_dim_i64,
                            emb_fp.fingerprint_sha256,
                            entry_id.as_str(),
                        ],
                    )
                    .map_err(MnemopiError::from)
                    .map_err(SdkError::from)?;

                    tx.execute(
                        "DELETE FROM contribution_blobs
                         WHERE scope_key = ?1 AND blob_ref = ?2
                           AND blob_ref NOT IN (SELECT blob_ref FROM episodic_memory WHERE scope_key = ?1)",
                        params![existing.scope_key, existing.blob_ref.as_str()],
                    )
                    .map_err(MnemopiError::from)
                    .map_err(SdkError::from)?;

                    tx.execute(
                        "DELETE FROM fts_episodes WHERE episode_id = ?1",
                        params![entry_id.as_str()],
                    )
                    .map_err(MnemopiError::from)
                    .map_err(SdkError::from)?;

                    tx.execute(
                        "INSERT INTO fts_episodes (episode_id, content) VALUES (?1, ?2)",
                        params![entry_id.as_str(), final_content],
                    )
                    .map_err(MnemopiError::from)
                    .map_err(SdkError::from)?;

                    audit_len
                }
                EditOperation::Retract | EditOperation::Forget => {
                    let (mut meta_map, audit_len) =
                        append_audit_trail(existing.metadata, &audit_entry)
                            .map_err(SdkError::from)?;
                    meta_map.insert("retracted_at_ms".to_owned(), serde_json::json!(now_ms));
                    if let Some(reason_text) = &audit_reason {
                        meta_map.insert(
                            "retraction_reason".to_owned(),
                            serde_json::Value::String(reason_text.clone()),
                        );
                    }
                    let meta_json = serde_json::to_string(&serde_json::Value::Object(meta_map))
                        .map_err(MnemopiError::from)
                        .map_err(SdkError::from)?;

                    tx.execute(
                        "UPDATE episodic_memory
                         SET forgotten = 1, metadata_json = ?1
                         WHERE id = ?2",
                        params![meta_json, entry_id.as_str()],
                    )
                    .map_err(MnemopiError::from)
                    .map_err(SdkError::from)?;

                    tx.execute(
                        "DELETE FROM fts_episodes WHERE episode_id = ?1",
                        params![entry_id.as_str()],
                    )
                    .map_err(MnemopiError::from)
                    .map_err(SdkError::from)?;

                    tx.execute(
                        "DELETE FROM facts WHERE episode_id = ?1",
                        params![entry_id.as_str()],
                    )
                    .map_err(MnemopiError::from)
                    .map_err(SdkError::from)?;

                    tx.execute(
                        "DELETE FROM triples WHERE episode_id = ?1",
                        params![entry_id.as_str()],
                    )
                    .map_err(MnemopiError::from)
                    .map_err(SdkError::from)?;

                    let ep_id_owned = entry_id.as_str().to_owned();
                    BeliefLedger::remove_episodes_tx(
                        &tx,
                        Some(&existing.scope_key),
                        slice::from_ref(&ep_id_owned),
                    )
                    .map_err(SdkError::from)?;

                    audit_len
                }
                EditOperation::Invalidate => {
                    if existing.forgotten {
                        return Err(SdkError::NotFound(format!(
                            "memory entry `{entry_id}` not found"
                        )));
                    }
                    if let Some(repl_id) = &replacement_id {
                        let repl = get_episode_conn(&tx, repl_id.as_str())
                            .map_err(SdkError::from)?
                            .filter(|ep| {
                                is_accessible(&ep.scope_key)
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
                        append_audit_trail(existing.metadata, &audit_entry)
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
                    let meta_json = serde_json::to_string(&serde_json::Value::Object(meta_map))
                        .map_err(MnemopiError::from)
                        .map_err(SdkError::from)?;

                    tx.execute(
                        "UPDATE episodic_memory
                         SET invalidated = 1, metadata_json = ?1
                         WHERE id = ?2",
                        params![meta_json, entry_id.as_str()],
                    )
                    .map_err(MnemopiError::from)
                    .map_err(SdkError::from)?;

                    tx.execute(
                        "DELETE FROM fts_episodes WHERE episode_id = ?1",
                        params![entry_id.as_str()],
                    )
                    .map_err(MnemopiError::from)
                    .map_err(SdkError::from)?;

                    tx.execute(
                        "DELETE FROM facts WHERE episode_id = ?1",
                        params![entry_id.as_str()],
                    )
                    .map_err(MnemopiError::from)
                    .map_err(SdkError::from)?;

                    tx.execute(
                        "DELETE FROM triples WHERE episode_id = ?1",
                        params![entry_id.as_str()],
                    )
                    .map_err(MnemopiError::from)
                    .map_err(SdkError::from)?;

                    BeliefLedger::invalidate_episode_tx(&tx, &existing.scope_key, entry_id.as_str())
                        .map_err(SdkError::from)?;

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

            let updated = get_episode_conn(&conn, entry_id.as_str()).map_err(SdkError::from)?;
            let uri = entry_id.memory_uri();
            let text = format!(
                "Memory {} ({uri}) {} succeeded (audit_entries={audit_trail_len}).",
                entry_id,
                op.canonical_name()
            );
            let (bounded_text, _) = truncate_utf8_bytes(&text, MAX_TOOL_OUTPUT_BYTES, "…");

            Ok(ToolOutput {
                content_blocks: vec![ContentBlock::Text { text: bounded_text }],
                details_json: serde_json::json!({
                    "id": entry_id,
                    "uri": uri,
                    "action": op.canonical_name(),
                    "audit_entry": audit_entry,
                    "audit_trail_len": audit_trail_len,
                    "forgotten": updated.as_ref().is_some_and(|ep| ep.forgotten),
                    "invalidated": updated.as_ref().is_some_and(|ep| ep.invalidated),
                    "importance": updated.as_ref().map(|ep| ep.importance),
                    "content_digest": updated.as_ref().map(|ep| ep.content_digest.as_hex()),
                }),
                is_error: false,
                artifacts: Vec::new(),
            })
        })
        .await
    }
}
