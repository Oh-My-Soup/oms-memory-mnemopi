//! `MemoryRetainTool` (`memory_retain`) — store episodic memories and structured beliefs
//! with `project | global` scoping, tags, and workspace-confined `evidence_path` validation.

use std::{fmt, path::PathBuf};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ConflictFootprint, ContentBlock, ExecutionContextScope,
    FsConstraints, MountMode, PromptRegion, SchedulingClass, SpeculationClass, ToolDescriptor,
    ToolInvocation, ToolOutput,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use rusqlite::TransactionBehavior;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::{
    MAX_TOOL_OUTPUT_BYTES, MemoryEntryId, MemoryScope,
    evidence::{
        MAX_EVIDENCE_FILE_BYTES, MAX_EVIDENCE_PATH_BYTES, validate_and_hash_evidence_path,
        validate_evidence_path_lexical,
    },
    memory_write_footprint, normalize_tags, run_blocking_tool, truncate_utf8_bytes,
    workspace_root_handle,
};
use crate::{
    beliefs::{BeliefAuthority, BeliefLedger, BeliefObservation},
    consolidate::extract_relations_from_text,
    db::{
        MnemopiError, MnemopiStore, NewEpisodeInput, canonical_text, insert_episode_tx,
        insert_fact_conn, insert_triple_conn,
    },
};

/// Canonical tool identifier advertised by [`MemoryRetainTool`].
pub const MEMORY_RETAIN_TOOL_ID: &str = "memory_retain";

/// Default salience/importance assigned to retained memories.
pub const DEFAULT_RETAIN_IMPORTANCE: f64 = 0.75;

/// Maximum byte length of a single retained memory `content` field (16 KiB).
pub const MAX_CONTENT_BYTES: usize = 16 * 1024;

/// Maximum byte length of an optional `context` annotation (2 KiB).
pub const MAX_CONTEXT_BYTES: usize = 2048;

/// Maximum number of tags attached to a retained memory (`CS-37`).
pub const MAX_TAGS: usize = 16;

/// Maximum byte length of a single tag string (`CS-37`).
pub const MAX_TAG_BYTES: usize = 64;

/// Maximum number of extracted relations persisted per retained episode (`CS-37`).
pub const MAX_EXTRACTED_RELATIONS: usize = 32;

const MAX_BELIEF_SUBJECT_BYTES: usize = 256;
const MAX_BELIEF_PREDICATE_BYTES: usize = 128;
const MAX_BELIEF_VALUE_BYTES: usize = 1024;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BeliefInput {
    subject: String,
    predicate: String,
    value: String,
    #[serde(default)]
    authority: Option<BeliefAuthority>,
    #[serde(default)]
    is_correction: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MemoryRetainInput {
    content: String,
    #[serde(default)]
    scope: MemoryScope,
    #[serde(default)]
    importance: Option<f64>,
    #[serde(default)]
    tags: Option<Vec<String>>,
    #[serde(default)]
    context: Option<String>,
    #[serde(default)]
    evidence_path: Option<String>,
    #[serde(default)]
    belief: Option<BeliefInput>,
}

struct ValidatedBeliefInput {
    subject: String,
    predicate: String,
    claim_key: String,
    value: String,
    authority: BeliefAuthority,
    is_correction: bool,
}

struct ValidatedRetainInput {
    content: String,
    scope: MemoryScope,
    importance: f64,
    tags: Vec<String>,
    context: Option<String>,
    evidence_path_raw: Option<String>,
    belief: Option<ValidatedBeliefInput>,
}

/// Agent-callable [`Tool`] wrapper storing durable episodes and beliefs (`memory_retain`).
#[derive(Clone)]
pub struct MemoryRetainTool {
    store: MnemopiStore,
    workspace_root: PathBuf,
    default_scope: ExecutionContextScope,
}

impl fmt::Debug for MemoryRetainTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MemoryRetainTool")
            .field("default_scope", &self.default_scope)
            .finish_non_exhaustive()
    }
}

impl MemoryRetainTool {
    /// Construct a new [`MemoryRetainTool`] confined to `workspace_root` for `evidence_path` checks.
    pub fn new(
        store: MnemopiStore,
        workspace_root: impl Into<PathBuf>,
        default_scope: ExecutionContextScope,
    ) -> Self {
        Self {
            store,
            workspace_root: workspace_root.into(),
            default_scope,
        }
    }
}

fn evidence_fs_constraints() -> FsConstraints {
    FsConstraints {
        max_read_bytes: Some(u64::try_from(MAX_EVIDENCE_FILE_BYTES).unwrap_or(1024 * 1024)),
        allow_list_dir: false,
        allow_subdirectories: true,
        allowed_extensions: Vec::new(),
    }
}

fn validate_belief_field(raw: &str, name: &str, max_bytes: usize) -> Result<String, SdkError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || canonical_text(trimmed).is_empty() {
        return Err(SdkError::InvalidArgument(format!(
            "memory_retain belief.{name} must not be empty"
        )));
    }
    if trimmed.len() > max_bytes {
        return Err(SdkError::InvalidArgument(format!(
            "memory_retain belief.{name} length {} exceeds maximum {max_bytes} bytes",
            trimmed.len()
        )));
    }
    if trimmed
        .chars()
        .any(|ch| ch.is_control() && !matches!(ch, '\t' | '\n' | '\r'))
    {
        return Err(SdkError::InvalidArgument(format!(
            "memory_retain belief.{name} must not contain control characters"
        )));
    }
    Ok(trimmed.to_owned())
}

fn validate_retain_input(input: MemoryRetainInput) -> Result<ValidatedRetainInput, SdkError> {
    let content = input.content.trim();
    if content.is_empty() {
        return Err(SdkError::InvalidArgument(
            "memory_retain content must not be empty".to_owned(),
        ));
    }
    if content.len() > MAX_CONTENT_BYTES {
        return Err(SdkError::InvalidArgument(format!(
            "memory_retain content length {} exceeds maximum {MAX_CONTENT_BYTES} bytes",
            content.len()
        )));
    }
    if content
        .chars()
        .any(|ch| ch.is_control() && !matches!(ch, '\t' | '\n' | '\r'))
    {
        return Err(SdkError::InvalidArgument(
            "memory_retain content must not contain control characters".to_owned(),
        ));
    }

    let importance = match input.importance {
        None => DEFAULT_RETAIN_IMPORTANCE,
        Some(value) if !value.is_finite() || !(0.0..=1.0).contains(&value) => {
            return Err(SdkError::InvalidArgument(
                "memory_retain importance must be a finite number in [0.0, 1.0]".to_owned(),
            ));
        }
        Some(value) => value,
    };

    let tags = normalize_tags(input.tags)?;

    let source_context = match input.context {
        None => None,
        Some(raw_ctx) => {
            let trimmed = raw_ctx.trim();
            if trimmed.is_empty() {
                None
            } else if trimmed.len() > MAX_CONTEXT_BYTES {
                return Err(SdkError::InvalidArgument(format!(
                    "memory_retain context length {} exceeds maximum {MAX_CONTEXT_BYTES} bytes",
                    trimmed.len()
                )));
            } else if trimmed
                .chars()
                .any(|ch| ch.is_control() && !matches!(ch, '\t' | '\n' | '\r'))
            {
                return Err(SdkError::InvalidArgument(
                    "memory_retain context must not contain control characters".to_owned(),
                ));
            } else {
                Some(trimmed.to_owned())
            }
        }
    };

    if input.scope == MemoryScope::Global && input.evidence_path.is_some() {
        return Err(SdkError::InvalidArgument(
            "global memories cannot reference a project-local evidence_path".to_owned(),
        ));
    }
    if let Some(raw_evidence) = &input.evidence_path {
        let _ = validate_evidence_path_lexical(raw_evidence).map_err(SdkError::from)?;
    }

    let belief = match input.belief {
        None => None,
        Some(raw_belief) => {
            let subject =
                validate_belief_field(&raw_belief.subject, "subject", MAX_BELIEF_SUBJECT_BYTES)?;
            let predicate = validate_belief_field(
                &raw_belief.predicate,
                "predicate",
                MAX_BELIEF_PREDICATE_BYTES,
            )?;
            let value = validate_belief_field(&raw_belief.value, "value", MAX_BELIEF_VALUE_BYTES)?;
            let claim_key = format!(
                "{}:{}",
                canonical_text(&subject),
                canonical_text(&predicate)
            );
            let authority = raw_belief
                .authority
                .unwrap_or(if input.evidence_path.is_some() {
                    BeliefAuthority::Tool
                } else {
                    BeliefAuthority::User
                });
            Some(ValidatedBeliefInput {
                subject,
                predicate,
                claim_key,
                value,
                authority,
                is_correction: raw_belief.is_correction,
            })
        }
    };

    Ok(ValidatedRetainInput {
        content: content.to_owned(),
        scope: input.scope,
        importance,
        tags,
        context: source_context,
        evidence_path_raw: input.evidence_path,
        belief,
    })
}

#[async_trait]
impl Tool for MemoryRetainTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: MEMORY_RETAIN_TOOL_ID.to_owned(),
            description: "Store a durable episodic memory and optional structured belief in `project` (default) or `global` scope, with optional `tags`, `context`, and workspace-confined `evidence_path` (project scope only; readable non-sensitive UTF-8 file <= 1 MiB without `..`, absolute paths, or symlinks).".to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "content": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_CONTENT_BYTES,
                        "description": "Self-contained durable information to remember."
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["project", "global"],
                        "description": "Storage scope (`project` default; `global` for durable cross-project knowledge)."
                    },
                    "importance": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Salience/importance weight in [0.0, 1.0] (defaults to 0.75)."
                    },
                    "tags": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": MAX_TAG_BYTES
                        },
                        "maxItems": MAX_TAGS,
                        "description": "Optional categorical tags attached to the memory."
                    },
                    "context": {
                        "type": "string",
                        "maxLength": MAX_CONTEXT_BYTES,
                        "description": "Optional source context or rationale."
                    },
                    "evidence_path": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_EVIDENCE_PATH_BYTES,
                        "description": "Optional workspace-relative UTF-8 text file (<= 1 MiB, no symlinks, no `..`, project scope only) supporting this memory or belief."
                    },
                    "belief": {
                        "type": "object",
                        "additionalProperties": false,
                        "description": "Optional structured belief claim recorded atomically in the belief ledger.",
                        "properties": {
                            "subject": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": MAX_BELIEF_SUBJECT_BYTES
                            },
                            "predicate": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": MAX_BELIEF_PREDICATE_BYTES
                            },
                            "value": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": MAX_BELIEF_VALUE_BYTES
                            },
                            "authority": {
                                "type": "string",
                                "enum": ["user", "tool", "inferred"]
                            },
                            "is_correction": {
                                "type": "boolean"
                            }
                        },
                        "required": ["subject", "predicate", "value"]
                    }
                },
                "required": ["content"]
            }),
            scheduling_class: SchedulingClass::Write,
            conflict_footprint: Some(memory_write_footprint(false)),
            approval_severity: ApprovalSeverity::Medium,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![
                CapabilitySpec::SessionAppend {
                    session_scope: None,
                },
                CapabilitySpec::FsRead {
                    root_handle: workspace_root_handle(),
                    subpath: None,
                    constraints: evidence_fs_constraints(),
                },
            ],
        }
    }

    fn invocation_capabilities(
        &self,
        arguments: &serde_json::Value,
    ) -> Result<Vec<CapabilitySpec>, SdkError> {
        let input: MemoryRetainInput =
            serde_json::from_value(arguments.clone()).map_err(|error| {
                SdkError::InvalidArgument(format!("invalid memory_retain arguments: {error}"))
            })?;
        let validated = validate_retain_input(input)?;
        let mut capabilities = vec![CapabilitySpec::SessionAppend {
            session_scope: None,
        }];
        if let Some(raw_evidence) = &validated.evidence_path_raw {
            let rel_path = validate_evidence_path_lexical(raw_evidence).map_err(SdkError::from)?;
            capabilities.push(CapabilitySpec::FsRead {
                root_handle: workspace_root_handle(),
                subpath: Some(rel_path),
                constraints: evidence_fs_constraints(),
            });
        }
        Ok(capabilities)
    }

    fn invocation_footprint(&self, arguments: &serde_json::Value) -> Option<ConflictFootprint> {
        let reads_workspace = arguments
            .get("evidence_path")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|raw| !raw.trim().is_empty());
        Some(memory_write_footprint(reads_workspace))
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        let input: MemoryRetainInput =
            serde_json::from_value(invocation.arguments_json).map_err(|error| {
                SdkError::InvalidArgument(format!("invalid memory_retain arguments: {error}"))
            })?;
        let validated = validate_retain_input(input)?;

        ctx.progress
            .emit(
                format!("retaining memory in scope `{}`", validated.scope),
                None,
                None,
            )
            .await?;

        let store = self.store.clone();
        let workspace_root = self.workspace_root.clone();
        let default_scope = self.default_scope.clone();
        let session_id = invocation.session_id;
        let branch_id = invocation.branch_id;
        let turn_id = invocation.turn_id;

        run_blocking_tool(ctx.cancel, move |cancel| {
            // Perform confined filesystem evidence validation and hashing BEFORE locking SQLite.
            let evidence = match &validated.evidence_path_raw {
                Some(raw_path) => {
                    Some(validate_and_hash_evidence_path(&workspace_root, raw_path)
                        .map_err(SdkError::from)?)
                }
                None => None,
            };
            if cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "memory_retain cancelled before transaction".to_owned(),
                ));
            }

            let target_scope_key = validated.scope.resolve_scope_key(&default_scope);

            let mut meta = serde_json::Map::new();
            meta.insert(
                "source".to_owned(),
                serde_json::Value::String("memory_retain".to_owned()),
            );
            meta.insert(
                "scope".to_owned(),
                serde_json::Value::String(validated.scope.as_str().to_owned()),
            );
            meta.insert("session_id".to_owned(), serde_json::json!(session_id));
            meta.insert("branch_id".to_owned(), serde_json::json!(branch_id));
            meta.insert("turn_id".to_owned(), serde_json::json!(turn_id));
            if !validated.tags.is_empty() {
                meta.insert("tags".to_owned(), serde_json::json!(validated.tags));
            }
            if let Some(context_text) = &validated.context {
                meta.insert(
                    "context".to_owned(),
                    serde_json::Value::String(context_text.clone()),
                );
            }
            if let Some(ev) = &evidence {
                meta.insert(
                    "evidence_path".to_owned(),
                    serde_json::Value::String(ev.relative_path.as_str().to_owned()),
                );
                meta.insert(
                    "evidence_digest".to_owned(),
                    serde_json::Value::String(ev.digest.as_hex().to_owned()),
                );
                meta.insert(
                    "evidence_bytes".to_owned(),
                    serde_json::json!(ev.byte_size),
                );
            }
            if let Some(belief) = &validated.belief {
                meta.insert(
                    "belief_claim_key".to_owned(),
                    serde_json::Value::String(belief.claim_key.clone()),
                );
            }

            let mut ep_input = NewEpisodeInput::new(&target_scope_key, &validated.content);
            ep_input.importance = validated.importance;
            ep_input.placement = PromptRegion::TurnLocalRecall;
            ep_input.metadata = serde_json::Value::Object(meta);

            let mut conn = store.lock().map_err(SdkError::from)?;
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(MnemopiError::from)
                .map_err(SdkError::from)?;

            let episode = insert_episode_tx(&tx, ep_input, None).map_err(SdkError::from)?;

            let belief_outcome = if let Some(belief) = &validated.belief {
                let evidence_digest = evidence.as_ref().map_or_else(
                    || {
                        hex::encode(Sha256::digest(
                            format!("{}:{}:{}", belief.claim_key, belief.value, episode.id)
                                .as_bytes(),
                        ))
                    },
                    |ev| ev.digest.as_hex().to_owned(),
                );
                insert_fact_conn(
                    &tx,
                    &episode.scope_key,
                    &episode.id,
                    &belief.subject,
                    &belief.predicate,
                    &belief.value,
                    0.9,
                    episode.created_at_ms,
                )
                .map_err(SdkError::from)?;
                insert_triple_conn(
                    &tx,
                    &episode.scope_key,
                    &episode.id,
                    &belief.subject,
                    &belief.predicate,
                    &belief.value,
                    1.0,
                    episode.created_at_ms,
                )
                .map_err(SdkError::from)?;
                let outcome = BeliefLedger::observe_tx(
                    &tx,
                    BeliefObservation {
                        scope_key: episode.scope_key.clone(),
                        claim_key: belief.claim_key.clone(),
                        stance: belief.value.clone(),
                        evidence_digest,
                        episode_id: episode.id.clone(),
                        authority: belief.authority,
                        is_correction: belief.is_correction,
                        created_at_ms: Some(episode.created_at_ms),
                    },
                )
                .map_err(SdkError::from)?;
                Some(outcome)
            } else {
                None
            };

            // Extract deterministic structured relations from prose so graph/fact voices
            // and `memory_reflect` can traverse newly retained memories immediately.
            let extracted = extract_relations_from_text(&episode.content);
            for rel in extracted.into_iter().take(MAX_EXTRACTED_RELATIONS) {
                let matches_explicit = validated.belief.as_ref().is_some_and(|belief| {
                    canonical_text(&belief.subject) == canonical_text(&rel.subject)
                        && canonical_text(&belief.predicate) == canonical_text(&rel.predicate)
                        && canonical_text(&belief.value) == canonical_text(&rel.object)
                });
                if matches_explicit {
                    continue;
                }
                insert_fact_conn(
                    &tx,
                    &episode.scope_key,
                    &episode.id,
                    &rel.subject,
                    &rel.predicate,
                    &rel.object,
                    0.85,
                    episode.created_at_ms,
                )
                .map_err(SdkError::from)?;
                insert_triple_conn(
                    &tx,
                    &episode.scope_key,
                    &episode.id,
                    &rel.subject,
                    &rel.predicate,
                    &rel.object,
                    1.0,
                    episode.created_at_ms,
                )
                .map_err(SdkError::from)?;
            }

            if cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "memory_retain cancelled before commit".to_owned(),
                ));
            }
            tx.commit()
                .map_err(MnemopiError::from)
                .map_err(SdkError::from)?;

            let entry_id = MemoryEntryId::new(episode.id.clone()).map_err(SdkError::from)?;
            let uri = entry_id.memory_uri();
            let mut summary_lines = vec![format!(
                "Stored memory {} ({uri}) in scope `{}` (salience={:.2}).",
                entry_id, validated.scope, episode.importance
            )];
            if !validated.tags.is_empty() {
                summary_lines.push(format!("Tags: {}", validated.tags.join(", ")));
            }
            if let Some(ev) = &evidence {
                summary_lines.push(format!(
                    "Evidence: {} (sha256:{}, {} bytes)",
                    ev.relative_path,
                    ev.digest.as_hex(),
                    ev.byte_size
                ));
            }
            if let Some(outcome) = &belief_outcome {
                summary_lines.push(format!(
                    "Belief {}: {} = {} (status={:?}, confidence={:.2}, confirmation={}, contradicted={}, superseded={})",
                    outcome.belief.belief_id,
                    outcome.belief.claim_key,
                    outcome.belief.stance,
                    outcome.belief.status,
                    outcome.belief.confidence,
                    outcome.confirmation,
                    outcome.contradicted_belief_ids.len(),
                    outcome.superseded_belief_ids.len(),
                ));
            }
            let (bounded_text, _) =
                truncate_utf8_bytes(&summary_lines.join("\n"), MAX_TOOL_OUTPUT_BYTES, "\n…");

            Ok(ToolOutput {
                content_blocks: vec![ContentBlock::Text { text: bounded_text }],
                details_json: serde_json::json!({
                    "id": entry_id,
                    "uri": uri,
                    "scope": validated.scope.as_str(),
                    "scope_key": episode.scope_key,
                    "importance": episode.importance,
                    "tags": validated.tags,
                    "evidence": evidence,
                    "belief": belief_outcome,
                    "created_at_ms": episode.created_at_ms,
                }),
                is_error: false,
                artifacts: Vec::new(),
            })
        })
        .await
    }
}
