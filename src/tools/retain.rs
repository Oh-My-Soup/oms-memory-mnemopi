//! `MemoryRetainTool` (`memory_retain`) — store episodic memories and structured beliefs
//! with `project | global` scoping, tags, host redaction (`CS-55`), and brokered
//! `evidence_path` verification (`CS-19`).

use std::fmt;

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ConflictFootprint, ContentBlock, FsConstraints, MountMode,
    PromptRegion, RelativeResourcePath, SchedulingClass, SpeculationClass, ToolDescriptor,
    ToolInvocation, ToolOutput,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use rusqlite::TransactionBehavior;
use serde::Deserialize;

use super::{
    EpisodeId, MAX_TOOL_OUTPUT_BYTES, MemoryRedactor, MemoryScope, MemoryToolScopes,
    assistant_noted_text,
    evidence::{
        MAX_EVIDENCE_FILE_BYTES, MAX_EVIDENCE_PATH_BYTES, read_and_hash_evidence_via_broker,
        validate_evidence_path_lexical,
    },
    memory_write_footprint, normalize_tags, run_blocking_tool, truncate_utf8_bytes,
    validate_text_field, workspace_root_handle,
};
use crate::{
    beliefs::{BeliefAuthority, BeliefLedger, BeliefObservation, BeliefObserveOutcome},
    consolidate::{
        BeliefRecordCtx, MAX_EXTRACTED_RELATIONS, extract_relations_from_text,
        insert_relation_fact_and_triple_tx, is_functional_belief_predicate,
        record_extracted_beliefs_tx,
    },
    db::{
        MnemopiError, MnemopiStore, NewEpisodeInput, canonical_text, insert_episode_tx,
        insert_fact_conn, insert_triple_conn,
    },
};

/// Canonical tool identifier advertised by [`MemoryRetainTool`].
pub const MEMORY_RETAIN_TOOL_ID: &str = "memory_retain";

/// Default importance assigned to retained memories.
pub(crate) const DEFAULT_RETAIN_IMPORTANCE: f64 = 0.75;

/// Maximum byte length of a single retained memory `content` field (16 KiB).
pub(crate) const MAX_CONTENT_BYTES: usize = 16 * 1024;

/// Maximum byte length of an optional `context` annotation (2 KiB).
pub(crate) const MAX_CONTEXT_BYTES: usize = 2048;

/// Maximum number of tags attached to a retained memory (`CS-37`).
pub(crate) const MAX_TAGS: usize = 16;

/// Maximum byte length of a single tag string (`CS-37`).
pub(crate) const MAX_TAG_BYTES: usize = 64;

const MAX_BELIEF_SUBJECT_BYTES: usize = 256;
const MAX_BELIEF_PREDICATE_BYTES: usize = 128;
const MAX_BELIEF_VALUE_BYTES: usize = 1024;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BeliefInput {
    pub(super) subject: String,
    pub(super) predicate: String,
    pub(super) value: String,
    #[serde(default)]
    pub(super) is_correction: bool,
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

pub(super) struct ValidatedBeliefInput {
    pub(super) subject: String,
    pub(super) predicate: String,
    pub(super) claim_key: String,
    pub(super) value: String,
    pub(super) is_correction: bool,
}

pub(super) fn belief_input_schema_json() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "additionalProperties": false,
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
            "is_correction": {
                "type": "boolean",
                "description": "True if this explicitly corrects an outdated belief."
            }
        },
        "required": ["subject", "predicate", "value"]
    })
}

pub(super) fn redact_belief_input(belief: &BeliefInput, redactor: &MemoryRedactor) -> BeliefInput {
    BeliefInput {
        subject: redactor(&belief.subject),
        predicate: redactor(&belief.predicate),
        value: redactor(&belief.value),
        is_correction: belief.is_correction,
    }
}

pub(super) fn record_explicit_belief_tx(
    tx: &rusqlite::Transaction<'_>,
    scope_key: &str,
    episode_id: &str,
    created_at_ms: u64,
    belief: &ValidatedBeliefInput,
    authority: BeliefAuthority,
    evidence_digest: String,
) -> Result<BeliefObserveOutcome, MnemopiError> {
    insert_fact_conn(
        tx,
        scope_key,
        episode_id,
        &belief.subject,
        &belief.predicate,
        &belief.value,
        0.9,
        created_at_ms,
    )?;
    insert_triple_conn(
        tx,
        scope_key,
        episode_id,
        &belief.subject,
        &belief.predicate,
        &belief.value,
        1.0,
        created_at_ms,
    )?;
    BeliefLedger::observe_tx(
        tx,
        BeliefObservation {
            scope_key: scope_key.to_owned(),
            claim_key: belief.claim_key.clone(),
            stance: belief.value.clone(),
            evidence_digest,
            episode_id: episode_id.to_owned(),
            authority,
            is_correction: belief.is_correction,
            created_at_ms: Some(created_at_ms),
        },
    )
}

struct ValidatedRetainInput {
    content: String,
    scope: MemoryScope,
    target_scope_key: String,
    importance: f64,
    tags: Vec<String>,
    context: Option<String>,
    evidence_rel_path: Option<RelativeResourcePath>,
    belief: Option<ValidatedBeliefInput>,
}

/// Agent-callable [`Tool`] wrapper storing durable episodes and beliefs (`memory_retain`).
#[derive(Clone)]
pub struct MemoryRetainTool {
    store: MnemopiStore,
    scopes: MemoryToolScopes,
    redactor: MemoryRedactor,
}

impl fmt::Debug for MemoryRetainTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MemoryRetainTool")
            .field("scopes", &self.scopes)
            .finish_non_exhaustive()
    }
}

impl MemoryRetainTool {
    /// Construct a new [`MemoryRetainTool`] bound to `store`, `scopes`, and host `redactor`.
    pub fn new(store: MnemopiStore, scopes: MemoryToolScopes, redactor: MemoryRedactor) -> Self {
        Self {
            store,
            scopes,
            redactor,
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

fn validate_belief_field(
    tool_name: &str,
    raw: &str,
    name: &str,
    max_bytes: usize,
) -> Result<String, SdkError> {
    let field = format!("{tool_name} belief.{name}");
    let cleaned = validate_text_field(raw, &field, max_bytes).map_err(SdkError::from)?;
    if canonical_text(&cleaned).is_empty() {
        return Err(SdkError::InvalidArgument(format!(
            "{field} must not be empty"
        )));
    }
    Ok(cleaned)
}

pub(super) fn validate_belief_input(
    tool_name: &str,
    raw_belief: &BeliefInput,
) -> Result<ValidatedBeliefInput, SdkError> {
    let subject = validate_belief_field(
        tool_name,
        &raw_belief.subject,
        "subject",
        MAX_BELIEF_SUBJECT_BYTES,
    )?;
    let predicate = validate_belief_field(
        tool_name,
        &raw_belief.predicate,
        "predicate",
        MAX_BELIEF_PREDICATE_BYTES,
    )?;
    if predicate.contains(':') {
        return Err(SdkError::InvalidArgument(format!(
            "{tool_name} belief.predicate must not contain `:`"
        )));
    }
    let value = validate_belief_field(
        tool_name,
        &raw_belief.value,
        "value",
        MAX_BELIEF_VALUE_BYTES,
    )?;
    let claim_key = format!(
        "{}:{}",
        canonical_text(&subject),
        canonical_text(&predicate)
    );
    Ok(ValidatedBeliefInput {
        subject,
        predicate,
        claim_key,
        value,
        is_correction: raw_belief.is_correction,
    })
}

fn redact_raw_retain_input(
    mut input: MemoryRetainInput,
    redactor: &MemoryRedactor,
) -> MemoryRetainInput {
    input.content = redactor(&input.content);
    input.context = input.context.map(|ctx| redactor(&ctx));
    input.tags = input
        .tags
        .map(|tags| tags.into_iter().map(|tag| redactor(&tag)).collect());
    input.belief = input
        .belief
        .as_ref()
        .map(|belief| redact_belief_input(belief, redactor));
    input
}

fn validate_retain_input(
    input: MemoryRetainInput,
    scopes: &MemoryToolScopes,
) -> Result<ValidatedRetainInput, SdkError> {
    let content = validate_text_field(&input.content, "memory_retain content", MAX_CONTENT_BYTES)
        .map_err(SdkError::from)?;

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
        Some(raw_ctx) if raw_ctx.trim().is_empty() => None,
        Some(raw_ctx) => Some(
            validate_text_field(&raw_ctx, "memory_retain context", MAX_CONTEXT_BYTES)
                .map_err(SdkError::from)?,
        ),
    };

    let target_scope_key = input
        .scope
        .resolve_scope_key(scopes)
        .map_err(SdkError::from)?;

    if input.scope == MemoryScope::Global && input.evidence_path.is_some() {
        return Err(SdkError::InvalidArgument(
            "global memories cannot reference a project-local evidence_path".to_owned(),
        ));
    }
    let evidence_rel_path = match &input.evidence_path {
        Some(raw_evidence) => {
            Some(validate_evidence_path_lexical(raw_evidence).map_err(SdkError::from)?)
        }
        None => None,
    };

    let belief = input
        .belief
        .as_ref()
        .map(|raw_belief| validate_belief_input("memory_retain", raw_belief))
        .transpose()?;

    Ok(ValidatedRetainInput {
        content,
        scope: input.scope,
        target_scope_key,
        importance,
        tags,
        context: source_context,
        evidence_rel_path,
        belief,
    })
}

#[async_trait]
impl Tool for MemoryRetainTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: MEMORY_RETAIN_TOOL_ID.to_owned(),
            description: "Store a durable episodic memory and optional structured belief in `project` (default when a project workspace is active) or `global` scope, with optional `tags`, `context`, and brokered `evidence_path` (project scope only; readable UTF-8 file <= 1 MiB without `..` or absolute paths). Beliefs with verified `evidence_path` record `tool` authority; others record `inferred` authority.".to_owned(),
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
                        "description": "Storage scope (`project` default when a workspace is active; `global` for durable cross-project knowledge)."
                    },
                    "importance": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Importance weight in [0.0, 1.0] (defaults to 0.75)."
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
                        "description": "Optional workspace-relative UTF-8 text file (<= 1 MiB, read via host capability broker, project scope only) supporting this memory or belief."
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
                                "maxLength": MAX_BELIEF_PREDICATE_BYTES,
                                "description": "Predicate label (must not contain `:`)."
                            },
                            "value": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": MAX_BELIEF_VALUE_BYTES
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
        let validated = validate_retain_input(input, &self.scopes)?;
        let mut capabilities = vec![CapabilitySpec::SessionAppend {
            session_scope: None,
        }];
        if let Some(rel_path) = validated.evidence_rel_path {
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
        let input: MemoryRetainInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
                SdkError::InvalidArgument(format!("invalid memory_retain arguments: {error}"))
            })?;
        // Redact raw inputs BEFORE lowercasing/normalization so case-sensitive secret
        // redactors match secrets placed in tags, context, content, or belief fields.
        let redacted_input = redact_raw_retain_input(input, &self.redactor);
        let validated = validate_retain_input(redacted_input, &self.scopes)?;

        ctx.progress
            .emit(
                format!("retaining memory in scope `{}`", validated.scope),
                None,
                None,
            )
            .await?;

        // Read and hash any workspace evidence strictly via `ctx.host_caps.fs_read` BEFORE
        // acquiring the SQLite lock (`CS-19`).
        let evidence = match &validated.evidence_rel_path {
            Some(rel_path) => Some(
                read_and_hash_evidence_via_broker(
                    &ctx.host_caps,
                    &invocation,
                    &ctx.cancel,
                    rel_path,
                )
                .await?,
            ),
            None => None,
        };

        let store = self.store.clone();
        let session_id = invocation.session_id;
        let branch_id = invocation.branch_id;
        let turn_id = invocation.turn_id;

        run_blocking_tool(ctx.cancel, move |cancel| {
            if cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "memory_retain cancelled before transaction".to_owned(),
                ));
            }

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

            let mut ep_input = NewEpisodeInput::new(&validated.target_scope_key, &validated.content);
            ep_input.importance = validated.importance;
            ep_input.placement = PromptRegion::TurnLocalRecall;
            ep_input.metadata = serde_json::Value::Object(meta);

            let recalled_text = assistant_noted_text(&validated.content);

            let mut conn = store.lock().map_err(SdkError::from)?;
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(MnemopiError::from)
                .map_err(SdkError::from)?;

            let episode =
                insert_episode_tx(&tx, ep_input, Some(&recalled_text)).map_err(SdkError::from)?;

            let belief_outcome = if let Some(belief) = &validated.belief {
                let (authority, evidence_digest) = match &evidence {
                    Some(ev) => (BeliefAuthority::Tool, ev.digest.as_hex().to_owned()),
                    None => (BeliefAuthority::Inferred, String::new()),
                };
                let outcome = record_explicit_belief_tx(
                    &tx,
                    &episode.scope_key,
                    &episode.id,
                    episode.created_at_ms,
                    belief,
                    authority,
                    evidence_digest,
                )
                .map_err(SdkError::from)?;
                Some(outcome)
            } else {
                None
            };

            // Extract deterministic structured relations and derived inferred functional beliefs
            // from prose so graph/fact voices, contradiction detection, and `memory_reflect` stay
            // consistent between `memory_retain` and `memory_edit`.
            let extracted: Vec<_> = extract_relations_from_text(&episode.content)
                .into_iter()
                .take(MAX_EXTRACTED_RELATIONS)
                .collect();
            let mut derived_for_beliefs = Vec::with_capacity(extracted.len());
            for rel in &extracted {
                let matches_explicit_slot = validated.belief.as_ref().is_some_and(|belief| {
                    let claim_key = format!("{}:{}", canonical_text(&rel.subject), rel.predicate);
                    is_functional_belief_predicate(&rel.predicate) && claim_key == belief.claim_key
                });
                let matches_explicit_triple = validated.belief.as_ref().is_some_and(|belief| {
                    canonical_text(&belief.subject) == canonical_text(&rel.subject)
                        && canonical_text(&belief.predicate) == canonical_text(&rel.predicate)
                        && canonical_text(&belief.value) == canonical_text(&rel.object)
                });
                if !matches_explicit_triple && !matches_explicit_slot {
                    insert_relation_fact_and_triple_tx(
                        &tx,
                        &episode.scope_key,
                        &episode.id,
                        rel,
                        episode.created_at_ms,
                    )
                    .map_err(SdkError::from)?;
                }
                if !matches_explicit_slot {
                    derived_for_beliefs.push(rel.clone());
                }
            }
            let belief_ctx = BeliefRecordCtx {
                scope_key: &episode.scope_key,
                episode_id: &episode.id,
                content: &episode.content,
                authority: BeliefAuthority::Inferred,
                timestamp_ms: episode.created_at_ms,
            };
            let _ = record_extracted_beliefs_tx(&tx, &belief_ctx, &derived_for_beliefs)
                .map_err(SdkError::from)?;

            if cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "memory_retain cancelled before commit".to_owned(),
                ));
            }
            tx.commit()
                .map_err(MnemopiError::from)
                .map_err(SdkError::from)?;

            let entry_id = EpisodeId::new(episode.id.clone()).map_err(SdkError::from)?;
            let uri = entry_id.memory_uri();
            let mut summary_lines = vec![format!(
                "Stored memory {} ({uri}) in scope `{}` (importance={:.2}).",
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
