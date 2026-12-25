//! Integration tests for `oms-memory-mnemopi` agent-callable `oms_sdk::Tool` wrappers
//! (`memory_recall`, `memory_retain`, `memory_reflect`, `memory_edit`) and the strictly scoped
//! `memory://` internal URI reader.

use std::{
    collections::BTreeMap,
    str::FromStr,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ArtifactDigest, AuthorizationBinding, BlobRef, BranchId, CanonicalMessage,
    CapabilityEpoch, CapabilitySpec, ContentBlock, ContentDigest, ContractSlot,
    ExecutionContextScope, FsConstraints, IdempotencyKey, LeaseEpoch, LogicalCallId, MessageRole,
    ModuleManifest, MountMode, PolicyEpoch, RelativeResourcePath, ResourceHandleId,
    RetentionRecord, RetentionStatus, SchedulingClass, SessionId, SpeculationClass, ToolInvocation,
    ToolOutput, ToolProgressUpdate, TurnId,
};
use oms_memory_mnemopi::{
    BeliefAuthority, EpisodeId, MEMORY_EDIT_TOOL_ID, MEMORY_RECALL_TOOL_ID, MEMORY_REFLECT_TOOL_ID,
    MEMORY_RETAIN_TOOL_ID, MemoryAuditAction, MemoryEditOp, MemoryEditTool, MemoryRecallTool,
    MemoryRedactor, MemoryReflectTool, MemoryRetainTool, MemoryScope, MemoryScopeFilter,
    MemoryToolScopes, MemoryUri, MnemopiError, MnemopiMemorySystem, MnemopiStore, NewEpisodeInput,
    RecallOptions, WorkingMemoryInput, fact_voice, graph_voice, mnemopi_tools, parse_memory_uri,
    reflect as reflect_scope, resolve_memory_uri, scope_key,
};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, HostCapProxy, HostFsListRequest, HostFsListResponse,
    HostFsReadRequest, HostFsReadResponse, MemorySystem, ProgressReporter, ProgressSink, SdkError,
    Tool, ToolExecutionContext,
};

const EVIDENCE_MAX_BYTES: usize = 1024 * 1024;
const AUDIT_TRAIL_CAP: usize = 64;
const URI_MAX_LEN: usize = 2048;
const URI_MAX_LIMIT: usize = 25;
const URI_MAX_OUTPUT_BYTES: usize = 64 * 1024;
const RECALL_MAX_TOP_K: usize = 50;

fn noop_redactor() -> MemoryRedactor {
    Arc::new(ToOwned::to_owned)
}

fn secret_redactor(secret: &'static str) -> MemoryRedactor {
    Arc::new(move |input: &str| input.replace(secret, "[REDACTED:secret]"))
}

fn project_scope(label: &str) -> ExecutionContextScope {
    ExecutionContextScope::Project {
        project_fingerprint: ContentDigest::sha256_of(label.as_bytes()),
        label: Some(label.to_owned()),
    }
}

fn project_scopes(label: &str) -> MemoryToolScopes {
    MemoryToolScopes::from_context_scope(project_scope(label)).expect("valid project scope")
}

#[derive(Default)]
struct RecordingFsHostCapProxy {
    files: BTreeMap<(String, String), Vec<u8>>,
    chunk_limit: Option<usize>,
    recorded_reads: Mutex<Vec<HostFsReadRequest>>,
}

impl RecordingFsHostCapProxy {
    fn new() -> Self {
        Self::default()
    }

    fn with_file(mut self, root_handle: &str, path: &str, bytes: impl Into<Vec<u8>>) -> Self {
        self.files
            .insert((root_handle.to_owned(), path.to_owned()), bytes.into());
        self
    }

    fn with_chunk_limit(mut self, limit: usize) -> Self {
        self.chunk_limit = Some(limit);
        self
    }

    fn reads(&self) -> Vec<HostFsReadRequest> {
        self.recorded_reads
            .lock()
            .expect("lock recorded reads")
            .clone()
    }
}

#[async_trait]
impl HostCapProxy for RecordingFsHostCapProxy {
    async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        self.recorded_reads
            .lock()
            .expect("lock recorded reads")
            .push(req.clone());
        let key = (
            req.root_handle.as_str().to_owned(),
            req.relative_path.as_str().to_owned(),
        );
        let Some(bytes) = self.files.get(&key) else {
            return Err(SdkError::NotFound(format!(
                "file not found: {}:{}",
                key.0, key.1
            )));
        };
        let total_size = u64::try_from(bytes.len()).expect("file len fits in u64");
        let start = usize::try_from(req.offset)
            .unwrap_or(bytes.len())
            .min(bytes.len());
        let req_max = usize::try_from(req.max_bytes).unwrap_or(usize::MAX);
        let cap = self.chunk_limit.map_or(req_max, |limit| req_max.min(limit));
        let end = start.saturating_add(cap).min(bytes.len());
        let chunk = bytes.get(start..end).unwrap_or_default().to_vec();
        let eof = end >= bytes.len();
        Ok(HostFsReadResponse {
            content: chunk,
            eof,
            total_size,
        })
    }

    async fn fs_list(&self, _req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        Err(SdkError::CapabilityDenied(
            "fs_list not permitted in test proxy".to_owned(),
        ))
    }
}

fn fs_read_grant(
    root_handle: &str,
    subpath: Option<&str>,
    max_read_bytes: Option<u64>,
) -> CapabilitySpec {
    CapabilitySpec::FsRead {
        root_handle: ResourceHandleId::new(root_handle).expect("valid root handle"),
        subpath: subpath.map(|path| RelativeResourcePath::parse(path).expect("valid subpath")),
        constraints: FsConstraints {
            max_read_bytes,
            allow_list_dir: false,
            allow_subdirectories: true,
            allowed_extensions: Vec::new(),
        },
    }
}

fn make_invocation(tool_id: &str, arguments_json: serde_json::Value) -> ToolInvocation {
    ToolInvocation {
        logical_call_id: LogicalCallId::new(7),
        tool_id: tool_id.to_owned(),
        arguments_json,
        session_id: SessionId::new(42),
        branch_id: BranchId::new(3),
        turn_id: TurnId::new(9),
        binding: None,
        granted_capabilities: Vec::new(),
    }
}

fn make_invocation_with_fs_grant(
    tool_id: &str,
    arguments_json: serde_json::Value,
    root_handle: &str,
) -> ToolInvocation {
    let mut inv = make_invocation(tool_id, arguments_json);
    inv.granted_capabilities
        .push(fs_read_grant(root_handle, None, Some(1024 * 1024)));
    inv
}

fn make_ctx(cancel: CancelSignal) -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps: Arc::new(DenyAllHostCapProxy::new("unit test proxy")),
        progress: ProgressReporter::noop(LogicalCallId::new(7)),
        cancel,
        earlier_settled: oms_sdk::EarlierSettled::default(),
    }
}

fn make_ctx_with_proxy(proxy: Arc<dyn HostCapProxy>, cancel: CancelSignal) -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps: proxy,
        progress: ProgressReporter::noop(LogicalCallId::new(7)),
        cancel,
        earlier_settled: oms_sdk::EarlierSettled::default(),
    }
}

fn first_text(output: &ToolOutput) -> &str {
    output
        .content_blocks
        .first()
        .and_then(|block| match block {
            ContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .expect("tool output must contain a text content block")
}

#[tokio::test]
async fn mnemopi_tools_returns_all_four_tools_with_valid_descriptors_and_capabilities() {
    let mem = MnemopiMemorySystem::open_in_memory().expect("open in-memory mnemopi");
    let scopes = project_scopes("descriptor-check");

    let tools = mem.tools(scopes.clone(), noop_redactor());
    assert_eq!(tools.len(), 4);

    let tool_ids: Vec<String> = tools.iter().map(|tool| tool.descriptor().tool_id).collect();
    assert_eq!(
        tool_ids,
        vec![
            MEMORY_RECALL_TOOL_ID,
            MEMORY_RETAIN_TOOL_ID,
            MEMORY_REFLECT_TOOL_ID,
            MEMORY_EDIT_TOOL_ID,
        ]
    );

    let helper_tools = mnemopi_tools(mem.store().clone(), scopes.clone(), noop_redactor());
    assert_eq!(helper_tools.len(), 4);

    for tool in &tools {
        let desc = tool.descriptor();
        assert_ne!(desc.description.trim(), "");
        assert_eq!(desc.mount_mode, MountMode::TopLevel);
        assert_eq!(desc.speculation_class, SpeculationClass::None);
        assert_eq!(desc.input_schema_json["type"], "object");
        assert_eq!(desc.input_schema_json["additionalProperties"], false);
        assert!(desc.input_schema_json["properties"].is_object());
        assert!(desc.input_schema_json["required"].is_array());
        assert!(
            !desc.required_capabilities.is_empty(),
            "tool `{}` must declare explicit capabilities",
            desc.tool_id
        );
        let footprint = desc
            .conflict_footprint
            .as_ref()
            .expect("memory tools declare conflict footprint");
        let mentions_store = footprint
            .read_resources
            .iter()
            .chain(footprint.write_resources.iter())
            .any(|handle| handle.as_str() == "mnemopi-memory");
        assert!(mentions_store);
    }

    let recall_desc = tools[0].descriptor();
    assert_eq!(recall_desc.scheduling_class, SchedulingClass::Read);
    assert_eq!(recall_desc.approval_severity, ApprovalSeverity::Low);
    assert_eq!(
        recall_desc.required_capabilities,
        vec![CapabilitySpec::SessionRead {
            session_scope: None
        }]
    );
    assert_eq!(
        recall_desc.input_schema_json["properties"]["top_k"]["maximum"],
        RECALL_MAX_TOP_K
    );
    assert!(recall_desc.input_schema_json["properties"]["min_importance"].is_object());
    assert!(recall_desc.input_schema_json["properties"]["min_salience"].is_null());

    let retain_desc = tools[1].descriptor();
    assert_eq!(retain_desc.scheduling_class, SchedulingClass::Write);
    assert_eq!(retain_desc.approval_severity, ApprovalSeverity::Medium);
    assert!(retain_desc.required_capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::SessionAppend {
            session_scope: None
        }
    )));
    assert!(retain_desc.required_capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::FsRead { root_handle, .. }
            if root_handle.as_str() == "workspace-root"
    )));
    // `authority` is NOT exposed in the model-facing schema.
    assert!(
        retain_desc.input_schema_json["properties"]["belief"]["properties"]["authority"].is_null()
    );

    // Least-privilege invocation capabilities on memory_retain:
    let no_ev_args = serde_json::json!({ "content": "Cargo tests run via nextest." });
    let no_ev_caps = tools[1]
        .invocation_capabilities(&no_ev_args)
        .expect("invocation caps without evidence_path");
    assert_eq!(
        no_ev_caps,
        vec![CapabilitySpec::SessionAppend {
            session_scope: None
        }]
    );
    let no_ev_fp = tools[1]
        .invocation_footprint(&no_ev_args)
        .expect("footprint without evidence_path");
    assert_eq!(no_ev_fp.read_resources, [] as [ResourceHandleId; 0]);

    let with_ev_args = serde_json::json!({
        "content": "Cargo tests run via nextest.",
        "evidence_path": "docs/testing.md"
    });
    let with_ev_caps = tools[1]
        .invocation_capabilities(&with_ev_args)
        .expect("invocation caps with evidence_path");
    assert_eq!(with_ev_caps.len(), 2);
    assert!(matches!(
        &with_ev_caps[1],
        CapabilitySpec::FsRead {
            root_handle,
            subpath: Some(subpath),
            ..
        } if root_handle.as_str() == "workspace-root" && subpath.as_str() == "docs/testing.md"
    ));

    // Pre-admission lexical rejection in invocation_capabilities.
    for bad_args in [
        serde_json::json!({ "content": "Escape attempt", "evidence_path": "../etc/passwd" }),
        serde_json::json!({
            "content": "Global with project evidence",
            "scope": "global",
            "evidence_path": "docs/testing.md"
        }),
    ] {
        assert!(matches!(
            tools[1].invocation_capabilities(&bad_args),
            Err(SdkError::InvalidArgument(_))
        ));
    }

    let edit_desc = tools[3].descriptor();
    assert_eq!(
        edit_desc.input_schema_json["properties"]["op"]["enum"],
        serde_json::json!(["update", "forget", "invalidate"])
    );

    // Unknown arguments rejected across tools.
    let unknown_arg_err = tools[0]
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({ "query": "rust", "unknown_field": true }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await;
    assert!(matches!(unknown_arg_err, Err(SdkError::InvalidArgument(_))));
}

#[test]
fn module_manifest_declares_memory_and_tool_interfaces_with_required_capabilities() {
    let manifest_text = include_str!("../oms-module.toml");
    let manifest =
        ModuleManifest::from_toml_str(manifest_text).expect("oms-module.toml must parse");
    assert!(
        manifest
            .interfaces
            .iter()
            .any(|iface| iface.slot == ContractSlot::Memory),
        "manifest must declare memory slot"
    );
    let tool_iface = manifest
        .interfaces
        .iter()
        .find(|iface| iface.slot == ContractSlot::Tool)
        .expect("manifest must declare tool slot");

    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("manifest-cap-check");
    let tools = mnemopi_tools(store, scopes, noop_redactor());
    assert_eq!(tools.len(), 4);

    for tool in &tools {
        let desc = tool.descriptor();
        for required in &desc.required_capabilities {
            assert!(
                tool_iface.capabilities.contains(required),
                "tool `{}` requires capability `{required:?}` missing from oms-module.toml tool interface",
                desc.tool_id
            );
        }
    }
}

#[tokio::test]
async fn memory_retain_reads_evidence_strictly_through_host_cap_proxy_with_granted_handle_and_epochs()
 {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("brokered-evidence");
    let retain = MemoryRetainTool::new(store.clone(), scopes.clone(), noop_redactor());

    // 1. Empty `granted_capabilities` + `DenyAllHostCapProxy` MUST fail closed with CapabilityDenied.
    let no_grant_err = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Broker required for evidence",
                    "scope": "project",
                    "evidence_path": "docs/architecture.md"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await;
    assert!(
        matches!(no_grant_err, Err(SdkError::CapabilityDenied(_))),
        "missing FsRead grant must fail closed with CapabilityDenied, got {no_grant_err:?}"
    );

    // 2. Populated `granted_capabilities` + `DenyAllHostCapProxy` MUST still fail closed via proxy.
    let deny_proxy_err = retain
        .execute(
            make_invocation_with_fs_grant(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Deny proxy blocks evidence",
                    "scope": "project",
                    "evidence_path": "docs/architecture.md"
                }),
                "workspace",
            ),
            make_ctx(CancelSignal::never()),
        )
        .await;
    assert!(
        matches!(deny_proxy_err, Err(SdkError::CapabilityDenied(_))),
        "DenyAllHostCapProxy must deny fs_read, got {deny_proxy_err:?}"
    );

    // 3. Granted custom root handle + fencing epochs are forwarded verbatim to `host_caps.fs_read`,
    //    and chunked multi-call reads reconstruct exact SHA-256 digest (also works on `src/secret.rs`!).
    let evidence_bytes = b"# Auth Handler\nUses brokered tokens and cargo test --all-features.\n";
    let proxy = Arc::new(
        RecordingFsHostCapProxy::new()
            .with_file("custom-ws", "src/secret.rs", evidence_bytes.to_vec())
            .with_chunk_limit(16),
    );

    let mut inv = make_invocation_with_fs_grant(
        MEMORY_RETAIN_TOOL_ID,
        serde_json::json!({
            "content": "Auth handler delegates token injection to broker.",
            "scope": "project",
            "tags": ["Build", "CI", "build"],
            "context": "Verified in src/secret.rs",
            "evidence_path": "src/secret.rs",
            "belief": {
                "subject": "auth_handler",
                "predicate": "token_mode",
                "value": "brokered"
            }
        }),
        "custom-ws",
    );
    inv.binding = Some(AuthorizationBinding {
        module_digest: ArtifactDigest::sha256_of(b"oms/memory-mnemopi:0.1.0"),
        tool_id: MEMORY_RETAIN_TOOL_ID.to_owned(),
        finalized_op_digest: ContentDigest::sha256_of(b"approved"),
        resolved_resource_ids: vec![ResourceHandleId::new("custom-ws").expect("handle")],
        logical_call_id: LogicalCallId::new(7),
        session_id: SessionId::new(42),
        branch_id: BranchId::new(3),
        lease_epoch: LeaseEpoch::new(11),
        policy_epoch: PolicyEpoch::new(22),
        capability_epoch: CapabilityEpoch::new(33),
    });

    let out = retain
        .execute(
            inv,
            make_ctx_with_proxy(
                Arc::clone(&proxy) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .expect("retain via brokered fs_read");

    let recorded = proxy.reads();
    assert!(
        recorded.len() > 1,
        "chunked proxy should perform multiple fs_read calls"
    );
    for read in &recorded {
        assert_eq!(read.root_handle.as_str(), "custom-ws");
        assert_eq!(read.relative_path.as_str(), "src/secret.rs");
        assert_eq!(read.lease_epoch, LeaseEpoch::new(11));
        assert_eq!(read.policy_epoch, PolicyEpoch::new(22));
        assert_eq!(read.capability_epoch, CapabilityEpoch::new(33));
    }

    let expected_digest = ContentDigest::sha256_of(evidence_bytes);
    assert_eq!(
        out.details_json["evidence"]["relative_path"],
        "src/secret.rs"
    );
    assert_eq!(
        out.details_json["evidence"]["digest"],
        expected_digest.as_hex()
    );
    assert_eq!(
        out.details_json["evidence"]["byte_size"],
        evidence_bytes.len()
    );
    assert_eq!(out.details_json["tags"], serde_json::json!(["build", "ci"]));
    assert_eq!(
        out.details_json["belief"]["belief"]["authority"],
        serde_json::json!(BeliefAuthority::Tool)
    );
    assert_eq!(
        out.details_json["belief"]["belief"]["evidence_digest"],
        expected_digest.as_hex()
    );

    // Contribution blob carries assistant provenance framing (never bare text).
    let ep_id = out.details_json["id"].as_str().expect("id");
    let episode = store
        .get_episode(ep_id)
        .expect("get episode")
        .expect("episode exists");
    let blob = store
        .load_contribution_bytes(&episode.blob_ref)
        .expect("load contribution blob");
    assert_eq!(
        String::from_utf8(blob).expect("utf8 blob"),
        "The assistant noted in an earlier session:\nAuth handler delegates token injection to broker."
    );
}

#[tokio::test]
async fn memory_retain_rejects_traversal_oversized_binary_and_private_key_evidence() {
    let oversized = vec![b'a'; EVIDENCE_MAX_BYTES + 1];
    let proxy = Arc::new(
        RecordingFsHostCapProxy::new()
            .with_file("ws", "binary.dat", vec![0_u8, 159, 146, 150])
            .with_file("ws", "huge.txt", oversized)
            .with_file(
                "ws",
                "rsa_key.txt",
                b"-----BEGIN RSA PRIVATE KEY-----\nabc\n".to_vec(),
            )
            .with_file(
                "ws",
                "pgp_key.asc",
                b"-----BEGIN PGP PRIVATE KEY BLOCK-----\nVersion: GnuPG\n".to_vec(),
            )
            .with_file(
                "ws",
                "age_key.txt",
                b"AGE-SECRET-KEY-1QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ\n"
                    .to_vec(),
            )
            .with_file(
                "ws",
                "putty.ppk",
                b"PuTTY-User-Key-File-3: ssh-ed25519\n".to_vec(),
            ),
    );

    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("evidence-reject");
    let retain = MemoryRetainTool::new(store.clone(), scopes.clone(), noop_redactor());

    let rejected_cases = [
        ("project", "../outside.txt"),
        ("project", "subdir/../../outside.txt"),
        ("project", "/etc/passwd"),
        ("project", "~/notes.txt"),
        ("project", "subdir\\notes.txt"),
        ("project", "binary.dat"),
        ("project", "huge.txt"),
        ("project", "rsa_key.txt"),
        ("project", "pgp_key.asc"),
        ("project", "age_key.txt"),
        ("project", "putty.ppk"),
        ("global", "notes.txt"),
    ];

    for (target_scope, bad_path) in rejected_cases {
        let result = retain
            .execute(
                make_invocation_with_fs_grant(
                    MEMORY_RETAIN_TOOL_ID,
                    serde_json::json!({
                        "content": "Should never be persisted",
                        "scope": target_scope,
                        "evidence_path": bad_path
                    }),
                    "ws",
                ),
                make_ctx_with_proxy(
                    Arc::clone(&proxy) as Arc<dyn HostCapProxy>,
                    CancelSignal::never(),
                ),
            )
            .await;
        assert!(
            matches!(result, Err(SdkError::InvalidArgument(_))),
            "expected InvalidArgument for scope={target_scope} evidence_path=`{bad_path}`, got {result:?}"
        );
    }

    // Missing file via broker returns NotFound and persists 0 rows.
    let missing_err = retain
        .execute(
            make_invocation_with_fs_grant(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Missing file must fail",
                    "scope": "project",
                    "evidence_path": "missing.txt"
                }),
                "ws",
            ),
            make_ctx_with_proxy(proxy, CancelSignal::never()),
        )
        .await;
    assert!(matches!(missing_err, Err(SdkError::NotFound(_))));

    assert_eq!(
        store
            .scope_counts(scopes.project_scope().expect("project"))
            .expect("scope counts")
            .episodic_memory,
        0
    );
}

#[tokio::test]
async fn memory_retain_rejects_authority_input_and_derives_inferred_or_tool_with_real_evidence_only()
 {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("belief-authority");
    let retain = MemoryRetainTool::new(store.clone(), scopes.clone(), noop_redactor());

    // 1. Any caller-supplied `authority` field is rejected fail-closed.
    for attempted in ["user", "tool", "inferred"] {
        let err = retain
            .execute(
                make_invocation(
                    MEMORY_RETAIN_TOOL_ID,
                    serde_json::json!({
                        "content": "Model tries to forge belief authority",
                        "scope": "project",
                        "belief": {
                            "subject": "deploy",
                            "predicate": "region",
                            "value": "us-east-1",
                            "authority": attempted
                        }
                    }),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await;
        assert!(
            matches!(err, Err(SdkError::InvalidArgument(_))),
            "belief.authority=`{attempted}` must be rejected, got {err:?}"
        );
    }

    // 2. Colon in `predicate` is rejected so `subject:predicate` claim keys cannot collide.
    let colon_err = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Colliding claim key attempt",
                    "scope": "project",
                    "belief": {
                        "subject": "svc",
                        "predicate": "auth:port",
                        "value": "8080"
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await;
    assert!(
        matches!(colon_err, Err(SdkError::InvalidArgument(_))),
        "colon in belief.predicate must be rejected, got {colon_err:?}"
    );

    // 3. Without `evidence_path`: authority = Inferred, evidence_digest = "", confidence = 0.25.
    let inferred = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Build probably runs on nightly",
                    "scope": "project",
                    "belief": {
                        "subject": "build",
                        "predicate": "toolchain",
                        "value": "nightly"
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain inferred belief");
    let inferred_belief = &inferred.details_json["belief"]["belief"];
    assert_eq!(
        inferred_belief["authority"],
        serde_json::json!(BeliefAuthority::Inferred)
    );
    assert_eq!(inferred_belief["evidence_digest"], "");
    let inferred_conf = inferred_belief["confidence"].as_f64().expect("confidence");
    assert!(
        (inferred_conf - 0.25).abs() < 1e-9,
        "expected Inferred initial confidence 0.25, got {inferred_conf}"
    );

    // 4. With broker-verified `evidence_path`: authority = Tool, real SHA-256 digest, confidence = 0.45.
    let proxy = Arc::new(RecordingFsHostCapProxy::new().with_file(
        "ws",
        "rust-toolchain.toml",
        b"[toolchain]\nchannel = \"1.100.1\"\n".to_vec(),
    ));
    let evidenced = retain
        .execute(
            make_invocation_with_fs_grant(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Rust toolchain pinned to 1.100.1",
                    "scope": "project",
                    "evidence_path": "rust-toolchain.toml",
                    "belief": {
                        "subject": "build",
                        "predicate": "version",
                        "value": "1.100.1"
                    }
                }),
                "ws",
            ),
            make_ctx_with_proxy(proxy, CancelSignal::never()),
        )
        .await
        .expect("retain tool-evidenced belief");
    let evidenced_belief = &evidenced.details_json["belief"]["belief"];
    assert_eq!(
        evidenced_belief["authority"],
        serde_json::json!(BeliefAuthority::Tool)
    );
    assert_eq!(
        evidenced_belief["evidence_digest"],
        ContentDigest::sha256_of(b"[toolchain]\nchannel = \"1.100.1\"\n").as_hex()
    );
    let evidenced_conf = evidenced_belief["confidence"].as_f64().expect("confidence");
    assert!(
        (evidenced_conf - 0.45).abs() < 1e-9,
        "expected Tool-with-evidence confidence 0.45, got {evidenced_conf}"
    );
}

#[tokio::test]
async fn memory_retain_and_memory_edit_redact_registered_secrets_before_sqlite_persistence() {
    // Mixed-case secret verifies tags are redacted BEFORE lowercasing so case-sensitive
    // runtime secret redactors still catch secrets placed in tags.
    let secret = "sk-Live-AbC123xYz";
    let lowered_secret = secret.to_ascii_lowercase();
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("redaction");
    let tools = mnemopi_tools(store.clone(), scopes.clone(), secret_redactor(secret));
    let retain = &tools[1];
    let edit = &tools[3];

    let retained = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": format!("API key {secret} configures gateway auth"),
                    "scope": "project",
                    "context": format!("Copied from header {secret}"),
                    "tags": [secret, format!("tag-{secret}"), "auth"],
                    "belief": {
                        "subject": format!("svc-{secret}"),
                        "predicate": "token",
                        "value": format!("bearer-{secret}")
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain with secret redaction");
    let entry_id = retained.details_json["id"]
        .as_str()
        .expect("entry id")
        .to_owned();

    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "update",
                "id": entry_id,
                "content": format!("Rotated credential {secret} for gateway"),
                "reason": format!("Replaced leaked {secret}"),
                "belief": {
                    "subject": format!("svc-{secret}"),
                    "predicate": "rotated",
                    "value": format!("new-{secret}")
                }
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("edit update with secret redaction");

    // Verify ZERO occurrences of raw OR lowercased secret across every SQLite table.
    let conn = store.lock().expect("lock store");
    let tables = [
        ("episodic_memory", "content || metadata_json"),
        ("fts_episodes", "content"),
        ("facts", "subject || predicate || object"),
        ("triples", "subject || predicate || object"),
        ("belief_ledger", "claim_key || stance"),
        ("contribution_blobs", "CAST(bytes AS TEXT)"),
    ];
    for needle in [secret, lowered_secret.as_str()] {
        for (table, expr) in tables {
            let sql = format!("SELECT COUNT(*) FROM {table} WHERE instr({expr}, ?1) > 0");
            let leaked: i64 = conn
                .query_row(&sql, rusqlite::params![needle], |row| row.get(0))
                .expect("query raw sqlite table");
            assert_eq!(
                leaked, 0,
                "secret `{needle}` leaked into SQLite table `{table}`"
            );
        }
    }

    let (stored_content, stored_metadata): (String, String) = conn
        .query_row(
            "SELECT content, metadata_json FROM episodic_memory WHERE id = ?1",
            rusqlite::params![entry_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .expect("select updated content");
    assert!(stored_content.contains("[REDACTED:secret]"));
    assert!(
        stored_metadata.contains("[redacted:secret]"),
        "lowercased redacted placeholder expected in metadata tags: {stored_metadata}"
    );
}

#[tokio::test]
async fn memory_tools_and_uri_fail_closed_for_project_scope_when_no_project_workspace_is_active() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = MemoryToolScopes::from_context_scope(ExecutionContextScope::UserGlobal)
        .expect("UserGlobal scope must succeed");
    assert!(!scopes.has_project());
    assert!(matches!(
        MemoryToolScopes::from_context_scope(ExecutionContextScope::Session {
            session_id: SessionId::new(9),
            branch_id: BranchId::new(1),
        }),
        Err(MnemopiError::InvalidArgument(_))
    ));
    assert!(matches!(
        MemoryToolScopes::from_context_scope(ExecutionContextScope::Profile {
            profile_id: "ops".to_owned(),
        }),
        Err(MnemopiError::InvalidArgument(_))
    ));

    let tools = mnemopi_tools(store.clone(), scopes.clone(), noop_redactor());
    let recall = &tools[0];
    let retain = &tools[1];
    let reflect = &tools[2];

    // Default scope (`project`) and explicit `scope: "project"` fail closed without writing to user_global.
    for args in [
        serde_json::json!({ "content": "Must not leak into user_global" }),
        serde_json::json!({ "content": "Explicit project without workspace", "scope": "project" }),
        serde_json::json!({
            "content": "Project with evidence without workspace",
            "scope": "project",
            "evidence_path": "README.md"
        }),
    ] {
        assert!(matches!(
            retain.invocation_capabilities(&args),
            Err(SdkError::InvalidArgument(_))
        ));
        let err = retain
            .execute(
                make_invocation(MEMORY_RETAIN_TOOL_ID, args),
                make_ctx(CancelSignal::never()),
            )
            .await;
        assert!(
            matches!(err, Err(SdkError::InvalidArgument(_))),
            "project retain without active project must fail closed, got {err:?}"
        );
    }
    assert_eq!(
        store
            .scope_counts(&ExecutionContextScope::UserGlobal)
            .expect("global counts")
            .episodic_memory,
        0
    );

    // Explicit `scope: "global"` (without evidence_path) works.
    let global_retained = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Global shortcut preference for terminal multiplexer",
                    "scope": "global"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("global retain works without active project");
    let global_id = global_retained.details_json["id"]
        .as_str()
        .expect("global id")
        .to_owned();

    // `scope: "project"` fails closed on recall, reflect, and memory://scope/project/recent.
    assert!(matches!(
        recall
            .execute(
                make_invocation(
                    MEMORY_RECALL_TOOL_ID,
                    serde_json::json!({ "query": "multiplexer", "scope": "project" }),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await,
        Err(SdkError::InvalidArgument(_))
    ));
    assert!(matches!(
        reflect
            .execute(
                make_invocation(
                    MEMORY_REFLECT_TOOL_ID,
                    serde_json::json!({ "query": "multiplexer", "scope": "project" }),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await,
        Err(SdkError::InvalidArgument(_))
    ));
    assert!(matches!(
        resolve_memory_uri(&store, &scopes, "memory://scope/project/recent"),
        Err(MnemopiError::InvalidArgument(_))
    ));

    // `scope: "both"` cleanly queries `user_global`.
    let both = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({ "query": "multiplexer", "scope": "both" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("both queries user_global");
    assert_eq!(both.details_json["hits"][0]["id"], global_id);
}

#[tokio::test]
async fn memory_recall_filters_tags_importance_and_age_before_near_duplicate_and_top_k_selection() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("pre-selection-filters");
    let skey = scope_key(scopes.project_scope().expect("project"));
    let now_ms = oms_memory_mnemopi::db::now_unix_ms();
    let one_day_ms: u64 = 86_400_000;

    // Reproduction 1: Two memories with IDENTICAL text where only the second has tag `ci`.
    let mut dup_untagged = NewEpisodeInput::new(&skey, "Quartz pipeline validates rustfmt checks");
    dup_untagged.id = Some("ep_dup_01_untagged".to_owned());
    dup_untagged.importance = 0.9;
    dup_untagged.created_at_ms = Some(now_ms);
    store
        .insert_episode(dup_untagged)
        .expect("insert untagged dup");

    let mut dup_tagged = NewEpisodeInput::new(&skey, "Quartz pipeline validates rustfmt checks");
    dup_tagged.id = Some("ep_dup_02_tagged".to_owned());
    dup_tagged.importance = 0.8;
    dup_tagged.created_at_ms = Some(now_ms.saturating_sub(1_000));
    dup_tagged.metadata = serde_json::json!({ "tags": ["ci"] });
    store.insert_episode(dup_tagged).expect("insert tagged dup");

    // Reproduction 2: 65 untagged higher-scoring memories matching the query + 1 tagged memory.
    for idx in 0_u32..65 {
        let mut filler = NewEpisodeInput::new(
            &skey,
            format!("Cobalt deployment checklist item {idx} cobalt deployment checklist"),
        );
        filler.id = Some(format!("ep_filler_{idx:03}"));
        filler.importance = 0.95;
        filler.created_at_ms = Some(now_ms.saturating_sub(u64::from(idx)));
        store.insert_episode(filler).expect("insert filler");
    }
    let mut rare_tagged =
        NewEpisodeInput::new(&skey, "Cobalt deployment note for release verification");
    rare_tagged.id = Some("ep_rare_tagged".to_owned());
    rare_tagged.importance = 0.4;
    rare_tagged.created_at_ms = Some(now_ms.saturating_sub(20 * one_day_ms));
    rare_tagged.metadata = serde_json::json!({ "tags": ["release"] });
    store
        .insert_episode(rare_tagged)
        .expect("insert rare tagged");

    let recall = MemoryRecallTool::new(store, scopes);

    // Near-duplicate untagged entry MUST NOT hide the tagged twin!
    let ci_res = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({
                    "query": "Quartz pipeline validates rustfmt checks",
                    "scope": "project",
                    "tags": ["ci"]
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall tagged near-duplicate");
    let ci_ids: Vec<&str> = ci_res.details_json["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|item| item["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ci_ids, vec!["ep_dup_02_tagged"]);

    // 65 untagged entries MUST NOT push out the 1 tagged entry before VOICE_MAX_RESULTS!
    let rare_res = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({
                    "query": "Cobalt deployment",
                    "scope": "project",
                    "tags": ["release"]
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall rare tagged past 65 untagged");
    let rare_ids: Vec<&str> = rare_res.details_json["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|item| item["id"].as_str().expect("id"))
        .collect();
    assert_eq!(rare_ids, vec!["ep_rare_tagged"]);
}

#[tokio::test]
async fn memory_recall_and_uri_search_return_empty_when_only_temporal_or_vector_voice_fires() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("no-ungrounded-noise");
    let skey = scope_key(scopes.project_scope().expect("project"));

    for idx in 1_u32..=30 {
        let mut ep = NewEpisodeInput::new(&skey, format!("service{idx} uses library{idx}"));
        ep.id = Some(format!("ep_svc_{idx}"));
        store.insert_episode(ep).expect("insert service ep");
    }

    let recall = MemoryRecallTool::new(store.clone(), scopes.clone());
    let unrelated = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({
                    "query": "banana bread recipe",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("unrelated recall");
    assert_eq!(unrelated.details_json["count"], 0);
    assert_eq!(first_text(&unrelated), "No relevant memories found.");

    let uri_unrelated = resolve_memory_uri(
        &store,
        &scopes,
        "memory://search?q=banana+bread+recipe&scope=project",
    )
    .expect("unrelated uri search");
    assert_eq!(
        uri_unrelated.entries,
        [] as [oms_memory_mnemopi::MemoryUriEntry; 0]
    );
}

#[tokio::test]
async fn updating_consolidated_memory_detaches_old_beliefs_and_prevents_false_contradiction() {
    for via_tool in [true, false] {
        let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
        let scope = project_scope(if via_tool {
            "update-belief-tool"
        } else {
            "update-belief-lib"
        });
        let scopes = MemoryToolScopes::from_context_scope(scope.clone()).expect("project scope");
        let skey = scope_key(&scope);

        // 1. Consolidate initial claim: "deploy_target is eu-west-1".
        mem.retain_working(WorkingMemoryInput::new(
            &skey,
            "sess-1",
            "deploy_target is eu-west-1",
        ))
        .expect("retain working 1");
        let report1 = mem.consolidate(&scope).expect("consolidate 1");
        let ep1_id = report1.promoted_episode_ids[0].clone();

        // 2. Update episode to "deploy_target is ap-south-1".
        let tools = mem.tools(scopes.clone(), noop_redactor());
        let recall = &tools[0];
        let reflect = &tools[2];
        let edit = &tools[3];

        if via_tool {
            edit.execute(
                make_invocation(
                    MEMORY_EDIT_TOOL_ID,
                    serde_json::json!({
                        "op": "update",
                        "id": ep1_id,
                        "content": "deploy_target is ap-south-1",
                        "reason": "Region migrated to Mumbai"
                    }),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await
            .expect("memory_edit update consolidated episode");
        } else {
            mem.edit_memory(MemoryEditOp::Update {
                episode_id: ep1_id.clone(),
                new_content: "deploy_target is ap-south-1".to_owned(),
                new_embedding: None,
            })
            .expect("edit_memory update consolidated episode");
        }

        // Verify authority immediately after update: `memory_edit` MUST record `Inferred`
        // even when editing a user-consolidated episode; `edit_memory` records `User`.
        let post_edit_beliefs = mem.list_beliefs(&skey).expect("list beliefs after edit");
        assert_eq!(post_edit_beliefs.len(), 1);
        assert_eq!(post_edit_beliefs[0].stance, "ap-south-1");
        assert_eq!(
            post_edit_beliefs[0].authority,
            if via_tool {
                BeliefAuthority::Inferred
            } else {
                BeliefAuthority::User
            }
        );

        // 3. `memory_reflect` MUST show ONLY `ap-south-1`, NEVER stale `eu-west-1`!
        let reflected = reflect
            .execute(
                make_invocation(
                    MEMORY_REFLECT_TOOL_ID,
                    serde_json::json!({ "query": "deploy_target", "scope": "project" }),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await
            .expect("reflect after update");
        let reflected_text = first_text(&reflected);
        assert!(
            reflected_text.contains("ap-south-1"),
            "reflect must include updated stance ap-south-1: {reflected_text}"
        );
        assert!(
            !reflected_text.contains("eu-west-1"),
            "reflect must NOT retain stale eu-west-1 belief: {reflected_text}"
        );

        // 4. Consolidate a second memory that ALSO states "deploy_target is ap-south-1".
        mem.retain_working(WorkingMemoryInput::new(
            &skey,
            "sess-2",
            "deploy_target is ap-south-1",
        ))
        .expect("retain working 2");
        let report2 = mem.consolidate(&scope).expect("consolidate 2");
        assert_eq!(
            report2.contradictions_detected, 0,
            "matching consolidated memory must confirm, not contradict, updated episode"
        );

        // 5. `ep1_id` remains active and recallable (NOT marked contradicted!).
        let recalled = recall
            .execute(
                make_invocation(
                    MEMORY_RECALL_TOOL_ID,
                    serde_json::json!({
                        "query": "deploy_target ap-south-1",
                        "scope": "project"
                    }),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await
            .expect("recall after confirming consolidation");
        let recalled_ids: Vec<&str> = recalled.details_json["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .map(|item| item["id"].as_str().expect("id"))
            .collect();
        assert!(
            !recalled_ids.is_empty(),
            "updated episode must remain recallable after confirming consolidation"
        );
        let beliefs = mem.list_beliefs(&skey).expect("list beliefs");
        assert_eq!(beliefs.len(), 1);
        assert_eq!(beliefs[0].stance, "ap-south-1");
        assert_eq!(beliefs[0].status, oms_memory_mnemopi::BeliefStatus::Active);
    }
}

#[tokio::test]
async fn project_and_global_scopes_stay_isolated_across_recall_reflect_and_edit() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes_alpha = project_scopes("project-alpha");
    let scopes_beta = project_scopes("project-beta");

    let retain_alpha = MemoryRetainTool::new(store.clone(), scopes_alpha.clone(), noop_redactor());
    let retain_beta = MemoryRetainTool::new(store.clone(), scopes_beta, noop_redactor());
    let recall_alpha = MemoryRecallTool::new(store.clone(), scopes_alpha.clone());
    let reflect_alpha = MemoryReflectTool::new(store.clone(), scopes_alpha.clone());
    let edit_alpha = MemoryEditTool::new(store.clone(), scopes_alpha, noop_redactor());

    let ep_alpha = retain_alpha
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Alpha cluster uses Zephyr scheduler for telemetry",
                    "scope": "project",
                    "belief": {
                        "subject": "alpha_scheduler",
                        "predicate": "engine",
                        "value": "Zephyr"
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain alpha");
    let alpha_id = ep_alpha.details_json["id"].as_str().unwrap().to_owned();

    let ep_beta = retain_beta
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Beta cluster uses Zephyr scheduler with secret beta token",
                    "scope": "project",
                    "belief": {
                        "subject": "beta_scheduler",
                        "predicate": "engine",
                        "value": "BetaZephyr"
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain beta");
    let beta_id = ep_beta.details_json["id"].as_str().unwrap().to_owned();

    let ep_global = retain_alpha
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Global engineering guideline for Zephyr scheduler telemetry",
                    "scope": "global",
                    "belief": {
                        "subject": "global_guideline",
                        "predicate": "scheduler",
                        "value": "Zephyr"
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain global");
    let global_id = ep_global.details_json["id"].as_str().unwrap().to_owned();

    let project_hits = recall_alpha
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({ "query": "Zephyr scheduler", "scope": "project" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall project");
    let proj_ids: Vec<&str> = project_hits.details_json["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert_eq!(proj_ids, vec![alpha_id.as_str()]);

    let global_hits = recall_alpha
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({ "query": "Zephyr scheduler", "scope": "global" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall global");
    let glob_ids: Vec<&str> = global_hits.details_json["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert_eq!(glob_ids, vec![global_id.as_str()]);

    let both_hits = recall_alpha
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({ "query": "Zephyr scheduler", "scope": "both" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall both");
    let both_ids: Vec<&str> = both_hits.details_json["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert!(both_ids.contains(&alpha_id.as_str()));
    assert!(both_ids.contains(&global_id.as_str()));
    assert!(!both_ids.contains(&beta_id.as_str()));

    let reflect_out = reflect_alpha
        .execute(
            make_invocation(
                MEMORY_REFLECT_TOOL_ID,
                serde_json::json!({ "query": "Zephyr scheduler", "scope": "both" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("reflect alpha");
    let reflect_text = first_text(&reflect_out);
    assert!(reflect_text.contains("alpha_scheduler"));
    assert!(reflect_text.contains("global_guideline"));
    assert!(!reflect_text.contains("beta_scheduler"));
    assert!(!reflect_text.contains("BetaZephyr"));

    for op_payload in [
        serde_json::json!({ "op": "update", "id": beta_id, "content": "hijacked" }),
        serde_json::json!({ "op": "forget", "id": beta_id }),
        serde_json::json!({ "op": "invalidate", "id": beta_id, "reason": "hijacked" }),
    ] {
        let err = edit_alpha
            .execute(
                make_invocation(MEMORY_EDIT_TOOL_ID, op_payload),
                make_ctx(CancelSignal::never()),
            )
            .await;
        assert!(
            matches!(err, Err(SdkError::NotFound(_))),
            "cross-project edit must fail closed with NotFound, got {err:?}"
        );
    }

    let beta_row = store
        .get_episode(&beta_id)
        .expect("get beta")
        .expect("beta still exists");
    assert!(!beta_row.forgotten);
    assert!(!beta_row.invalidated);
    assert!(beta_row.content.contains("Beta cluster"));
}

#[tokio::test]
async fn memory_recall_enforces_top_k_bounds_and_importance_recency_tag_filters() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("filters");
    let skey = scope_key(scopes.project_scope().expect("project"));
    let now_ms = oms_memory_mnemopi::db::now_unix_ms();
    let one_day_ms: u64 = 86_400_000;

    let mut fresh_high =
        NewEpisodeInput::new(&skey, "Compiler benchmark latency profile fresh high");
    fresh_high.id = Some("ep_fresh_high".to_owned());
    fresh_high.importance = 0.92;
    fresh_high.created_at_ms = Some(now_ms.saturating_sub(60_000));
    fresh_high.metadata = serde_json::json!({ "tags": ["perf", "rust"] });
    store.insert_episode(fresh_high).expect("insert fresh_high");

    let mut fresh_low = NewEpisodeInput::new(&skey, "Compiler benchmark latency profile fresh low");
    fresh_low.id = Some("ep_fresh_low".to_owned());
    fresh_low.importance = 0.25;
    fresh_low.created_at_ms = Some(now_ms.saturating_sub(60_000));
    fresh_low.metadata = serde_json::json!({ "tags": ["notes"] });
    store.insert_episode(fresh_low).expect("insert fresh_low");

    let mut old_high =
        NewEpisodeInput::new(&skey, "Compiler benchmark latency profile old archive");
    old_high.id = Some("ep_old_high".to_owned());
    old_high.importance = 0.95;
    old_high.created_at_ms = Some(now_ms.saturating_sub(30 * one_day_ms));
    old_high.metadata = serde_json::json!({ "tags": ["perf"] });
    store.insert_episode(old_high).expect("insert old_high");

    let recall = MemoryRecallTool::new(store, scopes);

    for bad_args in [
        serde_json::json!({ "query": "compiler", "top_k": 0 }),
        serde_json::json!({ "query": "compiler", "top_k": RECALL_MAX_TOP_K + 1 }),
        serde_json::json!({ "query": "   " }),
        serde_json::json!({ "query": "compiler", "min_importance": 1.5 }),
        serde_json::json!({ "query": "compiler", "min_salience": 0.5 }),
        serde_json::json!({ "query": "compiler", "max_age_days": -1.0 }),
    ] {
        let err = recall
            .execute(
                make_invocation(MEMORY_RECALL_TOOL_ID, bad_args),
                make_ctx(CancelSignal::never()),
            )
            .await;
        assert!(matches!(err, Err(SdkError::InvalidArgument(_))));
    }

    let top1 = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({ "query": "Compiler benchmark latency", "scope": "project", "top_k": 1 }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall top_k=1");
    assert_eq!(top1.details_json["count"], 1);
    assert!(first_text(&top1).contains("importance="));

    let important = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({
                    "query": "Compiler benchmark latency",
                    "scope": "project",
                    "min_importance": 0.8
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall min_importance");
    let important_ids: Vec<&str> = important.details_json["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert!(!important_ids.contains(&"ep_fresh_low"));
    assert!(important_ids.contains(&"ep_fresh_high"));

    let recent = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({
                    "query": "Compiler benchmark latency",
                    "scope": "project",
                    "max_age_days": 7.0
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall max_age_days");
    let recent_ids: Vec<&str> = recent.details_json["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert!(!recent_ids.contains(&"ep_old_high"));
    assert!(recent_ids.contains(&"ep_fresh_high"));

    let tagged = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({
                    "query": "Compiler benchmark latency",
                    "scope": "project",
                    "tags": ["RUST"]
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall tags");
    let tagged_ids: Vec<&str> = tagged.details_json["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert_eq!(tagged_ids, vec!["ep_fresh_high"]);
}

#[tokio::test]
async fn full_retain_recall_reflect_edit_round_trip_with_beliefs_and_audit_trail() {
    let proxy = Arc::new(RecordingFsHostCapProxy::new().with_file(
        "ws",
        "README.md",
        b"Cache backend is Valkey.\n".to_vec(),
    ));
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("roundtrip");
    let tools = mnemopi_tools(store.clone(), scopes.clone(), noop_redactor());
    let recall = &tools[0];
    let retain = &tools[1];
    let reflect = &tools[2];
    let edit = &tools[3];

    let retain_old = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Gateway uses Redis for distributed rate-limiting cache.",
                    "scope": "project",
                    "importance": 0.7,
                    "tags": ["infra", "cache"],
                    "belief": {
                        "subject": "gateway",
                        "predicate": "cache_backend",
                        "value": "Redis"
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain old belief");
    let old_id = retain_old.details_json["id"].as_str().unwrap().to_owned();

    let retain_new = retain
        .execute(
            make_invocation_with_fs_grant(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Gateway uses Valkey Sentinel for distributed rate-limiting cache.",
                    "scope": "project",
                    "importance": 0.85,
                    "tags": ["infra", "cache"],
                    "evidence_path": "README.md",
                    "belief": {
                        "subject": "gateway",
                        "predicate": "cache_backend",
                        "value": "Valkey",
                        "is_correction": true
                    }
                }),
                "ws",
            ),
            make_ctx_with_proxy(proxy, CancelSignal::never()),
        )
        .await
        .expect("retain correcting belief");
    let new_id = retain_new.details_json["id"].as_str().unwrap().to_owned();
    assert_eq!(
        retain_new.details_json["belief"]["superseded_belief_ids"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    let recall_out = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({
                    "query": "Gateway distributed cache backend",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall after correction");
    let recalled_ids: Vec<&str> = recall_out.details_json["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert_eq!(recalled_ids, vec![new_id.as_str()]);

    let reflect_out = reflect
        .execute(
            make_invocation(
                MEMORY_REFLECT_TOOL_ID,
                serde_json::json!({
                    "query": "What cache backend does gateway use?",
                    "context": "Focus on production infrastructure",
                    "scope": "project",
                    "include_belief_history": true
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("reflect");
    let reflect_text = first_text(&reflect_out);
    assert!(reflect_text.contains("valkey"));
    let active_beliefs = reflect_out.details_json["active_beliefs"]
        .as_array()
        .unwrap();
    assert!(
        active_beliefs.iter().any(|item| {
            item["belief"]["claim_key"] == "gateway:cache_backend"
                && item["belief"]["stance"] == "valkey"
        }),
        "expected active gateway:cache_backend=valkey belief: {active_beliefs:?}"
    );
    let historical_beliefs = reflect_out.details_json["historical_beliefs"]
        .as_array()
        .unwrap();
    assert!(
        historical_beliefs.iter().any(|item| {
            item["belief"]["claim_key"] == "gateway:cache_backend"
                && item["belief"]["stance"] == "redis"
        }),
        "expected superseded gateway:cache_backend=redis historical belief: {historical_beliefs:?}"
    );

    let entry_uri = format!("memory://entry/{new_id}");
    let uri_doc = resolve_memory_uri(&store, &scopes, &entry_uri).expect("resolve entry uri");
    assert_eq!(uri_doc.entries.len(), 1);
    assert!(uri_doc.text.contains("Valkey Sentinel"));

    let updated_out = edit
        .execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "update",
                    "id": new_id,
                    "content": "Gateway uses Valkey 8 Sentinel cluster across three availability zones.",
                    "importance": 0.95,
                    "reason": "Added HA topology details"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("edit update");
    assert_eq!(
        updated_out.details_json["action"],
        serde_json::json!(MemoryAuditAction::Update)
    );
    assert_eq!(updated_out.details_json["audit_trail_len"], 1);
    assert_eq!(
        updated_out.details_json["audit_entry"]["reason"],
        "Added HA topology details"
    );

    // Updated blob preserves assistant attribution framing.
    let updated_ep = store
        .get_episode(&new_id)
        .expect("get updated")
        .expect("exists");
    let updated_blob = store
        .load_contribution_bytes(&updated_ep.blob_ref)
        .expect("load updated blob");
    assert_eq!(
        String::from_utf8(updated_blob).expect("utf8"),
        "The assistant noted in an earlier session:\nGateway uses Valkey 8 Sentinel cluster across three availability zones."
    );

    let after_update = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({ "query": "three availability zones", "scope": "project" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall updated");
    assert_eq!(after_update.details_json["count"], 1);
    assert_eq!(after_update.details_json["hits"][0]["id"], new_id);

    let replacement = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Gateway migrated cache backend to Dragonfly cluster.",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain replacement");
    let repl_id = replacement.details_json["id"].as_str().unwrap().to_owned();

    let inv_out = edit
        .execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "invalidate",
                    "id": new_id,
                    "reason": "Superseded by Dragonfly migration",
                    "replacement_id": repl_id
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("edit invalidate");
    assert_eq!(
        inv_out.details_json["action"],
        serde_json::json!(MemoryAuditAction::Invalidate)
    );
    assert_eq!(inv_out.details_json["invalidated"], true);
    assert_eq!(inv_out.details_json["audit_trail_len"], 2);

    // Cannot update an invalidated entry (via tool OR direct `edit_memory`).
    assert!(matches!(
        edit.execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "update",
                    "id": new_id,
                    "content": "Attempt resurrection"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await,
        Err(SdkError::InvalidArgument(_))
    ));
    {
        let mut conn = store.lock().expect("lock");
        assert!(matches!(
            oms_memory_mnemopi::edit_memory(
                &mut conn,
                MemoryEditOp::Update {
                    episode_id: new_id.clone(),
                    new_content: "Direct resurrection".to_owned(),
                    new_embedding: None,
                },
            ),
            Err(MnemopiError::InvalidArgument(_))
        ));
    }

    // Legacy `"retract"` alias is rejected; `"forget"` is the single canonical op.
    assert!(matches!(
        edit.execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({ "op": "retract", "id": old_id }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await,
        Err(SdkError::InvalidArgument(_))
    ));

    let forget_out = edit
        .execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "forget",
                    "id": old_id,
                    "reason": "Purge obsolete Redis note"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("edit forget");
    assert_eq!(
        forget_out.details_json["action"],
        serde_json::json!(MemoryAuditAction::Forget)
    );
    assert_eq!(forget_out.details_json["forgotten"], true);

    assert!(matches!(
        resolve_memory_uri(&store, &scopes, &format!("memory://entry/{old_id}")),
        Err(MnemopiError::NotFound(_))
    ));

    // All three edit ops consistently return NotFound for an already-forgotten entry.
    for op_json in [
        serde_json::json!({ "op": "update", "id": old_id, "content": "zombie" }),
        serde_json::json!({ "op": "forget", "id": old_id }),
        serde_json::json!({ "op": "invalidate", "id": old_id }),
    ] {
        assert!(matches!(
            edit.execute(
                make_invocation(MEMORY_EDIT_TOOL_ID, op_json),
                make_ctx(CancelSignal::never()),
            )
            .await,
            Err(SdkError::NotFound(_))
        ));
    }

    // Reject self-referencing replacement_id and empty update.
    assert!(matches!(
        edit.execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "invalidate",
                    "id": repl_id,
                    "replacement_id": repl_id
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await,
        Err(SdkError::InvalidArgument(_))
    ));
    assert!(matches!(
        edit.execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({ "op": "update", "id": repl_id }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await,
        Err(SdkError::InvalidArgument(_))
    ));
}

#[test]
fn resolve_memory_uri_enforces_scope_isolation_and_bounds_list_previews() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes_a = project_scopes("uri-proj-a");
    let scopes_b = project_scopes("uri-proj-b");
    let skey_a = scope_key(scopes_a.project_scope().expect("proj a"));
    let skey_b = scope_key(scopes_b.project_scope().expect("proj b"));
    let skey_global = scope_key(&ExecutionContextScope::UserGlobal);
    let skey_profile = scope_key(&ExecutionContextScope::Profile {
        profile_id: "dev-profile".to_owned(),
    });
    let skey_session = scope_key(&ExecutionContextScope::Session {
        session_id: SessionId::new(9),
        branch_id: BranchId::new(1),
    });

    let mut alpha_first =
        NewEpisodeInput::new(&skey_a, "Rust workspace uses clippy pedantic lints");
    alpha_first.id = Some("ep_a1".to_owned());
    alpha_first.created_at_ms = Some(1_750_000_001_000);
    store.insert_episode(alpha_first).expect("insert ep_a1");

    let long_body = "x".repeat(4096);
    let mut alpha_second = NewEpisodeInput::new(
        &skey_a,
        format!("SQLite WAL mode enabled for mnemopi {long_body}"),
    );
    alpha_second.id = Some("ep_a2".to_owned());
    alpha_second.created_at_ms = Some(1_750_000_002_000);
    store.insert_episode(alpha_second).expect("insert ep_a2");

    let mut beta_entry = NewEpisodeInput::new(&skey_b, "Sibling project B private clippy rule");
    beta_entry.id = Some("ep_b1".to_owned());
    beta_entry.created_at_ms = Some(1_750_000_003_000);
    store.insert_episode(beta_entry).expect("insert ep_b1");

    let mut profile_entry = NewEpisodeInput::new(&skey_profile, "Profile private clippy rule");
    profile_entry.id = Some("ep_prof1".to_owned());
    store
        .insert_episode(profile_entry)
        .expect("insert ep_prof1");

    let mut session_entry = NewEpisodeInput::new(&skey_session, "Session 9 private clippy rule");
    session_entry.id = Some("ep_sess1".to_owned());
    store
        .insert_episode(session_entry)
        .expect("insert ep_sess1");

    let mut global_entry = NewEpisodeInput::new(
        &skey_global,
        "Global user prefers concise clippy diagnostics",
    );
    global_entry.id = Some("ep_g1".to_owned());
    global_entry.created_at_ms = Some(1_750_000_004_000);
    store.insert_episode(global_entry).expect("insert ep_g1");

    // 1. memory://entry/<id> returns full content for own project & global, NotFound for others!
    let entry_res =
        resolve_memory_uri(&store, &scopes_a, "memory://entry/ep_a2").expect("resolve entry");
    assert_eq!(entry_res.content_type, "text/markdown");
    assert_eq!(entry_res.entries.len(), 1);
    assert_eq!(entry_res.entries[0].id.as_str(), "ep_a2");
    assert_eq!(entry_res.entries[0].uri.to_string(), "memory://entry/ep_a2");
    assert!(entry_res.entries[0].content.len() > 4000);
    assert!(!entry_res.truncated);

    for forbidden_id in ["ep_b1", "ep_prof1", "ep_sess1"] {
        assert!(
            matches!(
                resolve_memory_uri(&store, &scopes_a, &format!("memory://entry/{forbidden_id}")),
                Err(MnemopiError::NotFound(_))
            ),
            "entry `{forbidden_id}` outside scope must fail closed with NotFound"
        );
    }
    assert!(resolve_memory_uri(&store, &scopes_a, "memory://entry/ep_g1").is_ok());

    // 2. memory://scope/project/recent bounds entry previews AND sets truncated=true when clipped!
    let proj_recent = resolve_memory_uri(&store, &scopes_a, "memory://scope/project/recent")
        .expect("scoped project recent");
    let proj_recent_ids: Vec<&str> = proj_recent
        .entries
        .iter()
        .map(|entry| entry.id.as_str())
        .collect();
    assert_eq!(proj_recent_ids, vec!["ep_a2", "ep_a1"]);
    assert!(proj_recent.truncated, "clipped preview must set truncated");
    assert!(
        proj_recent.entries[0].content.len() <= 1024,
        "list entry content must be bounded to preview size"
    );

    // 3. memory://search excludes unrelated queries (temporal-only) and sibling scopes.
    let search_scoped = resolve_memory_uri(
        &store,
        &scopes_a,
        "memory://search?q=clippy%20pedantic&scope=project&limit=5",
    )
    .expect("scoped search");
    assert!(
        search_scoped
            .entries
            .iter()
            .any(|entry| entry.id.as_str() == "ep_a1")
    );
    assert!(
        search_scoped
            .entries
            .iter()
            .all(|entry| entry.id.as_str() != "ep_b1" && entry.id.as_str() != "ep_g1")
    );

    let search_unrelated = resolve_memory_uri(
        &store,
        &scopes_a,
        "memory://search?q=banana+bread+recipe&scope=both",
    )
    .expect("unrelated uri search");
    assert!(
        search_unrelated.entries.is_empty(),
        "memory://search must return empty when only temporal voice fires"
    );

    // 4. Display <-> FromStr round-trip on MemoryUri, MemoryScope, MemoryScopeFilter.
    for uri in [
        MemoryUri::Entry {
            id: EpisodeId::new("ep_a1").expect("id"),
        },
        MemoryUri::ScopeRecent {
            scope: MemoryScope::Project,
            limit: 10,
        },
        MemoryUri::ScopeRecent {
            scope: MemoryScope::Global,
            limit: 5,
        },
        MemoryUri::Search {
            query: "clippy & rust = fast".to_owned(),
            scope: MemoryScopeFilter::Project,
            limit: 7,
        },
    ] {
        let rendered = uri.to_string();
        let reparsed = MemoryUri::from_str(&rendered).expect("roundtrip parse");
        assert_eq!(reparsed, uri);
    }

    // 5. Bounded output truncation on oversized single entry content (UTF-8 multi-byte safe).
    let huge_content = "ü".repeat(URI_MAX_OUTPUT_BYTES);
    let mut ep_huge = NewEpisodeInput::new(&skey_a, huge_content);
    ep_huge.id = Some("ep_huge".to_owned());
    store.insert_episode(ep_huge).expect("insert huge episode");

    let huge_res =
        resolve_memory_uri(&store, &scopes_a, "memory://entry/ep_huge").expect("resolve huge");
    assert!(huge_res.truncated);
    assert!(huge_res.text.len() <= URI_MAX_OUTPUT_BYTES);
}

#[test]
fn memory_uri_rejects_malformed_schemes_traversal_and_out_of_bounds_params() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("invalid-uris");
    let too_long = format!("memory://search?q={}", "a".repeat(URI_MAX_LEN));
    let over_limit = format!("memory://scope/project/recent?limit={}", URI_MAX_LIMIT + 1);

    let invalid_uris = [
        "",
        "http://entry/ep_1",
        "file:///etc/passwd",
        "memory://",
        "memory://unknown/ep_1",
        "memory://user@entry/ep_1",
        "memory://entry:80/ep_1",
        "memory://entry",
        "memory://entry/",
        "memory://entry/../secret",
        "memory://entry/ep_1/extra",
        "memory://entry/ep_1?limit=1",
        "memory://entry/ep_1#frag",
        "memory://entry/ep_1\\evil",
        "memory://entry/has space",
        "memory://scope/admin/recent",
        "memory://scope/../recent",
        "memory://scope/project/all",
        "memory://scope/project/recent/extra",
        "memory://scope/project/recent?",
        "memory://scope/project/recent?limit=0",
        over_limit.as_str(),
        "memory://scope/project/recent?foo=bar",
        "memory://scope/project/recent?limit=1&limit=2",
        "memory://search",
        "memory://search?",
        "memory://search/extra?q=rust",
        "memory://search?q=",
        "memory://search?q=%20%20",
        "memory://search?q=%ZZ",
        "memory://search?q=foo%00bar",
        "memory://search?q=foo&scope=admin",
        "memory://search?q=foo&limit=0",
        "memory://search?q=foo&unknown=1",
        "memory://search?q=foo&q=bar",
        "memory://search?q=foo\nbar",
        too_long.as_str(),
    ];

    for bad_uri in invalid_uris {
        assert!(
            matches!(
                parse_memory_uri(bad_uri),
                Err(MnemopiError::InvalidArgument(_))
            ),
            "expected InvalidArgument for URI `{bad_uri}`"
        );
        assert!(
            matches!(
                resolve_memory_uri(&store, &scopes, bad_uri),
                Err(MnemopiError::InvalidArgument(_))
            ),
            "expected resolve_memory_uri to fail closed for `{bad_uri}`"
        );
    }

    assert!(EpisodeId::new("ep_valid-01:abc.2").is_ok());
    for bad_id in ["", "../escape", "a/b", "a\\b", "has space", "bad\0id"] {
        assert!(matches!(
            EpisodeId::new(bad_id),
            Err(MnemopiError::InvalidArgument(_))
        ));
    }
}

#[tokio::test]
async fn memory_reflect_prioritizes_best_episode_triples_and_sets_truncated_when_lists_are_cut() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("reflect-triple-rank");
    let proj_skey = scope_key(scopes.project_scope().expect("project"));
    let glob_skey = scope_key(&ExecutionContextScope::UserGlobal);

    // Insert 60 project triples on a weaker-matching episode (matches only `telemetry`).
    let mut weak_proj = NewEpisodeInput::new(
        &proj_skey,
        "General architecture reference archive mentioning telemetry",
    );
    weak_proj.id = Some("ep_weak_proj".to_owned());
    weak_proj.importance = 0.2;
    store.insert_episode(weak_proj).expect("insert weak proj");
    for idx in 0_u32..60 {
        store
            .insert_triple(
                &proj_skey,
                "ep_weak_proj",
                &format!("ProjNode{idx}"),
                "uses",
                &format!("Lib{idx}"),
                1.0,
            )
            .expect("insert proj triple");
    }

    // Insert 1 global triple on a strongly-matching episode.
    let mut strong_glob = NewEpisodeInput::new(
        &glob_skey,
        "Orion telemetry router uses ClickHouse for analytics orion telemetry router",
    );
    strong_glob.id = Some("ep_strong_glob".to_owned());
    strong_glob.importance = 0.99;
    store
        .insert_episode(strong_glob)
        .expect("insert strong glob");
    store
        .insert_triple(
            &glob_skey,
            "ep_strong_glob",
            "OrionRouter",
            "uses",
            "ClickHouse",
            1.0,
        )
        .expect("insert global triple");

    let reflect = MemoryReflectTool::new(store, scopes);
    let out = reflect
        .execute(
            make_invocation(
                MEMORY_REFLECT_TOOL_ID,
                serde_json::json!({
                    "query": "Orion telemetry router ClickHouse",
                    "scope": "both",
                    "top_k": 10
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("reflect with >50 triples");

    let triples = out.details_json["triples"].as_array().expect("triples");
    assert_eq!(triples.len(), 50);
    assert_eq!(
        out.details_json["truncated"], true,
        "truncating triples list must set truncated=true"
    );
    assert!(
        triples
            .iter()
            .any(|item| item["triple"]["object"] == "ClickHouse"),
        "highest-scoring global episode triple must not be crowded out by lower-ranked project triples"
    );
}

#[tokio::test]
async fn cancelled_tool_invocation_fails_with_cancelled_error() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("cancel");
    let tools = mnemopi_tools(store, scopes, noop_redactor());

    let (cancel_tx, cancel_signal) = CancelSignal::channel();
    cancel_tx.send(true).expect("signal cancel");

    let calls = [
        (
            &tools[0],
            MEMORY_RECALL_TOOL_ID,
            serde_json::json!({ "query": "anything" }),
        ),
        (
            &tools[1],
            MEMORY_RETAIN_TOOL_ID,
            serde_json::json!({ "content": "anything" }),
        ),
        (
            &tools[2],
            MEMORY_REFLECT_TOOL_ID,
            serde_json::json!({ "query": "anything" }),
        ),
        (
            &tools[3],
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({ "op": "forget", "id": "ep_missing" }),
        ),
    ];

    for (tool, tool_id, args) in calls {
        let err = tool
            .execute(
                make_invocation(tool_id, args),
                make_ctx(cancel_signal.clone()),
            )
            .await;
        assert!(
            matches!(err, Err(SdkError::Cancelled(_))),
            "tool `{tool_id}` must return Cancelled when cancel signal is set, got {err:?}"
        );
    }
}

#[tokio::test]
async fn memory_edit_importance_only_update_preserves_blob_audit_bound_and_fails_on_corrupt_audit()
{
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("edit-edges");
    let tools = mnemopi_tools(store.clone(), scopes, noop_redactor());
    let recall = &tools[0];
    let retain = &tools[1];
    let edit = &tools[3];

    let retained = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Primary queue runs on NATS JetStream.",
                    "scope": "project",
                    "importance": 0.4,
                    "belief": {
                        "subject": "queue",
                        "predicate": "broker",
                        "value": "NATS"
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain initial");
    let entry_id = retained.details_json["id"].as_str().unwrap().to_owned();

    let imp_updated = edit
        .execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "update",
                    "id": entry_id,
                    "importance": 0.88,
                    "reason": "Raised importance after outage review"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("importance-only update");
    assert_eq!(imp_updated.details_json["importance"], 0.88);
    let ep_after = store
        .get_episode(&entry_id)
        .expect("get episode")
        .expect("episode exists");
    assert_eq!(ep_after.content, "Primary queue runs on NATS JetStream.");
    let blob_bytes = store
        .load_contribution_bytes(&ep_after.blob_ref)
        .expect("contribution blob must survive importance-only update");
    assert_eq!(
        blob_bytes,
        b"The assistant noted in an earlier session:\nPrimary queue runs on NATS JetStream."
    );

    for step in 0..(AUDIT_TRAIL_CAP + 2) {
        let importance = 0.5 + (f64::from(u16::try_from(step % 40).unwrap()) * 0.01);
        edit.execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "update",
                    "id": entry_id,
                    "importance": importance
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("bounded audit update");
    }
    let capped_ep = store.get_episode(&entry_id).unwrap().unwrap();
    assert_eq!(
        capped_ep.metadata["audit_trail"].as_array().unwrap().len(),
        AUDIT_TRAIL_CAP
    );

    // Corrupt `audit_trail` fails closed instead of silently discarding history.
    {
        let conn = store.lock().expect("lock");
        conn.execute(
            "UPDATE episodic_memory SET metadata_json = '{\"audit_trail\":\"corrupt\"}' WHERE id = ?1",
            rusqlite::params![entry_id],
        )
        .expect("corrupt audit_trail");
    }
    let corrupt_err = edit
        .execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "update",
                    "id": entry_id,
                    "importance": 0.91
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await;
    assert!(
        matches!(corrupt_err, Err(SdkError::Internal(_))),
        "corrupt audit_trail must fail closed, got {corrupt_err:?}"
    );

    // Restore valid metadata and verify `include_suppressed` toggles visibility.
    {
        let conn = store.lock().expect("lock");
        conn.execute(
            "UPDATE episodic_memory SET metadata_json = '{}' WHERE id = ?1",
            rusqlite::params![entry_id],
        )
        .expect("restore metadata");
    }

    let replacement = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Primary queue runs on Kafka cluster.",
                    "scope": "project",
                    "belief": {
                        "subject": "queue",
                        "predicate": "broker",
                        "value": "Kafka"
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain contradicting belief");
    let repl_id = replacement.details_json["id"].as_str().unwrap().to_owned();

    let default_recall = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({ "query": "Primary queue", "scope": "project" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("default recall suppresses contradicted");
    let default_ids: Vec<&str> = default_recall.details_json["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert_eq!(default_ids, vec![repl_id.as_str()]);

    let with_suppressed = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({
                    "query": "Primary queue",
                    "scope": "project",
                    "include_suppressed": true
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("include_suppressed recall");
    let all_ids: Vec<&str> = with_suppressed.details_json["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert!(all_ids.contains(&entry_id.as_str()));
    assert!(all_ids.contains(&repl_id.as_str()));
}

#[test]
fn memory_uri_handles_percent_encoded_utf8_and_forbids_invalid_utf8_or_control_bytes() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("utf8-uri");
    let skey = scope_key(scopes.project_scope().expect("project"));

    let mut episode = NewEpisodeInput::new(&skey, "Café deployment topology uses edge caches");
    episode.id = Some("ep_cafe".to_owned());
    store.insert_episode(episode).expect("insert cafe episode");

    let resolved = resolve_memory_uri(
        &store,
        &scopes,
        "memory://search?q=Caf%C3%A9%20topology&scope=project",
    )
    .expect("resolve utf8 percent-encoded query");
    assert_eq!(resolved.entries.len(), 1);
    assert_eq!(resolved.entries[0].id.as_str(), "ep_cafe");

    for bad_query in ["memory://search?q=%C3%28", "memory://search?q=bad%07bell"] {
        assert!(matches!(
            resolve_memory_uri(&store, &scopes, bad_query),
            Err(MnemopiError::InvalidArgument(_))
        ));
    }
}

fn make_exchange_payload(role: MessageRole, text: &str) -> Vec<u8> {
    let msg = CanonicalMessage {
        entry_id: 1,
        parent_entry_id: None,
        turn_id: TurnId::new(1),
        role,
        content: vec![ContentBlock::Text {
            text: text.to_owned(),
        }],
        created_at_unix_ms: 1_750_000_000_000,
        injection_receipts: Vec::new(),
    };
    serde_json::to_vec(&msg).expect("serialize canonical message")
}

async fn retain_exchange_with_key(
    mem: &MnemopiMemorySystem,
    idempotency_key: &str,
    session_id: u64,
    entry_id: u64,
    text: &str,
    scope: &ExecutionContextScope,
) {
    let payload = make_exchange_payload(MessageRole::User, text);
    let digest = ContentDigest::sha256_of(&payload);
    let record = RetentionRecord {
        idempotency_key: IdempotencyKey::new(idempotency_key).expect("valid idempotency key"),
        exchange_entry_id: entry_id,
        module_id: mem.module_identity().module_id.clone(),
        session_id: SessionId::new(session_id),
        branch_id: BranchId::new(1),
        status: RetentionStatus::RetentionRequested,
        payload_ref: BlobRef::from_sha256_digest(&digest),
        created_at_unix_ms: 1_750_000_000_000 + entry_id,
        acknowledged_at_unix_ms: None,
    };
    mem.retain_exchange(record, &payload, scope)
        .await
        .expect("retain exchange");
}

#[tokio::test]
async fn retained_exchanges_do_not_break_memory_uris_or_tools() {
    let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
    let proj_scope = project_scope("live-session-project");
    let scopes = MemoryToolScopes::from_context_scope(proj_scope.clone()).expect("project scope");
    let tools = mem.tools(scopes.clone(), noop_redactor());
    let recall = &tools[0];
    let retain = &tools[1];
    let reflect = &tools[2];
    let edit = &tools[3];

    let runtime_key = "ret:10:1:1:oms/memory-mnemopi";
    retain_exchange_with_key(
        &mem,
        runtime_key,
        10,
        1,
        "Zephyr transcript discussion about initial shard layout",
        &proj_scope,
    )
    .await;
    retain_exchange_with_key(
        &mem,
        runtime_key,
        10,
        2,
        "Zephyr transcript discussion collision after DB reset",
        &proj_scope,
    )
    .await;
    let long_key = format!("ret:10:1:3:{}:oms/memory-mnemopi", "x".repeat(180));
    retain_exchange_with_key(
        &mem,
        &long_key,
        10,
        3,
        "Zephyr transcript long key original",
        &proj_scope,
    )
    .await;
    retain_exchange_with_key(
        &mem,
        &long_key,
        10,
        4,
        "Zephyr transcript long key colliding payload",
        &proj_scope,
    )
    .await;
    retain_exchange_with_key(
        &mem,
        "ret:10:1:5:mnemopi",
        10,
        5,
        "Zephyr ascii exchange entry",
        &proj_scope,
    )
    .await;
    retain_exchange_with_key(
        &mem,
        "ret:10:1:6:oms/memory-mnemopi",
        10,
        6,
        "Zephyr user global transcript message",
        &ExecutionContextScope::UserGlobal,
    )
    .await;

    let durable_proj = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Zephyr durable project architecture uses Valkey",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain durable project memory");
    let durable_proj_id = durable_proj.details_json["id"]
        .as_str()
        .expect("project memory id")
        .to_owned();

    let durable_global = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Zephyr durable global guideline uses Rust",
                    "scope": "global"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain durable global memory");
    let durable_global_id = durable_global.details_json["id"]
        .as_str()
        .expect("global memory id")
        .to_owned();

    let proj_recent = resolve_memory_uri(mem.store(), &scopes, "memory://scope/project/recent")
        .expect("scoped project recent must succeed alongside retained exchanges");
    assert_eq!(
        proj_recent
            .entries
            .iter()
            .map(|entry| entry.id.as_str())
            .collect::<Vec<_>>(),
        vec![durable_proj_id.as_str()]
    );

    let global_recent = resolve_memory_uri(mem.store(), &scopes, "memory://scope/global/recent")
        .expect("global recent must succeed alongside retained exchanges");
    assert_eq!(
        global_recent
            .entries
            .iter()
            .map(|entry| entry.id.as_str())
            .collect::<Vec<_>>(),
        vec![durable_global_id.as_str()]
    );

    let scoped_search = resolve_memory_uri(
        mem.store(),
        &scopes,
        "memory://search?q=Zephyr&scope=both&limit=10",
    )
    .expect("scoped search must succeed alongside retained exchanges");
    let search_ids: Vec<&str> = scoped_search
        .entries
        .iter()
        .map(|entry| entry.id.as_str())
        .collect();
    assert_eq!(search_ids.len(), 2);
    assert!(search_ids.contains(&durable_proj_id.as_str()));
    assert!(search_ids.contains(&durable_global_id.as_str()));

    let recalled = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({ "query": "Zephyr", "scope": "both", "top_k": 10 }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("memory_recall alongside exchanges");
    let recall_hits = recalled.details_json["hits"]
        .as_array()
        .expect("hits array");
    assert_eq!(recall_hits.len(), 2);
    for hit in recall_hits {
        let uri = hit["uri"].as_str().expect("hit uri");
        parse_memory_uri(uri).expect("memory_recall URI must parse cleanly");
        resolve_memory_uri(mem.store(), &scopes, uri)
            .expect("memory_recall URI must resolve cleanly");
    }

    let reflected = reflect
        .execute(
            make_invocation(
                MEMORY_REFLECT_TOOL_ID,
                serde_json::json!({ "query": "Zephyr", "scope": "both", "top_k": 10 }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("memory_reflect alongside exchanges");
    assert_eq!(
        reflected.details_json["episodes"]
            .as_array()
            .expect("episodes array")
            .len(),
        2
    );

    assert!(matches!(
        resolve_memory_uri(mem.store(), &scopes, "memory://entry/ep_ret:10:1:5:mnemopi"),
        Err(MnemopiError::NotFound(_))
    ));
    for edit_args in [
        serde_json::json!({
            "op": "update",
            "id": "ep_ret:10:1:5:mnemopi",
            "content": "Attempt mutating retained exchange"
        }),
        serde_json::json!({
            "op": "forget",
            "id": "ep_ret:10:1:5:mnemopi"
        }),
        serde_json::json!({
            "op": "invalidate",
            "id": durable_proj_id,
            "replacement_id": "ep_ret:10:1:5:mnemopi"
        }),
    ] {
        let err = edit
            .execute(
                make_invocation(MEMORY_EDIT_TOOL_ID, edit_args),
                make_ctx(CancelSignal::never()),
            )
            .await;
        assert!(matches!(err, Err(SdkError::NotFound(_))));
    }

    let contributions = mem
        .retrieve_contributions(
            SessionId::new(99),
            BranchId::new(1),
            "Zephyr transcript discussion",
            &proj_scope,
        )
        .await
        .expect("retrieve_contributions across sessions");
    assert!(
        contributions
            .iter()
            .any(|item| item.contribution_id.contains("ep_ret:")),
        "MemorySystem::retrieve_contributions must continue recalling retained exchanges"
    );
}

#[tokio::test]
async fn memory_edit_update_reindexes_relations_and_invalidate_purges_triples_from_reflect() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("reindex-relations");
    let skey = scope_key(scopes.project_scope().expect("project"));
    let tools = mnemopi_tools(store.clone(), scopes, noop_redactor());
    let retain = &tools[1];
    let reflect = &tools[2];
    let edit = &tools[3];

    let ep_first = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "ServiceAlpha depends on LegacyRedis",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain first relation");
    let first_id = ep_first.details_json["id"]
        .as_str()
        .expect("first id")
        .to_owned();

    let ep_hop = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "ModernValkey connects to ClusterMesh",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain hop relation");
    let hop_id = ep_hop.details_json["id"]
        .as_str()
        .expect("hop id")
        .to_owned();

    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "update",
                "id": first_id,
                "content": "ServiceAlpha depends on ModernValkey"
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("update relation prose");

    let facts = store.list_facts(&skey).expect("list facts");
    let triples = store.list_triples(&skey).expect("list triples");
    assert!(facts.iter().all(|fact| fact.object != "LegacyRedis"));
    assert!(triples.iter().all(|triple| triple.object != "LegacyRedis"));
    assert!(
        facts
            .iter()
            .any(|fact| fact.episode_id == first_id && fact.object == "ModernValkey")
    );
    assert!(
        triples
            .iter()
            .any(|triple| triple.episode_id == first_id && triple.object == "ModernValkey")
    );

    {
        let conn = store.lock().expect("lock store");
        assert_eq!(
            fact_voice(&conn, &skey, "LegacyRedis").expect("fact_voice legacy"),
            [] as [oms_memory_mnemopi::VoiceHit; 0]
        );
        assert_eq!(
            graph_voice(&conn, &skey, "LegacyRedis").expect("graph_voice legacy"),
            [] as [oms_memory_mnemopi::VoiceHit; 0]
        );
        let graph_hits = graph_voice(&conn, &skey, "ServiceAlpha").expect("graph_voice updated");
        let graph_ids: Vec<&str> = graph_hits
            .iter()
            .map(|hit| hit.episode_id.as_str())
            .collect();
        assert!(graph_ids.contains(&first_id.as_str()));
        assert!(graph_ids.contains(&hop_id.as_str()));
    }

    let updated_reflection = reflect
        .execute(
            make_invocation(
                MEMORY_REFLECT_TOOL_ID,
                serde_json::json!({ "query": "ServiceAlpha", "scope": "project" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("reflect after update");
    let updated_reflection_text = first_text(&updated_reflection);
    assert!(updated_reflection_text.contains("ModernValkey"));
    assert!(!updated_reflection_text.contains("LegacyRedis"));

    // Content update without a replacement `belief` detaches the old explicit belief and
    // re-indexes relations from the new prose; supplying a replacement `belief` records it.
    let ep_belief = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Gateway depends on OldProxy",
                    "scope": "project",
                    "belief": {
                        "subject": "gateway",
                        "predicate": "cache_backend",
                        "value": "Valkey"
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain episode with explicit belief");
    let belief_ep_id = ep_belief.details_json["id"]
        .as_str()
        .expect("belief ep id")
        .to_owned();

    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "update",
                "id": belief_ep_id,
                "content": "Gateway depends on EnvoyProxy"
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("update belief episode prose");

    let belief_facts: Vec<_> = store
        .list_facts(&skey)
        .expect("list facts")
        .into_iter()
        .filter(|fact| fact.episode_id == belief_ep_id)
        .collect();
    assert!(
        belief_facts
            .iter()
            .all(|fact| !(fact.subject == "gateway" && fact.predicate == "cache_backend")),
        "stale explicit belief fact must be detached when content changes without replacement belief"
    );
    assert!(belief_facts.iter().any(|fact| {
        fact.subject == "Gateway" && fact.predicate == "depends_on" && fact.object == "EnvoyProxy"
    }));
    assert!(belief_facts.iter().all(|fact| fact.object != "OldProxy"));

    // Invalidating purges triples and `reflect` filters legacy invalidated triples.
    let inv_scopes = project_scopes("invalidate-reflect-isolation");
    let inv_skey = scope_key(inv_scopes.project_scope().expect("project"));
    let inv_tools = mnemopi_tools(store.clone(), inv_scopes, noop_redactor());
    let inv_retain = &inv_tools[1];
    let inv_reflect = &inv_tools[2];
    let inv_edit = &inv_tools[3];

    let ep_inv = inv_retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "EdgeRouter connects to DeprecatedGateway",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain episode to invalidate");
    let inv_id = ep_inv.details_json["id"]
        .as_str()
        .expect("inv id")
        .to_owned();

    inv_edit
        .execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "invalidate",
                    "id": inv_id,
                    "reason": "Gateway decommissioned"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("invalidate episode");

    assert_eq!(
        store.list_facts(&inv_skey).expect("facts"),
        [] as [oms_memory_mnemopi::FactRecord; 0]
    );
    assert_eq!(
        store.list_triples(&inv_skey).expect("triples"),
        [] as [oms_memory_mnemopi::TripleRecord; 0]
    );

    store
        .insert_triple(
            &inv_skey,
            &inv_id,
            "LegacyEdge",
            "connects_to",
            "StaleNode",
            1.0,
        )
        .expect("insert legacy stale triple");

    let reflected_legacy = inv_reflect
        .execute(
            make_invocation(
                MEMORY_REFLECT_TOOL_ID,
                serde_json::json!({ "query": "LegacyEdge", "scope": "project" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("reflect with legacy invalidated triple");
    assert_eq!(
        reflected_legacy.details_json["triples"]
            .as_array()
            .expect("triples array")
            .len(),
        0
    );

    let direct_reflection = {
        let mut conn = store.lock().expect("lock store");
        reflect_scope(
            &mut conn,
            &inv_skey,
            "LegacyEdge",
            &RecallOptions::default(),
        )
        .expect("direct consolidate::reflect")
    };
    assert_eq!(
        direct_reflection.triples,
        [] as [oms_memory_mnemopi::TripleRecord; 0]
    );
}

#[tokio::test]
async fn memory_edit_invalidate_blocks_global_entry_referencing_project_local_replacement() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes_alpha = project_scopes("alpha-repl");
    let scopes_beta = project_scopes("beta-repl");

    let retain_alpha = MemoryRetainTool::new(store.clone(), scopes_alpha.clone(), noop_redactor());
    let retain_beta = MemoryRetainTool::new(store.clone(), scopes_beta, noop_redactor());
    let edit_alpha = MemoryEditTool::new(store.clone(), scopes_alpha, noop_redactor());

    let global_old = retain_alpha
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({ "content": "Global style rule version one", "scope": "global" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain global_old")
        .details_json["id"]
        .as_str()
        .expect("global_old id")
        .to_owned();

    let global_new = retain_alpha
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({ "content": "Global style rule version two", "scope": "global" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain global_new")
        .details_json["id"]
        .as_str()
        .expect("global_new id")
        .to_owned();

    let proj_alpha = retain_alpha
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({ "content": "Project Alpha local override", "scope": "project" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain proj_alpha")
        .details_json["id"]
        .as_str()
        .expect("proj_alpha id")
        .to_owned();

    let proj_beta = retain_beta
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({ "content": "Project Beta local secret", "scope": "project" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain proj_beta")
        .details_json["id"]
        .as_str()
        .expect("proj_beta id")
        .to_owned();

    assert!(matches!(
        edit_alpha
            .execute(
                make_invocation(
                    MEMORY_EDIT_TOOL_ID,
                    serde_json::json!({
                        "op": "invalidate",
                        "id": global_old,
                        "replacement_id": proj_alpha
                    }),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await,
        Err(SdkError::InvalidArgument(_))
    ));

    assert!(matches!(
        edit_alpha
            .execute(
                make_invocation(
                    MEMORY_EDIT_TOOL_ID,
                    serde_json::json!({
                        "op": "invalidate",
                        "id": global_old,
                        "replacement_id": proj_beta
                    }),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await,
        Err(SdkError::NotFound(_))
    ));

    edit_alpha
        .execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "invalidate",
                    "id": proj_alpha,
                    "replacement_id": global_new
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("project entry may reference UserGlobal replacement_id");

    edit_alpha
        .execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "invalidate",
                    "id": global_old,
                    "replacement_id": global_new
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("UserGlobal entry may reference UserGlobal replacement_id");
}

#[tokio::test]
async fn memory_reflect_context_does_not_inject_additional_or_context_tokens() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("reflect-no-token-injection");
    let skey = scope_key(scopes.project_scope().expect("project"));
    let now_ms = oms_memory_mnemopi::db::now_unix_ms();

    let anti_query_embedding: Vec<f32> = oms_memory_mnemopi::hash_ngram_embed(
        "quantum lattice\ncryptography",
        oms_memory_mnemopi::DEFAULT_EMBEDDING_DIM,
    )
    .into_iter()
    .map(|component| -component)
    .collect();

    let mut decoy = NewEpisodeInput::new(
        &skey,
        "Additional context notes about unrelated botanical pruning schedules",
    );
    decoy.id = Some("ep_decoy_boilerplate".to_owned());
    decoy.importance = 0.95;
    decoy.created_at_ms = Some(now_ms);
    decoy.embedding = Some(anti_query_embedding);
    store.insert_episode(decoy).expect("insert decoy");

    let mut relevant = NewEpisodeInput::new(
        &skey,
        "Quantum lattice cryptography module uses deterministic key generation",
    );
    relevant.id = Some("ep_quantum".to_owned());
    relevant.importance = 0.8;
    relevant.created_at_ms = Some(now_ms);
    store.insert_episode(relevant).expect("insert relevant");

    let reflect = MemoryReflectTool::new(store, scopes);
    let with_context = reflect
        .execute(
            make_invocation(
                MEMORY_REFLECT_TOOL_ID,
                serde_json::json!({
                    "query": "quantum lattice",
                    "context": "cryptography",
                    "scope": "project",
                    "top_k": 2
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("reflect with context");

    let ep_ids: Vec<&str> = with_context.details_json["episodes"]
        .as_array()
        .expect("episodes")
        .iter()
        .map(|item| item["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ep_ids, vec!["ep_quantum"]);

    let joined_directly = reflect
        .execute(
            make_invocation(
                MEMORY_REFLECT_TOOL_ID,
                serde_json::json!({
                    "query": "quantum lattice\ncryptography",
                    "scope": "project",
                    "top_k": 2
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("reflect with joined query");
    assert_eq!(
        with_context.details_json["episodes"],
        joined_directly.details_json["episodes"]
    );
}

struct NotifyProgressSink {
    notified: Arc<tokio::sync::Notify>,
}

#[async_trait]
impl ProgressSink for NotifyProgressSink {
    async fn report(&self, _update: ToolProgressUpdate, _chunk: Vec<u8>) -> Result<(), SdkError> {
        self.notified.notify_one();
        Ok(())
    }
}

fn hold_store_lock(
    store: MnemopiStore,
) -> (std::sync::mpsc::Sender<()>, std::thread::JoinHandle<()>) {
    let (acquired_tx, acquired_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let _guard = store.lock().expect("lock store on helper thread");
        acquired_tx.send(()).expect("notify lock acquired");
        assert!(release_rx.recv().is_ok());
    });
    acquired_rx.recv().expect("wait for helper thread lock");
    (release_tx, handle)
}

#[tokio::test]
async fn cancelled_mutating_tools_rollback_before_commit_without_persisting_changes() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("cancel-rollback");
    let retain = Arc::new(MemoryRetainTool::new(
        store.clone(),
        scopes.clone(),
        noop_redactor(),
    ));
    let edit = Arc::new(MemoryEditTool::new(
        store.clone(),
        scopes.clone(),
        noop_redactor(),
    ));

    let progress_notify = Arc::new(tokio::sync::Notify::new());
    let (cancel_tx, cancel_signal) = CancelSignal::channel();
    let retain_ctx = ToolExecutionContext {
        host_caps: Arc::new(DenyAllHostCapProxy::new("cancel rollback test")),
        progress: ProgressReporter::new(
            LogicalCallId::new(7),
            Arc::new(NotifyProgressSink {
                notified: Arc::clone(&progress_notify),
            }),
        ),
        cancel: cancel_signal,
        earlier_settled: oms_sdk::EarlierSettled::default(),
    };

    let (release_retain_lock, retain_lock_thread) = hold_store_lock(store.clone());
    let retain_task = {
        let retain_clone = Arc::clone(&retain);
        tokio::spawn(async move {
            retain_clone
                .execute(
                    make_invocation(
                        MEMORY_RETAIN_TOOL_ID,
                        serde_json::json!({
                            "content": "Must never commit when cancelled",
                            "scope": "project"
                        }),
                    ),
                    retain_ctx,
                )
                .await
        })
    };
    progress_notify.notified().await;
    cancel_tx.send(true).expect("signal retain cancel");
    release_retain_lock
        .send(())
        .expect("release retain store lock");
    retain_lock_thread.join().expect("join retain lock thread");

    let retain_result = retain_task.await.expect("join retain task");
    assert!(matches!(retain_result, Err(SdkError::Cancelled(_))));
    assert_eq!(
        store
            .scope_counts(scopes.project_scope().expect("project"))
            .expect("scope counts")
            .episodic_memory,
        0
    );

    let retained = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Original immutable text before cancelled edit",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain baseline entry");
    let entry_id = retained.details_json["id"]
        .as_str()
        .expect("entry id")
        .to_owned();

    let edit_notify = Arc::new(tokio::sync::Notify::new());
    let (edit_cancel_tx, edit_cancel_signal) = CancelSignal::channel();
    let edit_ctx = ToolExecutionContext {
        host_caps: Arc::new(DenyAllHostCapProxy::new("cancel edit test")),
        progress: ProgressReporter::new(
            LogicalCallId::new(8),
            Arc::new(NotifyProgressSink {
                notified: Arc::clone(&edit_notify),
            }),
        ),
        cancel: edit_cancel_signal,
        earlier_settled: oms_sdk::EarlierSettled::default(),
    };

    let (release_edit_lock, edit_lock_thread) = hold_store_lock(store.clone());
    let edit_task = {
        let edit_clone = Arc::clone(&edit);
        let id_clone = entry_id.clone();
        tokio::spawn(async move {
            edit_clone
                .execute(
                    make_invocation(
                        MEMORY_EDIT_TOOL_ID,
                        serde_json::json!({
                            "op": "update",
                            "id": id_clone,
                            "content": "Overwritten text that must never commit"
                        }),
                    ),
                    edit_ctx,
                )
                .await
        })
    };
    edit_notify.notified().await;
    edit_cancel_tx.send(true).expect("signal edit cancel");
    release_edit_lock.send(()).expect("release edit store lock");
    edit_lock_thread.join().expect("join edit lock thread");

    let edit_result = edit_task.await.expect("join edit task");
    assert!(matches!(edit_result, Err(SdkError::Cancelled(_))));
    let stored = store
        .get_episode(&entry_id)
        .expect("get baseline episode")
        .expect("episode exists");
    assert_eq!(
        stored.content,
        "Original immutable text before cancelled edit"
    );
}

#[tokio::test]
async fn memory_edit_content_update_detaches_explicit_retained_belief_and_accepts_replacement_belief()
 {
    let proxy = Arc::new(RecordingFsHostCapProxy::new().with_file(
        "ws",
        "infra/deploy.toml",
        b"region = \"eu-west-1\"\n".to_vec(),
    ));
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("explicit-belief-edit");
    let skey = scope_key(scopes.project_scope().expect("project"));
    let tools = mnemopi_tools(store.clone(), scopes.clone(), noop_redactor());
    let recall = &tools[0];
    let retain = &tools[1];
    let reflect = &tools[2];
    let edit = &tools[3];

    // 1. Retain memory with explicit belief `deploy:region = eu-west-1` and verified evidence.
    let retained = retain
        .execute(
            make_invocation_with_fs_grant(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "We deploy to eu-west-1.",
                    "scope": "project",
                    "evidence_path": "infra/deploy.toml",
                    "belief": {
                        "subject": "deploy",
                        "predicate": "region",
                        "value": "eu-west-1"
                    }
                }),
                "ws",
            ),
            make_ctx_with_proxy(
                Arc::clone(&proxy) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .expect("retain with explicit belief and evidence");
    let ep1_id = retained.details_json["id"]
        .as_str()
        .expect("ep1 id")
        .to_owned();

    // 2. Updating content without a replacement belief detaches `deploy:region = eu-west-1`
    //    and removes stale `belief_claim_key`/`evidence_*` metadata.
    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "update",
                "id": ep1_id,
                "content": "We deploy to ap-south-1."
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("update content");

    let ep1_after = store
        .get_episode(&ep1_id)
        .expect("get ep1")
        .expect("ep1 exists");
    assert!(ep1_after.metadata.get("belief_claim_key").is_none());
    assert!(ep1_after.metadata.get("evidence_path").is_none());
    assert!(ep1_after.metadata.get("evidence_digest").is_none());
    assert!(ep1_after.metadata.get("evidence_bytes").is_none());

    let reflected_after = reflect
        .execute(
            make_invocation(
                MEMORY_REFLECT_TOOL_ID,
                serde_json::json!({ "query": "ap-south-1", "scope": "project" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("reflect after content update");
    assert_eq!(
        reflected_after.details_json["active_beliefs"]
            .as_array()
            .expect("active beliefs")
            .len(),
        0,
        "stale eu-west-1 belief must be detached when content changes"
    );

    // 3. Retaining a second memory with `deploy:region = ap-south-1` must NOT contradict ep1.
    retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Production deploys in ap-south-1.",
                    "scope": "project",
                    "belief": {
                        "subject": "deploy",
                        "predicate": "region",
                        "value": "ap-south-1"
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain second ap-south-1 belief");

    let recalled = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({ "query": "deploy ap-south-1", "scope": "project" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall after second retain");
    let recalled_ids: Vec<&str> = recalled.details_json["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|item| item["id"].as_str().expect("id"))
        .collect();
    assert!(
        recalled_ids.contains(&ep1_id.as_str()),
        "updated ep1 must remain recallable instead of being contradicted: {recalled_ids:?}"
    );

    // 4. `memory_edit` update WITH optional `belief` records an Inferred belief with empty digest,
    //    and rejects `belief` without `content` or on `forget`/`invalidate`.
    let with_belief = edit
        .execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "update",
                    "id": ep1_id,
                    "content": "We now deploy to eu-central-1.",
                    "belief": {
                        "subject": "deploy",
                        "predicate": "region",
                        "value": "eu-central-1",
                        "is_correction": true
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("update with replacement belief");
    assert_eq!(
        with_belief.details_json["belief"]["belief"]["stance"],
        "eu-central-1"
    );
    assert_eq!(
        with_belief.details_json["belief"]["belief"]["authority"],
        "inferred"
    );
    assert_eq!(
        with_belief.details_json["belief"]["belief"]["evidence_digest"],
        ""
    );
    let ep1_with_belief = store
        .get_episode(&ep1_id)
        .expect("get ep1")
        .expect("ep1 exists");
    assert_eq!(
        ep1_with_belief.metadata["belief_claim_key"],
        "deploy:region"
    );

    for bad_args in [
        serde_json::json!({
            "op": "update",
            "id": ep1_id,
            "importance": 0.9,
            "belief": { "subject": "a", "predicate": "b", "value": "c" }
        }),
        serde_json::json!({
            "op": "forget",
            "id": ep1_id,
            "belief": { "subject": "a", "predicate": "b", "value": "c" }
        }),
        serde_json::json!({
            "op": "invalidate",
            "id": ep1_id,
            "belief": { "subject": "a", "predicate": "b", "value": "c" }
        }),
    ] {
        assert!(matches!(
            edit.execute(
                make_invocation(MEMORY_EDIT_TOOL_ID, bad_args),
                make_ctx(CancelSignal::never()),
            )
            .await,
            Err(SdkError::InvalidArgument(_))
        ));
    }

    let active_beliefs = {
        let conn = store.lock().expect("lock");
        oms_memory_mnemopi::BeliefLedger::list_active_beliefs(&conn, &skey)
            .expect("list active beliefs")
    };
    assert_eq!(active_beliefs.len(), 1);
    assert_eq!(active_beliefs[0].stance, "eu-central-1");
    assert_eq!(active_beliefs[0].authority, BeliefAuthority::Inferred);
}

#[tokio::test]
async fn memory_edit_importance_only_update_preserves_consolidated_blob_and_custom_embedding() {
    let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
    let scope = project_scope("importance-only-preserve");
    let scopes = MemoryToolScopes::from_context_scope(scope.clone()).expect("project scope");
    let skey = scope_key(&scope);

    let mut custom_embedding = vec![0.0_f32; oms_memory_mnemopi::DEFAULT_EMBEDDING_DIM];
    custom_embedding[0] = 1.0;
    let mut wm = WorkingMemoryInput::new(&skey, "sess-1", "I always want British spelling");
    wm.embedding = Some(custom_embedding.clone());
    mem.retain_working(wm).expect("retain working");
    let report = mem.consolidate(&scope).expect("consolidate");
    let ep_id = report.promoted_episode_ids[0].clone();

    let tools = mem.tools(scopes, noop_redactor());
    let edit = &tools[3];
    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "update",
                "id": ep_id,
                "importance": 0.95,
                "reason": "User repeated preference"
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("importance-only edit");

    let ep = mem
        .store()
        .get_episode(&ep_id)
        .expect("get episode")
        .expect("episode exists");
    assert!((ep.importance - 0.95).abs() < 1e-6);
    assert_eq!(
        ep.embedding, custom_embedding,
        "importance-only update must preserve custom embedding"
    );
    let blob = mem
        .store()
        .load_contribution_bytes(&ep.blob_ref)
        .expect("load blob");
    assert_eq!(
        String::from_utf8(blob).expect("utf8"),
        "I always want British spelling",
        "importance-only update must NOT prepend assistant attribution to a user-consolidated memory"
    );
}

#[tokio::test]
async fn memory_reflect_returns_empty_when_no_episode_matches_query() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("reflect-empty");
    let skey = scope_key(scopes.project_scope().expect("project"));
    let tools = mnemopi_tools(store.clone(), scopes, noop_redactor());
    let retain = &tools[1];
    let reflect = &tools[2];

    let retained = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "ServiceAlpha depends on DatabaseBeta",
                    "scope": "project",
                    "belief": {
                        "subject": "ServiceAlpha",
                        "predicate": "engine",
                        "value": "DatabaseBeta"
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain memory");
    let ep_id = retained.details_json["id"]
        .as_str()
        .expect("ep id")
        .to_owned();
    for idx in 0_u32..30 {
        store
            .insert_triple(
                &skey,
                &ep_id,
                &format!("Node{idx}"),
                "uses",
                &format!("Dep{idx}"),
                1.0,
            )
            .expect("insert triple");
    }

    let reflected = reflect
        .execute(
            make_invocation(
                MEMORY_REFLECT_TOOL_ID,
                serde_json::json!({
                    "query": "xylophone",
                    "scope": "project",
                    "include_belief_history": true
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("reflect unrelated query");
    assert_eq!(
        first_text(&reflected),
        "No relevant information found to reflect on."
    );
    assert_eq!(
        reflected.details_json["episodes"]
            .as_array()
            .expect("episodes")
            .len(),
        0
    );
    assert_eq!(
        reflected.details_json["active_beliefs"]
            .as_array()
            .expect("active_beliefs")
            .len(),
        0
    );
    assert_eq!(
        reflected.details_json["historical_beliefs"]
            .as_array()
            .expect("historical_beliefs")
            .len(),
        0
    );
    assert_eq!(
        reflected.details_json["triples"]
            .as_array()
            .expect("triples")
            .len(),
        0
    );
}

#[tokio::test]
async fn memory_recall_graph_voice_traverses_untagged_bridge_to_reach_tagged_episode() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("graph-bridge-tag");
    let skey = scope_key(scopes.project_scope().expect("project"));
    let tools = mnemopi_tools(store.clone(), scopes, noop_redactor());
    let recall = &tools[0];
    let retain = &tools[1];

    // Bridge memory is untagged; target memory carries tag `infra`.
    let bridge = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Alice mentors Bob",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain bridge");
    let bridge_id = bridge.details_json["id"]
        .as_str()
        .expect("bridge id")
        .to_owned();
    store
        .insert_triple(&skey, &bridge_id, "Alice", "mentors", "Bob", 1.0)
        .expect("insert bridge triple");

    let target = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Bob maintains kubernetes",
                    "scope": "project",
                    "tags": ["infra"]
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain target");
    let target_id = target.details_json["id"]
        .as_str()
        .expect("target id")
        .to_owned();
    store
        .insert_triple(&skey, &target_id, "Bob", "maintains", "kubernetes", 1.0)
        .expect("insert target triple");

    let recalled = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({
                    "query": "Alice",
                    "scope": "project",
                    "tags": ["infra"]
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("graph-bridged tagged recall");
    let hit_ids: Vec<&str> = recalled.details_json["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|item| item["id"].as_str().expect("id"))
        .collect();
    assert_eq!(hit_ids, vec![target_id.as_str()]);
}

#[tokio::test]
async fn memory_retain_records_extracted_functional_beliefs_with_inferred_authority() {
    let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
    let scope = project_scope("retain-extracted-belief");
    let scopes = MemoryToolScopes::from_context_scope(scope.clone()).expect("project scope");
    let skey = scope_key(&scope);

    mem.retain_working(WorkingMemoryInput::new(&skey, "sess-1", "editor is vim"))
        .expect("retain working vim");
    mem.consolidate(&scope).expect("consolidate vim");

    let tools = mem.tools(scopes, noop_redactor());
    let retain = &tools[1];
    retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "editor is emacs",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain emacs");

    let beliefs = mem.list_beliefs(&skey).expect("list beliefs");
    assert_eq!(beliefs.len(), 2);
    assert!(
        beliefs.iter().any(|belief| {
            belief.stance == "vim"
                && belief.status == oms_memory_mnemopi::BeliefStatus::Contradicted
        }),
        "retaining conflicting prose claim must immediately contradict prior active belief: {beliefs:?}"
    );
    assert!(
        beliefs.iter().any(|belief| {
            belief.stance == "emacs"
                && belief.status == oms_memory_mnemopi::BeliefStatus::Active
                && belief.authority == BeliefAuthority::Inferred
                && belief.evidence_digest.is_empty()
        }),
        "derived belief from memory_retain must be Active with Inferred authority and empty digest: {beliefs:?}"
    );
}

#[tokio::test]
async fn memory_uri_omits_audit_trail_from_lists_and_places_content_before_metadata_on_entry() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("uri-audit-bounds");
    let tools = mnemopi_tools(store.clone(), scopes.clone(), noop_redactor());
    let retain = &tools[1];
    let edit = &tools[3];

    let sentinel_content = "SENTINEL_PRIMARY_MEMORY_BODY_MUST_APPEAR_BEFORE_METADATA";
    let retained = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": sentinel_content,
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain entry");
    let ep_id = retained.details_json["id"]
        .as_str()
        .expect("ep id")
        .to_owned();

    let long_reason = "R".repeat(950);
    for step in 0..AUDIT_TRAIL_CAP {
        let importance = 0.2 + (f64::from(u16::try_from(step % 70).unwrap()) * 0.01);
        edit.execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "update",
                    "id": ep_id,
                    "importance": importance,
                    "reason": long_reason
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("audit trail update");
    }

    // List URI must omit `audit_trail` so `entries` stays compact.
    let recent = resolve_memory_uri(&store, &scopes, "memory://scope/project/recent?limit=5")
        .expect("recent uri");
    assert_eq!(recent.entries.len(), 1);
    assert!(
        recent.entries[0].metadata.get("audit_trail").is_none(),
        "list URI must omit audit_trail from entry metadata"
    );
    let serialized_entries =
        serde_json::to_string(&recent.entries).expect("serialize recent entries");
    assert!(
        serialized_entries.len() < 4096,
        "list URI entries payload bloated to {} bytes",
        serialized_entries.len()
    );

    // Entry URI must render content BEFORE metadata so long audit trails never crowd it out.
    let entry_doc =
        resolve_memory_uri(&store, &scopes, &format!("memory://entry/{ep_id}")).expect("entry uri");
    assert!(
        entry_doc.text.contains(sentinel_content),
        "memory://entry/<id> text must preserve full content before truncating metadata"
    );
    let content_pos = entry_doc.text.find(sentinel_content).expect("content pos");
    let metadata_pos = entry_doc.text.find("metadata: ").expect("metadata pos");
    assert!(
        content_pos < metadata_pos,
        "content must precede metadata in memory://entry/<id> text"
    );
}

#[tokio::test]
async fn memory_edit_belief_only_update_preserves_prose_beliefs_and_replaces_only_prior_explicit_belief()
 {
    let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
    let scope = project_scope("belief-only-edit-scoped");
    let scopes = MemoryToolScopes::from_context_scope(scope.clone()).expect("project scope");
    let skey = scope_key(&scope);

    // 1. Consolidate a user prose memory ("editor is vim").
    mem.retain_working(WorkingMemoryInput::new(&skey, "sess-1", "editor is vim"))
        .expect("retain working vim");
    let report = mem.consolidate(&scope).expect("consolidate vim");
    let vim_id = report.promoted_episode_ids[0].clone();

    let tools = mem.tools(scopes, noop_redactor());
    let recall = &tools[0];
    let retain = &tools[1];
    let reflect = &tools[2];
    let edit = &tools[3];

    // Attach an unrelated explicit belief with unchanged content: prose belief `editor:is = vim`
    // MUST remain active with User authority and its original evidence digest!
    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "update",
                "id": vim_id,
                "content": "editor is vim",
                "belief": {
                    "subject": "editor",
                    "predicate": "theme",
                    "value": "dark"
                },
                "reason": "Record editor theme without changing prose claim"
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("attach unrelated belief with unchanged content");

    let beliefs_after_attach = mem.list_beliefs(&skey).expect("list beliefs");
    assert_eq!(beliefs_after_attach.len(), 2);
    assert!(
        beliefs_after_attach.iter().any(|belief| {
            belief.claim_key == "editor:is"
                && belief.stance == "vim"
                && belief.status == oms_memory_mnemopi::BeliefStatus::Active
                && belief.authority == BeliefAuthority::User
                && !belief.evidence_digest.is_empty()
        }),
        "prose-derived User belief `editor:is = vim` must survive unchanged-content belief edit: {beliefs_after_attach:?}"
    );
    assert!(
        beliefs_after_attach.iter().any(|belief| {
            belief.claim_key == "editor:theme"
                && belief.stance == "dark"
                && belief.status == oms_memory_mnemopi::BeliefStatus::Active
                && belief.authority == BeliefAuthority::Inferred
        }),
        "explicit belief `editor:theme = dark` must be Active: {beliefs_after_attach:?}"
    );

    // Retaining conflicting "editor is emacs" must contradict `vim` so recall returns only `emacs`.
    let emacs_out = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "editor is emacs",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain emacs");
    let emacs_id = emacs_out.details_json["id"]
        .as_str()
        .expect("emacs id")
        .to_owned();

    let recalled = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({
                    "query": "editor",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall editor");
    let hit_ids: Vec<&str> = recalled.details_json["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|item| item["id"].as_str().expect("id"))
        .collect();
    assert_eq!(
        hit_ids,
        vec![emacs_id.as_str()],
        "contradicted vim entry must be suppressed once emacs supersedes preserved editor:is belief"
    );

    // 2. Updating an explicit belief on unchanged content replaces ONLY that explicit belief,
    // fact, and triple (leaving no stale `us-east-1` triple or belief).
    let deploy_out = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Deployment topology notes for gateway cluster",
                    "scope": "project",
                    "belief": {
                        "subject": "deploy",
                        "predicate": "region",
                        "value": "us-east-1"
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain deploy region");
    let deploy_id = deploy_out.details_json["id"]
        .as_str()
        .expect("deploy id")
        .to_owned();

    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "update",
                "id": deploy_id,
                "content": "Deployment topology notes for gateway cluster",
                "belief": {
                    "subject": "deploy",
                    "predicate": "region",
                    "value": "eu-central-1"
                },
                "reason": "Fix region belief without changing prose"
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("update deploy region belief");

    let deploy_beliefs: Vec<_> = mem
        .list_beliefs(&skey)
        .expect("list beliefs")
        .into_iter()
        .filter(|belief| belief.claim_key == "deploy:region")
        .collect();
    assert_eq!(deploy_beliefs.len(), 1);
    assert_eq!(deploy_beliefs[0].stance, "eu-central-1");
    assert_eq!(
        deploy_beliefs[0].status,
        oms_memory_mnemopi::BeliefStatus::Active
    );

    let reflected = reflect
        .execute(
            make_invocation(
                MEMORY_REFLECT_TOOL_ID,
                serde_json::json!({
                    "query": "deploy region topology",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("reflect deploy");
    let reflected_text = first_text(&reflected);
    assert!(
        reflected_text.contains("eu-central-1"),
        "reflect must show updated deploy region: {reflected_text}"
    );
    assert!(
        !reflected_text.contains("us-east-1"),
        "reflect must NOT retain stale deploy:region triple or belief: {reflected_text}"
    );

    // 3. Switching to a different explicit claim_key on unchanged content removes the old
    // explicit `deploy:region` belief/triple and records `deploy:tier = prod`.
    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "update",
                "id": deploy_id,
                "content": "Deployment topology notes for gateway cluster",
                "belief": {
                    "subject": "deploy",
                    "predicate": "tier",
                    "value": "prod"
                },
                "reason": "Reclassify explicit belief slot"
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("switch explicit claim key");

    let after_switch = mem.list_beliefs(&skey).expect("list beliefs after switch");
    assert!(
        !after_switch
            .iter()
            .any(|belief| belief.claim_key == "deploy:region"),
        "old explicit claim_key deploy:region must be removed on slot switch: {after_switch:?}"
    );
    assert!(
        after_switch.iter().any(|belief| {
            belief.claim_key == "deploy:tier"
                && belief.stance == "prod"
                && belief.status == oms_memory_mnemopi::BeliefStatus::Active
        }),
        "new explicit belief deploy:tier = prod must be Active: {after_switch:?}"
    );
}

#[tokio::test]
async fn memory_retain_and_memory_edit_share_relation_belief_indexing_and_schema_without_duplicate_triples()
 {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("unified-indexing-schema");
    let skey = scope_key(scopes.project_scope().expect("project"));
    let tools = mnemopi_tools(store.clone(), scopes, noop_redactor());
    let retain = &tools[1];
    let reflect = &tools[2];
    let edit = &tools[3];

    // Both tools must expose the exact same canonical `belief` JSON schema including the `:` rule.
    let retain_belief_schema = &retain.descriptor().input_schema_json["properties"]["belief"];
    let edit_belief_schema = &edit.descriptor().input_schema_json["properties"]["belief"];
    assert_eq!(retain_belief_schema, edit_belief_schema);
    let pred_desc = retain_belief_schema["properties"]["predicate"]["description"]
        .as_str()
        .expect("predicate description");
    assert!(
        pred_desc.contains(':'),
        "belief.predicate schema description must document colon restriction: {pred_desc}"
    );

    // `memory_retain` with matching prose + explicit belief must store the triple exactly once.
    retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Alice mentors Bob",
                    "scope": "project",
                    "belief": {
                        "subject": "Alice",
                        "predicate": "mentors",
                        "value": "Bob"
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain Alice mentors Bob");

    // `memory_edit` with matching prose + explicit belief must also store the triple exactly once.
    let seed = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Initial draft note",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain seed");
    let seed_id = seed.details_json["id"]
        .as_str()
        .expect("seed id")
        .to_owned();

    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "update",
                "id": seed_id,
                "content": "Carol mentors Dave",
                "belief": {
                    "subject": "Carol",
                    "predicate": "mentors",
                    "value": "Dave"
                },
                "reason": "Replace draft with verified mentorship relation"
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("edit to Carol mentors Dave");

    let triples = store.list_triples(&skey).expect("list triples");
    let alice_count = triples
        .iter()
        .filter(|triple| {
            triple.subject.eq_ignore_ascii_case("alice")
                && triple.predicate.eq_ignore_ascii_case("mentors")
                && triple.object.eq_ignore_ascii_case("bob")
        })
        .count();
    let carol_count = triples
        .iter()
        .filter(|triple| {
            triple.subject.eq_ignore_ascii_case("carol")
                && triple.predicate.eq_ignore_ascii_case("mentors")
                && triple.object.eq_ignore_ascii_case("dave")
        })
        .count();
    assert_eq!(
        alice_count, 1,
        "memory_retain must not duplicate matching explicit+prose triple: {triples:?}"
    );
    assert_eq!(
        carol_count, 1,
        "memory_edit must not duplicate matching explicit+prose triple: {triples:?}"
    );

    let reflected_carol = reflect
        .execute(
            make_invocation(
                MEMORY_REFLECT_TOOL_ID,
                serde_json::json!({
                    "query": "Carol",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("reflect Carol");
    let reflected_triples = reflected_carol.details_json["triples"]
        .as_array()
        .expect("triples");
    assert_eq!(reflected_triples.len(), 1);
    assert_eq!(reflected_triples[0]["triple"]["subject"], "Carol");
    assert_eq!(reflected_triples[0]["triple"]["predicate"], "mentors");
    assert_eq!(reflected_triples[0]["triple"]["object"], "Dave");
}

#[tokio::test]
async fn belief_confirmation_preserves_stronger_authority_and_evidence_digest() {
    let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
    let scope = project_scope("confirmation-preserves-provenance");
    let scopes = MemoryToolScopes::from_context_scope(scope.clone()).expect("project scope");
    let skey = scope_key(&scope);

    // 1. Consolidate user claim ("editor is vim") -> User authority + SHA-256 digest.
    mem.retain_working(WorkingMemoryInput::new(&skey, "sess-1", "editor is vim"))
        .expect("retain working vim");
    mem.consolidate(&scope).expect("consolidate vim");

    let initial_beliefs = mem.list_beliefs(&skey).expect("initial beliefs");
    assert_eq!(initial_beliefs.len(), 1);
    assert_eq!(initial_beliefs[0].authority, BeliefAuthority::User);
    let original_digest = initial_beliefs[0].evidence_digest.clone();
    assert_ne!(original_digest, "");
    let initial_confidence = initial_beliefs[0].confidence;

    // 2. Confirm the exact same claim via `memory_retain` (Inferred, empty digest).
    let tools = mem.tools(scopes, noop_redactor());
    let retain = &tools[1];
    let edit = &tools[3];
    let retained = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "editor is vim",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain confirming vim");
    let retained_id = retained.details_json["id"]
        .as_str()
        .expect("retained id")
        .to_owned();

    let after_confirm = mem.list_beliefs(&skey).expect("beliefs after confirm");
    assert_eq!(after_confirm.len(), 1);
    assert_eq!(after_confirm[0].authority, BeliefAuthority::User);
    assert_eq!(after_confirm[0].evidence_digest, original_digest);
    assert!(
        after_confirm[0].confidence > initial_confidence,
        "confirming observation should reinforce confidence while keeping User authority"
    );

    // 3. Forgetting the confirming `memory_retain` entry preserves the User belief and digest.
    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "forget",
                "id": retained_id,
                "reason": "Drop duplicate assistant note"
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("forget confirming entry");

    let after_forget = mem.list_beliefs(&skey).expect("beliefs after forget");
    assert_eq!(after_forget.len(), 1);
    assert_eq!(
        after_forget[0].status,
        oms_memory_mnemopi::BeliefStatus::Active
    );
    assert_eq!(after_forget[0].authority, BeliefAuthority::User);
    assert_eq!(after_forget[0].evidence_digest, original_digest);
}

#[tokio::test]
async fn forgetting_or_rewriting_contradicting_memory_reactivates_replaced_live_belief() {
    let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
    let scope = project_scope("reactivate-replaced-belief");
    let scopes = MemoryToolScopes::from_context_scope(scope.clone()).expect("project scope");
    let skey = scope_key(&scope);

    // 1. Consolidate initial claim ("editor is vim").
    mem.retain_working(WorkingMemoryInput::new(&skey, "sess-1", "editor is vim"))
        .expect("retain working vim");
    let report = mem.consolidate(&scope).expect("consolidate vim");
    let vim_id = report.promoted_episode_ids[0].clone();

    let tools = mem.tools(scopes, noop_redactor());
    let recall = &tools[0];
    let retain = &tools[1];
    let edit = &tools[3];

    // 2. Retain conflicting claim ("editor is emacs") -> vim becomes Contradicted & suppressed.
    let emacs_out = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "editor is emacs",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain emacs");
    let emacs_id = emacs_out.details_json["id"]
        .as_str()
        .expect("emacs id")
        .to_owned();

    let recalled_while_contradicted = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({
                    "query": "editor",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall while contradicted");
    let ids_while_contradicted: Vec<&str> = recalled_while_contradicted.details_json["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|item| item["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ids_while_contradicted, vec![emacs_id.as_str()]);

    // 3. Forget the mistaken `emacs` entry -> `vim` must reactivate to Active and be recallable!
    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "forget",
                "id": emacs_id,
                "reason": "Mistaken note about emacs"
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("forget emacs");

    let beliefs_after_forget = mem.list_beliefs(&skey).expect("beliefs after forget");
    assert_eq!(beliefs_after_forget.len(), 1);
    assert_eq!(beliefs_after_forget[0].stance, "vim");
    assert_eq!(
        beliefs_after_forget[0].status,
        oms_memory_mnemopi::BeliefStatus::Active
    );
    assert_eq!(beliefs_after_forget[0].superseded_by, None);

    let recalled_after_forget = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({
                    "query": "editor",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall after forget");
    let ids_after_forget: Vec<&str> = recalled_after_forget.details_json["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|item| item["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ids_after_forget, vec![vim_id.as_str()]);

    // 4. Retain another contradicting entry ("editor is helix") and then rewrite its topic to
    // "database is postgres" -> `vim` must reactivate again!
    let helix_out = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "editor is helix",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain helix");
    let helix_id = helix_out.details_json["id"]
        .as_str()
        .expect("helix id")
        .to_owned();

    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "update",
                "id": helix_id,
                "content": "database is postgres",
                "reason": "Fix misfiled note topic"
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("rewrite helix to database");

    let beliefs_after_rewrite = mem.list_beliefs(&skey).expect("beliefs after rewrite");
    assert!(
        beliefs_after_rewrite.iter().any(|belief| {
            belief.claim_key == "editor:is"
                && belief.stance == "vim"
                && belief.status == oms_memory_mnemopi::BeliefStatus::Active
                && belief.superseded_by.is_none()
        }),
        "rewriting contradicting memory to another topic must reactivate vim: {beliefs_after_rewrite:?}"
    );
    assert!(
        beliefs_after_rewrite.iter().any(|belief| {
            belief.claim_key == "database:is"
                && belief.stance == "postgres"
                && belief.status == oms_memory_mnemopi::BeliefStatus::Active
        }),
        "rewritten memory must record its new belief: {beliefs_after_rewrite:?}"
    );

    let recalled_after_rewrite = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({
                    "query": "editor",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall after rewrite");
    let ids_after_rewrite: Vec<&str> = recalled_after_rewrite.details_json["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|item| item["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ids_after_rewrite, vec![vim_id.as_str()]);

    // 5. If the replaced belief's episode was already invalidated (row remains in belief_ledger
    // with `invalidated = 1`), forgetting the replacing memory must NOT reactivate the dead belief.
    let nano_out = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "editor is nano",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain nano");
    let nano_id = nano_out.details_json["id"]
        .as_str()
        .expect("nano id")
        .to_owned();

    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "invalidate",
                "id": vim_id,
                "reason": "Invalidate old vim memory before forgetting nano"
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("invalidate vim");

    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "forget",
                "id": nano_id,
                "reason": "Delete nano memory next"
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("forget nano");

    let active_editor_beliefs: Vec<_> = mem
        .list_beliefs(&skey)
        .expect("list beliefs")
        .into_iter()
        .filter(|belief| {
            belief.claim_key == "editor:is"
                && belief.status == oms_memory_mnemopi::BeliefStatus::Active
        })
        .collect();
    assert_eq!(
        active_editor_beliefs,
        [] as [oms_memory_mnemopi::BeliefRecord; 0]
    );
}

/// A forgotten entry keeps its audit trail, but nothing that describes its text.
#[tokio::test]
async fn memory_edit_forget_removes_text_and_context_and_keeps_audit_trail() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scopes = project_scopes("forget-metadata");
    let retain = MemoryRetainTool::new(store.clone(), scopes.clone(), noop_redactor());
    let edit = MemoryEditTool::new(store.clone(), scopes, noop_redactor());
    let retained = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "The vault code is 4711",
                    "scope": "project",
                    "tags": ["vault"],
                    "context": "The user read 4711 aloud",
                    "belief": { "subject": "vault", "predicate": "code", "value": "4711" }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain entry");
    let id = retained.details_json["id"].as_str().expect("id").to_owned();

    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({ "op": "forget", "id": id, "reason": "User asked" }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("forget entry");

    let entry = store
        .get_episode(&id)
        .expect("read entry")
        .expect("a forgotten entry stays");
    assert_eq!(entry.content, "");
    let metadata = entry.metadata.as_object().expect("metadata object");
    let keys: Vec<&str> = metadata.keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        [
            "audit_trail",
            "branch_id",
            "forget_reason",
            "forgotten_at_ms",
            "session_id"
        ]
    );
    assert_eq!(metadata["audit_trail"][0]["action"], "forget");
    assert_eq!(metadata["audit_trail"][0]["reason"], "User asked");
}

/// The size limit of one grant must not apply to a file that only another grant covers.
#[tokio::test]
async fn memory_retain_reads_evidence_with_the_limit_of_the_covering_grant() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let retain = MemoryRetainTool::new(store, project_scopes("evidence-grants"), noop_redactor());
    let proxy = Arc::new(RecordingFsHostCapProxy::new().with_file(
        "ws",
        "src/lib.rs",
        b"pub mod recall;\n".to_vec(),
    ));
    let mut invocation = make_invocation(
        MEMORY_RETAIN_TOOL_ID,
        serde_json::json!({
            "content": "Recall is a module",
            "scope": "project",
            "evidence_path": "src/lib.rs"
        }),
    );
    invocation.granted_capabilities = vec![
        fs_read_grant("ws", Some("docs"), Some(4)),
        fs_read_grant("ws", Some("src"), Some(1024)),
    ];

    let output = retain
        .execute(
            invocation,
            make_ctx_with_proxy(proxy, CancelSignal::never()),
        )
        .await
        .expect("the second grant covers the file");
    assert_eq!(output.details_json["evidence"]["byte_size"], 16);
}

/// Lowercasing can make a tag longer. What `memory_retain` returns must be a valid filter.
#[tokio::test]
async fn memory_retain_checks_the_length_of_the_lowercase_tag() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let retain = MemoryRetainTool::new(store, project_scopes("long-tag"), noop_redactor());
    let tag = "\u{130}".repeat(32);
    let result = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({ "content": "Tagged", "scope": "project", "tags": [tag] }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await;
    assert!(
        matches!(result, Err(SdkError::InvalidArgument(_))),
        "{result:?}"
    );
}

/// The path is needed to read the file, but a secret in it is not stored or returned.
#[tokio::test]
async fn memory_retain_redacts_a_secret_in_the_evidence_path() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let retain = MemoryRetainTool::new(
        store.clone(),
        project_scopes("evidence-path-secret"),
        secret_redactor("sk-live-123"),
    );
    let path = "logs/sk-live-123.txt";
    let proxy = Arc::new(RecordingFsHostCapProxy::new().with_file(
        "ws",
        path,
        b"request failed\n".to_vec(),
    ));
    let output = retain
        .execute(
            make_invocation_with_fs_grant(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "The request failed",
                    "scope": "project",
                    "evidence_path": path
                }),
                "ws",
            ),
            make_ctx_with_proxy(proxy, CancelSignal::never()),
        )
        .await
        .expect("retain with evidence");

    let id = output.details_json["id"].as_str().expect("id");
    let stored = store
        .get_episode(id)
        .expect("read entry")
        .expect("entry exists");
    assert_eq!(
        stored.metadata["evidence_path"],
        "logs/[REDACTED:secret].txt"
    );
    assert!(!first_text(&output).contains("sk-live-123"));
    assert!(!output.details_json.to_string().contains("sk-live-123"));
}

/// `top_k` is a limit for each scope, as the description of the tool says.
#[tokio::test]
async fn memory_reflect_applies_top_k_to_each_scope() {
    let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
    let scope = project_scope("reflect-per-scope");
    for skey in [
        scope_key(&scope),
        scope_key(&ExecutionContextScope::UserGlobal),
    ] {
        mem.insert_episode(NewEpisodeInput::new(skey, "The zeppelin uses helium"))
            .expect("store memory");
    }
    let scopes = MemoryToolScopes::from_context_scope(scope).expect("project scope");
    let reflect = MemoryReflectTool::new(mem.store().clone(), scopes);
    let output = reflect
        .execute(
            make_invocation(
                MEMORY_REFLECT_TOOL_ID,
                serde_json::json!({ "query": "zeppelin", "scope": "both", "top_k": 1 }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("reflect");
    let episodes = output.details_json["episodes"]
        .as_array()
        .expect("episodes");
    assert_eq!(episodes.len(), 2);
    assert_eq!(output.details_json["truncated"], false);
}
