//! Integration tests for `oms-memory-mnemopi` agent-callable `oms_sdk::Tool` wrappers
//! (`memory_recall`, `memory_retain`, `memory_reflect`, `memory_edit`) and the `memory://`
//! internal URI reader.

use std::{fs, path::PathBuf, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, BlobRef, BranchId, CanonicalMessage, CapabilitySpec, ContentBlock,
    ContentDigest, ExecutionContextScope, IdempotencyKey, LogicalCallId, MessageRole, MountMode,
    RetentionRecord, RetentionStatus, SchedulingClass, SessionId, SpeculationClass, ToolInvocation,
    ToolOutput, ToolProgressUpdate, TurnId,
};
use oms_memory_mnemopi::{
    MAX_EVIDENCE_FILE_BYTES, MAX_MEMORY_URI_LEN, MAX_RECALL_TOP_K, MAX_URI_LIMIT,
    MAX_URI_OUTPUT_BYTES, MEMORY_EDIT_TOOL_ID, MEMORY_RECALL_TOOL_ID, MEMORY_REFLECT_TOOL_ID,
    MEMORY_RETAIN_TOOL_ID, MEMORY_STORE_HANDLE, MemoryEditTool, MemoryEntryId, MemoryRecallTool,
    MemoryReflectTool, MemoryRetainTool, MnemopiError, MnemopiMemorySystem, MnemopiStore,
    NewEpisodeInput, RecallOptions, WORKSPACE_ROOT_HANDLE, fact_voice, graph_voice, mnemopi_tools,
    parse_memory_uri, reflect as reflect_scope, resolve_memory_uri, resolve_memory_uri_for_scope,
    scope_key,
};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, MemorySystem, ProgressReporter, ProgressSink, SdkError,
    Tool, ToolExecutionContext,
};

struct TempWorkspace {
    dir: PathBuf,
}

impl TempWorkspace {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "oms-mnemopi-tools-{label}-{}",
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&dir).expect("create temp workspace");
        Self { dir }
    }

    fn path(&self) -> &PathBuf {
        &self.dir
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "best-effort temp directory cleanup in tests"
        )]
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn project_scope(label: &str) -> ExecutionContextScope {
    ExecutionContextScope::Project {
        project_fingerprint: ContentDigest::sha256_of(label.as_bytes()),
        label: Some(label.to_owned()),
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

fn make_ctx(cancel: CancelSignal) -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps: Arc::new(DenyAllHostCapProxy::new("unit test proxy")),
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
    let ws = TempWorkspace::new("descriptors");
    let mem = MnemopiMemorySystem::open_in_memory().expect("open in-memory mnemopi");
    let scope = project_scope("descriptor-check");

    let tools = mem.tools(ws.path(), scope.clone());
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

    // Also verify standalone helper returns the exact same set.
    let helper_tools = mnemopi_tools(mem.store().clone(), ws.path(), scope.clone());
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
            .any(|handle| handle.as_str() == MEMORY_STORE_HANDLE);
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
        MAX_RECALL_TOP_K
    );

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
            if root_handle.as_str() == WORKSPACE_ROOT_HANDLE
    )));

    // Least-privilege invocation capabilities on memory_retain:
    // Without evidence_path -> SessionAppend only.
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
    assert_eq!(
        no_ev_fp.read_resources,
        [] as [oms_contracts::ResourceHandleId; 0]
    );

    // With valid evidence_path -> narrow subpath FsRead + workspace-root read footprint.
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
        } if root_handle.as_str() == WORKSPACE_ROOT_HANDLE && subpath.as_str() == "docs/testing.md"
    ));
    let with_ev_fp = tools[1]
        .invocation_footprint(&with_ev_args)
        .expect("footprint with evidence_path");
    assert!(
        with_ev_fp
            .read_resources
            .iter()
            .any(|handle| handle.as_str() == WORKSPACE_ROOT_HANDLE)
    );

    // Pre-admission lexical rejection in invocation_capabilities (zero I/O!).
    let bad_ev_args = serde_json::json!({
        "content": "Escape attempt",
        "evidence_path": "../etc/passwd"
    });
    assert!(matches!(
        tools[1].invocation_capabilities(&bad_ev_args),
        Err(SdkError::InvalidArgument(_))
    ));
    let global_ev_args = serde_json::json!({
        "content": "Global with project evidence",
        "scope": "global",
        "evidence_path": "docs/testing.md"
    });
    assert!(matches!(
        tools[1].invocation_capabilities(&global_ev_args),
        Err(SdkError::InvalidArgument(_))
    ));

    let reflect_desc = tools[2].descriptor();
    assert_eq!(reflect_desc.scheduling_class, SchedulingClass::Read);
    assert_eq!(reflect_desc.approval_severity, ApprovalSeverity::Low);

    let edit_desc = tools[3].descriptor();
    assert_eq!(edit_desc.scheduling_class, SchedulingClass::Write);
    assert_eq!(edit_desc.approval_severity, ApprovalSeverity::Medium);
    assert_eq!(edit_desc.required_capabilities.len(), 2);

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

#[tokio::test]
async fn project_and_global_scopes_stay_isolated_across_recall_reflect_and_edit() {
    let ws = TempWorkspace::new("scope-isolation");
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope_alpha = project_scope("project-alpha");
    let scope_beta = project_scope("project-beta");

    let retain_alpha = MemoryRetainTool::new(store.clone(), ws.path(), scope_alpha.clone());
    let retain_beta = MemoryRetainTool::new(store.clone(), ws.path(), scope_beta.clone());
    let recall_alpha = MemoryRecallTool::new(store.clone(), scope_alpha.clone());
    let reflect_alpha = MemoryReflectTool::new(store.clone(), scope_alpha.clone());
    let edit_alpha = MemoryEditTool::new(store.clone(), scope_alpha.clone());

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

    // 1. project-only recall in Alpha sees ONLY alpha_id.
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

    // 2. global-only recall in Alpha sees ONLY global_id.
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

    // 3. `both` recall in Alpha sees alpha_id + global_id, NEVER beta_id!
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
    assert!(
        !both_ids.contains(&beta_id.as_str()),
        "project Alpha must never recall Project Beta's memories"
    );

    // 4. `memory_reflect` in Alpha never exposes Project Beta's episodes or beliefs.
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

    // 5. Cross-project `memory_edit` fails closed with NotFound!
    for op_payload in [
        serde_json::json!({ "op": "update", "id": beta_id, "content": "hijacked" }),
        serde_json::json!({ "op": "retract", "id": beta_id }),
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

    // Confirm Beta's entry remained completely untouched.
    let beta_row = store
        .get_episode(&beta_id)
        .expect("get beta")
        .expect("beta still exists");
    assert!(!beta_row.forgotten);
    assert!(!beta_row.invalidated);
    assert!(beta_row.content.contains("Beta cluster"));
}

#[tokio::test]
async fn memory_recall_enforces_top_k_bounds_and_salience_recency_tag_filters() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope = project_scope("filters");
    let skey = scope_key(&scope);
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

    let recall = MemoryRecallTool::new(store, scope);

    // Bounded top_k validation (`CS-37`).
    for bad_args in [
        serde_json::json!({ "query": "compiler", "top_k": 0 }),
        serde_json::json!({ "query": "compiler", "top_k": MAX_RECALL_TOP_K + 1 }),
        serde_json::json!({ "query": "   " }),
        serde_json::json!({ "query": "compiler", "min_salience": 1.5 }),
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

    // top_k = 1 returns at most 1 result.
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

    // min_salience = 0.8 excludes ep_fresh_low.
    let salient = recall
        .execute(
            make_invocation(
                MEMORY_RECALL_TOOL_ID,
                serde_json::json!({
                    "query": "Compiler benchmark latency",
                    "scope": "project",
                    "min_salience": 0.8
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("recall min_salience");
    let salient_ids: Vec<&str> = salient.details_json["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert!(!salient_ids.contains(&"ep_fresh_low"));
    assert!(salient_ids.contains(&"ep_fresh_high"));

    // max_age_days = 7.0 excludes ep_old_high (30 days old).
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

    // Tag filtering (case-insensitive).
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
async fn memory_retain_accepts_valid_workspace_evidence_and_computes_sha256_digest() {
    let ws = TempWorkspace::new("evidence-valid");
    let docs_dir = ws.path().join("docs");
    fs::create_dir_all(&docs_dir).expect("create docs dir");
    let evidence_bytes = b"# Architecture\nThe build uses cargo test --all-features.\n";
    fs::write(docs_dir.join("architecture.md"), evidence_bytes).expect("write evidence file");

    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope = project_scope("evidence-ok");
    let retain = MemoryRetainTool::new(store.clone(), ws.path(), scope.clone());

    let out = retain
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Project verification runs cargo test --all-features.",
                    "scope": "project",
                    "tags": ["Build", "CI", "build"],
                    "context": "Verified in docs/architecture.md",
                    "evidence_path": "docs/architecture.md",
                    "belief": {
                        "subject": "workspace",
                        "predicate": "test_command",
                        "value": "cargo test --all-features"
                    }
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain with valid evidence");

    let expected_digest = ContentDigest::sha256_of(evidence_bytes);
    assert_eq!(
        out.details_json["evidence"]["relative_path"],
        "docs/architecture.md"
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
        out.details_json["belief"]["belief"]["evidence_digest"],
        expected_digest.as_hex()
    );

    let ep_id = out.details_json["id"].as_str().unwrap();
    let episode = store
        .get_episode(ep_id)
        .expect("get stored episode")
        .expect("episode exists");
    assert_eq!(
        episode.metadata["evidence_path"],
        serde_json::json!("docs/architecture.md")
    );
    assert_eq!(
        episode.metadata["evidence_digest"],
        serde_json::json!(expected_digest.as_hex())
    );
}

#[tokio::test]
async fn memory_retain_rejects_traversal_absolute_sensitive_oversized_binary_and_global_evidence_paths()
 {
    let ws = TempWorkspace::new("evidence-reject");
    let outside = TempWorkspace::new("evidence-outside");

    let outside_file = outside.path().join("outside.txt");
    fs::write(&outside_file, b"outside secret").expect("write outside file");

    let inside_ok = ws.path().join("notes.txt");
    fs::write(&inside_ok, b"valid workspace file").expect("write notes.txt");

    fs::create_dir_all(ws.path().join("subdir")).expect("create subdir");
    fs::write(ws.path().join(".env"), b"API_KEY=demo").expect("write .env");
    fs::write(ws.path().join("secrets.json"), b"{}").expect("write secrets.json");
    fs::write(ws.path().join("cert.pem"), b"cert").expect("write cert.pem");
    fs::write(ws.path().join("binary.dat"), [0_u8, 159, 146, 150]).expect("write binary.dat");
    fs::write(
        ws.path().join("key_snippet.txt"),
        b"-----BEGIN RSA PRIVATE KEY-----\nabc\n",
    )
    .expect("write key_snippet.txt");
    let oversized = vec![b'a'; MAX_EVIDENCE_FILE_BYTES + 1];
    fs::write(ws.path().join("huge.txt"), &oversized).expect("write huge.txt");

    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope = project_scope("evidence-reject");
    let retain = MemoryRetainTool::new(store.clone(), ws.path(), scope.clone());

    let outside_abs = outside_file.to_string_lossy().into_owned();
    let inside_abs = inside_ok.to_string_lossy().into_owned();

    let rejected_cases = vec![
        ("project", "../outside.txt"),
        ("project", "subdir/../../outside.txt"),
        ("project", "/etc/passwd"),
        ("project", outside_abs.as_str()),
        ("project", inside_abs.as_str()),
        ("project", "~/notes.txt"),
        ("project", "subdir\\notes.txt"),
        ("project", "C:/Windows/win.ini"),
        ("project", ".env"),
        ("project", "secrets.json"),
        ("project", "cert.pem"),
        ("project", "missing.txt"),
        ("project", "subdir"),
        ("project", "binary.dat"),
        ("project", "key_snippet.txt"),
        ("project", "huge.txt"),
        ("global", "notes.txt"),
    ];

    for (target_scope, bad_path) in rejected_cases {
        let result = retain
            .execute(
                make_invocation(
                    MEMORY_RETAIN_TOOL_ID,
                    serde_json::json!({
                        "content": "Should never be persisted",
                        "scope": target_scope,
                        "evidence_path": bad_path
                    }),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await;
        assert!(
            matches!(result, Err(SdkError::InvalidArgument(_))),
            "expected InvalidArgument for scope={target_scope} evidence_path=`{bad_path}`, got {result:?}"
        );
    }

    // Fail-closed guarantee: ZERO rows persisted across any rejected retain call.
    let counts = store.scope_counts(&scope).expect("scope counts");
    assert_eq!(counts.episodic_memory, 0);
    let global_counts = store
        .scope_counts(&ExecutionContextScope::UserGlobal)
        .expect("global counts");
    assert_eq!(global_counts.episodic_memory, 0);
}

#[cfg(unix)]
#[tokio::test]
async fn memory_retain_rejects_symlinks_escaping_or_inside_workspace() {
    use std::os::unix::fs::symlink;

    let ws = TempWorkspace::new("evidence-symlink-ws");
    let outside = TempWorkspace::new("evidence-symlink-outside");

    let outside_file = outside.path().join("escaped.txt");
    fs::write(&outside_file, b"outside data").expect("write outside file");

    let inside_file = ws.path().join("legit.txt");
    fs::write(&inside_file, b"inside data").expect("write inside file");

    symlink(&outside_file, ws.path().join("escape_file.txt")).expect("create file escape symlink");
    symlink(outside.path(), ws.path().join("escape_dir")).expect("create dir escape symlink");
    symlink(
        ws.path().join("does_not_exist.txt"),
        ws.path().join("dangling.txt"),
    )
    .expect("create dangling symlink");
    symlink(&inside_file, ws.path().join("internal_link.txt")).expect("create internal symlink");

    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope = project_scope("symlink-reject");
    let retain = MemoryRetainTool::new(store.clone(), ws.path(), scope.clone());

    let outside_dir_text = outside.path().to_string_lossy().into_owned();
    let outside_file_text = outside_file.to_string_lossy().into_owned();
    let ws_dir_text = ws.path().to_string_lossy().into_owned();

    for link_path in [
        "escape_file.txt",
        "escape_dir/escaped.txt",
        "dangling.txt",
        "internal_link.txt",
    ] {
        let err = retain
            .execute(
                make_invocation(
                    MEMORY_RETAIN_TOOL_ID,
                    serde_json::json!({
                        "content": "Symlink evidence must fail closed",
                        "scope": "project",
                        "evidence_path": link_path
                    }),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await;
        match err {
            Err(SdkError::InvalidArgument(message)) => {
                assert!(
                    !message.contains(&outside_dir_text)
                        && !message.contains(&outside_file_text)
                        && !message.contains("escaped.txt")
                        && !message.contains(&ws_dir_text),
                    "symlink rejection for `{link_path}` must not leak canonical host or target paths: {message}"
                );
            }
            other => {
                panic!("symlink `{link_path}` must be rejected with InvalidArgument, got {other:?}")
            }
        }
    }

    assert_eq!(store.scope_counts(&scope).unwrap().episodic_memory, 0);
}

#[tokio::test]
async fn full_retain_recall_reflect_edit_round_trip_with_beliefs_and_audit_trail() {
    let ws = TempWorkspace::new("roundtrip");
    fs::write(ws.path().join("README.md"), b"Cache backend is Valkey.\n").expect("write README");

    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope = project_scope("roundtrip");
    let tools = mnemopi_tools(store.clone(), ws.path(), scope.clone());
    let recall = &tools[0];
    let retain = &tools[1];
    let reflect = &tools[2];
    let edit = &tools[3];

    // 1. Retain initial belief (Redis).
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

    // 2. Retain explicit correction (Valkey) with workspace evidence.
    let retain_new = retain
        .execute(
            make_invocation(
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
            ),
            make_ctx(CancelSignal::never()),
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

    // 3. Recall surfaces active Valkey entry and suppresses superseded Redis entry.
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

    // 4. Reflect synthesizes active Valkey belief and (when requested) superseded Redis history.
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
    assert_eq!(
        reflect_out.details_json["active_beliefs"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        reflect_out.details_json["historical_beliefs"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // 5. Inspect full entry via memory://entry/<id> before updating.
    let entry_uri = format!("memory://entry/{new_id}");
    let uri_doc = resolve_memory_uri(&store, &entry_uri).expect("resolve entry uri");
    assert_eq!(uri_doc.entries.len(), 1);
    assert!(uri_doc.text.contains("Valkey Sentinel"));

    // 6. Edit: Update content & importance with audit trail.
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
    assert_eq!(updated_out.details_json["action"], "update");
    assert_eq!(updated_out.details_json["audit_trail_len"], 1);
    assert_eq!(
        updated_out.details_json["audit_entry"]["reason"],
        "Added HA topology details"
    );
    assert_eq!(updated_out.details_json["audit_entry"]["session_id"], 42);
    assert_eq!(
        updated_out.details_json["audit_entry"]["logical_call_id"],
        7
    );

    // Updated content is immediately searchable via recall.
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

    // Retain replacement episode so we can test `invalidate` with `replacement_id`.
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

    // 7. Edit: Invalidate with replacement_id and audit trail.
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
    assert_eq!(inv_out.details_json["action"], "invalidate");
    assert_eq!(inv_out.details_json["invalidated"], true);
    assert_eq!(inv_out.details_json["audit_trail_len"], 2);

    let inv_row = store
        .get_episode(&new_id)
        .expect("get invalidated row")
        .expect("row exists");
    assert!(inv_row.invalidated);
    assert_eq!(
        inv_row.metadata["invalidation_reason"],
        "Superseded by Dragonfly migration"
    );
    assert_eq!(inv_row.metadata["replacement_id"], repl_id);
    assert_eq!(inv_row.metadata["audit_trail"].as_array().unwrap().len(), 2);

    // Cannot update an invalidated entry.
    let update_invalidated_err = edit
        .execute(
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
        .await;
    assert!(matches!(
        update_invalidated_err,
        Err(SdkError::InvalidArgument(_))
    ));

    // 8. Edit: Retract (and verify old_id vanishes from recall & memory://entry).
    let retract_out = edit
        .execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "retract",
                    "id": old_id,
                    "reason": "Purge obsolete Redis note"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("edit retract");
    assert_eq!(retract_out.details_json["action"], "retract");
    assert_eq!(retract_out.details_json["forgotten"], true);

    assert!(matches!(
        resolve_memory_uri(&store, &format!("memory://entry/{old_id}")),
        Err(MnemopiError::NotFound(_))
    ));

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
fn memory_uri_resolves_entry_scope_recent_and_search_with_bounds() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope_a = project_scope("uri-proj-a");
    let scope_b = project_scope("uri-proj-b");
    let skey_a = scope_key(&scope_a);
    let skey_b = scope_key(&scope_b);
    let skey_global = scope_key(&ExecutionContextScope::UserGlobal);

    let mut alpha_first =
        NewEpisodeInput::new(&skey_a, "Rust workspace uses clippy pedantic lints");
    alpha_first.id = Some("ep_a1".to_owned());
    alpha_first.created_at_ms = Some(1_750_000_001_000);
    store.insert_episode(alpha_first).expect("insert ep_a1");

    let mut alpha_second = NewEpisodeInput::new(&skey_a, "SQLite WAL mode enabled for mnemopi");
    alpha_second.id = Some("ep_a2".to_owned());
    alpha_second.created_at_ms = Some(1_750_000_002_000);
    store.insert_episode(alpha_second).expect("insert ep_a2");

    let mut beta_entry = NewEpisodeInput::new(&skey_b, "Sibling project B private clippy rule");
    beta_entry.id = Some("ep_b1".to_owned());
    beta_entry.created_at_ms = Some(1_750_000_003_000);
    store.insert_episode(beta_entry).expect("insert ep_b1");

    let mut global_entry = NewEpisodeInput::new(
        &skey_global,
        "Global user prefers concise clippy diagnostics",
    );
    global_entry.id = Some("ep_g1".to_owned());
    global_entry.created_at_ms = Some(1_750_000_004_000);
    store.insert_episode(global_entry).expect("insert ep_g1");

    // 1. memory://entry/<id>
    let entry_res = resolve_memory_uri(&store, "memory://entry/ep_a2").expect("resolve entry");
    assert_eq!(entry_res.content_type, "text/markdown");
    assert_eq!(entry_res.entries.len(), 1);
    assert_eq!(entry_res.entries[0].id.as_str(), "ep_a2");
    assert!(entry_res.text.contains("SQLite WAL mode"));
    assert!(!entry_res.truncated);

    // Scoped entry resolution blocks sibling project B.
    assert!(matches!(
        resolve_memory_uri_for_scope(&store, &scope_a, "memory://entry/ep_b1"),
        Err(MnemopiError::NotFound(_))
    ));
    // Scoped entry resolution permits UserGlobal.
    assert!(resolve_memory_uri_for_scope(&store, &scope_a, "memory://entry/ep_g1").is_ok());

    // 2. memory://scope/global/recent
    let global_recent =
        resolve_memory_uri(&store, "memory://scope/global/recent").expect("global recent");
    assert_eq!(global_recent.entries.len(), 1);
    assert_eq!(global_recent.entries[0].id.as_str(), "ep_g1");

    // 3. memory://scope/project/recent (scoped to scope_a -> newest first: ep_a2, ep_a1; never ep_b1 or ep_g1)
    let proj_recent =
        resolve_memory_uri_for_scope(&store, &scope_a, "memory://scope/project/recent")
            .expect("scoped project recent");
    let proj_recent_ids: Vec<&str> = proj_recent
        .entries
        .iter()
        .map(|entry| entry.id.as_str())
        .collect();
    assert_eq!(proj_recent_ids, vec!["ep_a2", "ep_a1"]);

    // Respects `?limit=1`.
    let proj_recent_one =
        resolve_memory_uri_for_scope(&store, &scope_a, "memory://scope/project/recent?limit=1")
            .expect("scoped project recent limit=1");
    assert_eq!(proj_recent_one.entries.len(), 1);
    assert_eq!(proj_recent_one.entries[0].id.as_str(), "ep_a2");

    // Unscoped `memory://scope/project/recent` excludes global entries!
    let unscoped_proj_recent = resolve_memory_uri(&store, "memory://scope/project/recent")
        .expect("unscoped project recent");
    assert!(
        unscoped_proj_recent
            .entries
            .iter()
            .all(|entry| entry.id.as_str() != "ep_g1")
    );
    assert_eq!(unscoped_proj_recent.entries.len(), 3);

    // 4. memory://search?q=... with percent-encoding and scope filtering.
    let search_scoped = resolve_memory_uri_for_scope(
        &store,
        &scope_a,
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

    let search_global = resolve_memory_uri(&store, "memory://search?q=concise+clippy&scope=global")
        .expect("global search");
    assert_eq!(search_global.entries.len(), 1);
    assert_eq!(search_global.entries[0].id.as_str(), "ep_g1");

    // 5. Bounded output truncation on oversized entry content (UTF-8 multi-byte safe).
    let huge_content = "ü".repeat(MAX_URI_OUTPUT_BYTES);
    let mut ep_huge = NewEpisodeInput::new(&skey_a, huge_content);
    ep_huge.id = Some("ep_huge".to_owned());
    store.insert_episode(ep_huge).expect("insert huge episode");

    let huge_res = resolve_memory_uri(&store, "memory://entry/ep_huge").expect("resolve huge");
    assert!(huge_res.truncated);
    assert!(huge_res.text.len() <= MAX_URI_OUTPUT_BYTES);
}

#[test]
fn memory_uri_rejects_malformed_schemes_traversal_and_out_of_bounds_params() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let too_long = format!("memory://search?q={}", "a".repeat(MAX_MEMORY_URI_LEN));
    let over_limit = format!("memory://scope/project/recent?limit={}", MAX_URI_LIMIT + 1);

    let invalid_uris = vec![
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
                resolve_memory_uri(&store, bad_uri),
                Err(MnemopiError::InvalidArgument(_))
            ),
            "expected resolve_memory_uri to fail closed for `{bad_uri}`"
        );
    }

    // Typed MemoryEntryId validation.
    assert!(MemoryEntryId::new("ep_valid-01:abc.2").is_ok());
    for bad_id in ["", "../escape", "a/b", "a\\b", "has space", "bad\0id"] {
        assert!(matches!(
            MemoryEntryId::new(bad_id),
            Err(MnemopiError::InvalidArgument(_))
        ));
    }
}

#[tokio::test]
async fn cancelled_tool_invocation_fails_with_cancelled_error() {
    let ws = TempWorkspace::new("cancel");
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope = project_scope("cancel");
    let tools = mnemopi_tools(store, ws.path(), scope);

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
            serde_json::json!({ "op": "retract", "id": "ep_missing" }),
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
async fn memory_edit_importance_only_update_preserves_blob_forget_alias_and_audit_bound() {
    let ws = TempWorkspace::new("edit-edge-cases");
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope = project_scope("edit-edges");
    let tools = mnemopi_tools(store.clone(), ws.path(), scope);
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

    // Importance-only update must preserve content and contribution blob integrity.
    let imp_updated = edit
        .execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "update",
                    "id": entry_id,
                    "importance": 0.88,
                    "reason": "Raised salience after outage review"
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
    assert_eq!(blob_bytes, b"Primary queue runs on NATS JetStream.");

    // Repeated updates cap audit_trail at MAX_AUDIT_TRAIL_ENTRIES (`CS-37`).
    for step in 0..(oms_memory_mnemopi::MAX_AUDIT_TRAIL_ENTRIES + 2) {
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
        oms_memory_mnemopi::MAX_AUDIT_TRAIL_ENTRIES
    );

    // Contradict belief and verify `include_suppressed` toggles visibility in `memory_recall`.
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

    // `forget` alias behaves identically to `retract`.
    let forgot = edit
        .execute(
            make_invocation(
                MEMORY_EDIT_TOOL_ID,
                serde_json::json!({
                    "op": "forget",
                    "id": repl_id,
                    "reason": "Cleaned up via forget alias"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("forget alias");
    assert_eq!(forgot.details_json["action"], "retract");
    assert_eq!(forgot.details_json["forgotten"], true);
}

#[test]
fn memory_uri_handles_percent_encoded_utf8_and_forbids_invalid_utf8_or_control_bytes() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope = project_scope("utf8-uri");
    let skey = scope_key(&scope);

    let mut episode = NewEpisodeInput::new(&skey, "Café deployment topology uses edge caches");
    episode.id = Some("ep_cafe".to_owned());
    store.insert_episode(episode).expect("insert cafe episode");

    let resolved = resolve_memory_uri_for_scope(
        &store,
        &scope,
        "memory://search?q=Caf%C3%A9%20topology&scope=project",
    )
    .expect("resolve utf8 percent-encoded query");
    assert_eq!(resolved.entries.len(), 1);
    assert_eq!(resolved.entries[0].id.as_str(), "ep_cafe");

    for bad_query in ["memory://search?q=%C3%28", "memory://search?q=bad%07bell"] {
        assert!(matches!(
            resolve_memory_uri(&store, bad_query),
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
        payload_ref: BlobRef::new(format!("blob:sha256:{}", digest.as_hex()))
            .expect("valid blob ref"),
        created_at_unix_ms: 1_750_000_000_000 + entry_id,
        acknowledged_at_unix_ms: None,
    };
    mem.retain_exchange(record, &payload, scope)
        .await
        .expect("retain exchange");
}

#[tokio::test]
async fn retained_exchanges_do_not_break_memory_uris_or_tools() {
    let ws = TempWorkspace::new("exchange-uri-mix");
    let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
    let proj_scope = project_scope("live-session-project");
    let tools = mem.tools(ws.path(), proj_scope.clone());
    let recall = &tools[0];
    let retain = &tools[1];
    let reflect = &tools[2];
    let edit = &tools[3];

    // 1. Retain live oms-runtime-style exchanges containing `/`, `#` (collision), and >256 bytes,
    //    plus an ASCII-only exchange key and a UserGlobal exchange.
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
    // Key collision with different payload appends `#blob:sha256:<64 hex>`.
    retain_exchange_with_key(
        &mem,
        runtime_key,
        10,
        2,
        "Zephyr transcript discussion collision after DB reset",
        &proj_scope,
    )
    .await;
    // Long key collision producing an episode ID > 256 bytes.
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
    // ASCII-only exchange key whose `ep_ret:...` passes `MemoryEntryId::new`.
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

    // 2. Retain durable project and global memories via `memory_retain`.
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

    // 3. `memory://scope/<project|global>/recent` and `memory://search` succeed and exclude exchanges.
    let proj_recent =
        resolve_memory_uri_for_scope(mem.store(), &proj_scope, "memory://scope/project/recent")
            .expect("scoped project recent must succeed alongside retained exchanges");
    let proj_recent_ids: Vec<&str> = proj_recent
        .entries
        .iter()
        .map(|entry| entry.id.as_str())
        .collect();
    assert_eq!(proj_recent_ids, vec![durable_proj_id.as_str()]);

    let global_recent = resolve_memory_uri(mem.store(), "memory://scope/global/recent")
        .expect("global recent must succeed alongside retained exchanges");
    let global_recent_ids: Vec<&str> = global_recent
        .entries
        .iter()
        .map(|entry| entry.id.as_str())
        .collect();
    assert_eq!(global_recent_ids, vec![durable_global_id.as_str()]);

    let scoped_search = resolve_memory_uri_for_scope(
        mem.store(),
        &proj_scope,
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

    let unscoped_search =
        resolve_memory_uri(mem.store(), "memory://search?q=Zephyr&scope=both&limit=10")
            .expect("unscoped search must succeed alongside retained exchanges");
    assert_eq!(unscoped_search.entries.len(), 2);

    // 4. `memory_recall` and `memory_reflect` return ONLY durable entries with valid parseable URIs.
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
        resolve_memory_uri_for_scope(mem.store(), &proj_scope, uri)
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
    let reflect_eps = reflected.details_json["episodes"]
        .as_array()
        .expect("episodes array");
    assert_eq!(reflect_eps.len(), 2);
    for ep in reflect_eps {
        let uri = ep["uri"].as_str().expect("episode uri");
        parse_memory_uri(uri).expect("memory_reflect URI must parse cleanly");
    }

    // 5. Direct URI/edit access to an ASCII-valid exchange episode ID fails closed with NotFound.
    assert!(matches!(
        resolve_memory_uri_for_scope(
            mem.store(),
            &proj_scope,
            "memory://entry/ep_ret:10:1:5:mnemopi"
        ),
        Err(MnemopiError::NotFound(_))
    ));
    for edit_args in [
        serde_json::json!({
            "op": "update",
            "id": "ep_ret:10:1:5:mnemopi",
            "content": "Attempt mutating retained exchange"
        }),
        serde_json::json!({
            "op": "retract",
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
        assert!(
            matches!(err, Err(SdkError::NotFound(_))),
            "exchange rows must be inaccessible to memory_edit, got {err:?}"
        );
    }

    // 6. `MemorySystem::retrieve_contributions` STILL recalls retained exchanges for later sessions.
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
    let ws = TempWorkspace::new("edit-reindex-reflect");
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope = project_scope("reindex-relations");
    let skey = scope_key(&scope);
    let tools = mnemopi_tools(store.clone(), ws.path(), scope.clone());
    let retain = &tools[1];
    let reflect = &tools[2];
    let edit = &tools[3];

    // 1. Retain prose relation and a second episode enabling 2-hop traversal after update.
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

    // Update prose content: LegacyRedis -> ModernValkey.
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

    // Stale `LegacyRedis` must vanish from facts, triples, fact_voice, and graph_voice!
    let facts = store.list_facts(&skey).expect("list facts");
    let triples = store.list_triples(&skey).expect("list triples");
    assert!(
        facts.iter().all(|fact| fact.object != "LegacyRedis"),
        "stale LegacyRedis fact must be removed: {facts:?}"
    );
    assert!(
        triples.iter().all(|triple| triple.object != "LegacyRedis"),
        "stale LegacyRedis triple must be removed: {triples:?}"
    );
    assert!(
        facts
            .iter()
            .any(|fact| fact.episode_id == first_id && fact.object == "ModernValkey"),
        "updated ModernValkey fact must be indexed: {facts:?}"
    );
    assert!(
        triples
            .iter()
            .any(|triple| triple.episode_id == first_id && triple.object == "ModernValkey"),
        "updated ModernValkey triple must be indexed: {triples:?}"
    );

    {
        let conn = store.lock().expect("lock store");
        assert!(
            fact_voice(&conn, &skey, "LegacyRedis")
                .expect("fact_voice legacy")
                .is_empty(),
            "fact_voice must not match overwritten LegacyRedis"
        );
        assert!(
            graph_voice(&conn, &skey, "LegacyRedis")
                .expect("graph_voice legacy")
                .is_empty(),
            "graph_voice must not match overwritten LegacyRedis"
        );
        let graph_hits = graph_voice(&conn, &skey, "ServiceAlpha").expect("graph_voice updated");
        let graph_ids: Vec<&str> = graph_hits
            .iter()
            .map(|hit| hit.episode_id.as_str())
            .collect();
        assert!(graph_ids.contains(&first_id.as_str()));
        assert!(
            graph_ids.contains(&hop_id.as_str()),
            "2-hop graph traversal ServiceAlpha -> ModernValkey -> ClusterMesh must work after update; got {graph_ids:?}"
        );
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
    assert!(
        updated_reflection_text.contains("ModernValkey"),
        "memory_reflect must surface updated ModernValkey relation: {updated_reflection_text}"
    );
    assert!(
        !updated_reflection_text.contains("LegacyRedis"),
        "memory_reflect must not surface overwritten LegacyRedis relation: {updated_reflection_text}"
    );

    // 2. Explicit belief facts/triples are preserved across content update while stale prose
    //    relations are replaced and importance-only updates preserve everything.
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
        belief_facts.iter().any(|fact| {
            fact.subject == "gateway"
                && fact.predicate == "cache_backend"
                && fact.object == "Valkey"
        }),
        "explicit active belief fact must be preserved: {belief_facts:?}"
    );
    assert!(
        belief_facts.iter().any(|fact| fact.subject == "Gateway"
            && fact.predicate == "depends_on"
            && fact.object == "EnvoyProxy"),
        "updated prose fact must be extracted: {belief_facts:?}"
    );
    assert!(
        belief_facts.iter().all(|fact| fact.object != "OldProxy"),
        "stale OldProxy prose fact must be deleted: {belief_facts:?}"
    );

    // Importance-only update leaves facts and triples untouched.
    let facts_before_imp = store.list_facts(&skey).expect("facts before importance");
    edit.execute(
        make_invocation(
            MEMORY_EDIT_TOOL_ID,
            serde_json::json!({
                "op": "update",
                "id": belief_ep_id,
                "importance": 0.96
            }),
        ),
        make_ctx(CancelSignal::never()),
    )
    .await
    .expect("importance-only update");
    assert_eq!(
        store
            .list_facts(&skey)
            .expect("facts after importance")
            .len(),
        facts_before_imp.len()
    );

    // 3. Invalidating all episodes purges triples AND `reflect` filters legacy invalidated triples.
    let inv_scope = project_scope("invalidate-reflect-isolation");
    let inv_skey = scope_key(&inv_scope);
    let inv_tools = mnemopi_tools(store.clone(), ws.path(), inv_scope.clone());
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

    assert!(
        store
            .list_facts(&inv_skey)
            .expect("list inv facts")
            .is_empty(),
        "invalidate must purge derived facts"
    );
    assert!(
        store
            .list_triples(&inv_skey)
            .expect("list inv triples")
            .is_empty(),
        "invalidate must purge derived triples"
    );

    let reflected_empty = inv_reflect
        .execute(
            make_invocation(
                MEMORY_REFLECT_TOOL_ID,
                serde_json::json!({ "query": "EdgeRouter", "scope": "project" }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("reflect after invalidate");
    assert_eq!(
        reflected_empty.details_json["triples"]
            .as_array()
            .expect("triples array")
            .len(),
        0
    );

    // Simulate a legacy DB that still has a triple row pointing to an invalidated episode.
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
        0,
        "memory_reflect must never leak triples from invalidated episodes"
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
    assert!(
        direct_reflection.triples.is_empty(),
        "consolidate::reflect must join episodic_memory active flags even when 0 episodes match"
    );
}

#[tokio::test]
async fn memory_retain_evidence_blocks_hfs_invisible_reserved_metadata_pgp_and_windows_devices() {
    let ws = TempWorkspace::new("evidence-hardening");
    fs::create_dir_all(ws.path().join(".git")).expect("create .git dir");
    fs::write(
        ws.path().join(".git/config"),
        b"[remote \"origin\"]\n\turl = https://token@example.com/repo.git\n",
    )
    .expect("write .git/config");
    fs::write(ws.path().join(".oms-meta.json"), b"{\"secret\":true}")
        .expect("write .oms-meta.json");
    fs::write(
        ws.path().join("pgp_key.asc"),
        b"-----BEGIN PGP PRIVATE KEY BLOCK-----\nVersion: GnuPG\n-----END PGP PRIVATE KEY BLOCK-----\n",
    )
    .expect("write pgp_key.asc");
    fs::write(
        ws.path().join("age_key.txt"),
        b"AGE-SECRET-KEY-1QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ\n",
    )
    .expect("write age_key.txt");
    fs::write(
        ws.path().join("putty.ppk"),
        b"PuTTY-User-Key-File-3: ssh-ed25519\n",
    )
    .expect("write putty.ppk");

    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope = project_scope("evidence-hardening");
    let retain = MemoryRetainTool::new(store.clone(), ws.path(), scope.clone());

    let deep_path = vec!["dir"; 65].join("/");
    let lexical_rejected = [
        // HFS+ invisible/format characters & Unicode case folding
        ".e\u{200c}nv",
        ".\u{feff}env",
        ".\u{feff}env.local",
        "cert.\u{212a}ey",
        "s\u{200c}ecrets.json",
        // Reserved VCS / OMS metadata components
        ".git/config",
        ".GIT/config",
        ".g\u{200c}it/config",
        "GIT~1/config",
        ".oms/state.json",
        ".oms-meta.json",
        ".OMS-token.txt",
        // Windows reserved device names & excessive depth
        "CONIN$",
        "CONOUT$",
        "con .txt",
        "docs/con .txt",
        "COM\u{b9}",
        "COM\u{b9}.txt",
        "LPT\u{b3}.log",
        deep_path.as_str(),
    ];

    for bad_path in lexical_rejected {
        let args = serde_json::json!({
            "content": "Should be rejected pre-admission and at execute time",
            "scope": "project",
            "evidence_path": bad_path
        });
        assert!(
            matches!(
                retain.invocation_capabilities(&args),
                Err(SdkError::InvalidArgument(_))
            ),
            "invocation_capabilities must reject `{bad_path}`"
        );
        let err = retain
            .execute(
                make_invocation(MEMORY_RETAIN_TOOL_ID, args),
                make_ctx(CancelSignal::never()),
            )
            .await;
        assert!(
            matches!(err, Err(SdkError::InvalidArgument(_))),
            "execute must reject `{bad_path}`, got {err:?}"
        );
    }

    for private_key_file in ["pgp_key.asc", "age_key.txt", "putty.ppk"] {
        let err = retain
            .execute(
                make_invocation(
                    MEMORY_RETAIN_TOOL_ID,
                    serde_json::json!({
                        "content": "Private key evidence must fail closed",
                        "scope": "project",
                        "evidence_path": private_key_file
                    }),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await;
        assert!(
            matches!(err, Err(SdkError::InvalidArgument(_))),
            "private key file `{private_key_file}` must be rejected, got {err:?}"
        );
    }

    assert_eq!(store.scope_counts(&scope).unwrap().episodic_memory, 0);
}

#[tokio::test]
async fn memory_edit_invalidate_blocks_global_entry_referencing_project_local_replacement() {
    let ws = TempWorkspace::new("global-replacement-isolation");
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope_alpha = project_scope("alpha-repl");
    let scope_beta = project_scope("beta-repl");

    let retain_alpha = MemoryRetainTool::new(store.clone(), ws.path(), scope_alpha.clone());
    let retain_beta = MemoryRetainTool::new(store.clone(), ws.path(), scope_beta.clone());
    let edit_alpha = MemoryEditTool::new(store.clone(), scope_alpha.clone());

    let global_old = retain_alpha
        .execute(
            make_invocation(
                MEMORY_RETAIN_TOOL_ID,
                serde_json::json!({
                    "content": "Global style rule version one",
                    "scope": "global"
                }),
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
                serde_json::json!({
                    "content": "Global style rule version two",
                    "scope": "global"
                }),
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
                serde_json::json!({
                    "content": "Project Alpha local override",
                    "scope": "project"
                }),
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
                serde_json::json!({
                    "content": "Project Beta local secret",
                    "scope": "project"
                }),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .expect("retain proj_beta")
        .details_json["id"]
        .as_str()
        .expect("proj_beta id")
        .to_owned();

    // Global entry CANNOT reference a project-local replacement_id.
    let cross_scope_err = edit_alpha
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
        .await;
    assert!(
        matches!(cross_scope_err, Err(SdkError::InvalidArgument(_))),
        "UserGlobal entry must reject project-local replacement_id, got {cross_scope_err:?}"
    );

    // Sibling project replacement_id fails closed with NotFound without revealing existence.
    let sibling_err = edit_alpha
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
        .await;
    assert!(
        matches!(sibling_err, Err(SdkError::NotFound(_))),
        "sibling project replacement_id must fail closed with NotFound, got {sibling_err:?}"
    );

    // Confirm global_old was not mutated by rejected attempts.
    let intact = store
        .get_episode(&global_old)
        .expect("get global_old")
        .expect("global_old exists");
    assert!(!intact.invalidated);
    assert!(intact.metadata.get("replacement_id").is_none());

    // Project entry MAY be replaced by a global entry.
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

    // Global entry MAY be replaced by another global entry.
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

#[test]
fn unscoped_memory_search_both_always_includes_user_global_and_excludes_profile_and_session_scopes()
{
    let store = MnemopiStore::open_in_memory().expect("open store");

    // Insert 35 distinct project scopes (exceeding MAX_SCOPES_PER_UNSCOPED_SEARCH = 32),
    // which all sort alphabetically before `user_global`.
    for idx in 0_u32..35 {
        let proj = project_scope(&format!("many-projects-{idx:02}"));
        let skey = scope_key(&proj);
        let mut ep = NewEpisodeInput::new(&skey, format!("Hyperion quorum shard project {idx}"));
        ep.id = Some(format!("ep_proj_{idx:02}"));
        ep.created_at_ms = Some(1_750_000_000_000 + u64::from(idx));
        ep.importance = 0.5;
        store.insert_episode(ep).expect("insert project episode");
    }

    // Insert profile and session scope episodes that must NOT appear in `scope=both`.
    let profile_skey = scope_key(&ExecutionContextScope::Profile {
        profile_id: "dev-profile".to_owned(),
    });
    let mut ep_profile = NewEpisodeInput::new(
        &profile_skey,
        "Hyperion quorum canonical global profile note",
    );
    ep_profile.id = Some("ep_profile_only".to_owned());
    ep_profile.importance = 1.0;
    ep_profile.created_at_ms = Some(1_750_000_100_000);
    store
        .insert_episode(ep_profile)
        .expect("insert profile episode");

    let session_skey = scope_key(&ExecutionContextScope::Session {
        session_id: SessionId::new(1),
        branch_id: BranchId::new(1),
    });
    let mut ep_session = NewEpisodeInput::new(
        &session_skey,
        "Hyperion quorum canonical global session note",
    );
    ep_session.id = Some("ep_session_only".to_owned());
    ep_session.importance = 1.0;
    ep_session.created_at_ms = Some(1_750_000_200_000);
    store
        .insert_episode(ep_session)
        .expect("insert session episode");

    // Insert a UserGlobal episode.
    let global_skey = scope_key(&ExecutionContextScope::UserGlobal);
    let mut ep_global =
        NewEpisodeInput::new(&global_skey, "Hyperion quorum canonical global standard");
    ep_global.id = Some("ep_global_standard".to_owned());
    ep_global.importance = 1.0;
    ep_global.created_at_ms = Some(1_750_000_300_000);
    store
        .insert_episode(ep_global)
        .expect("insert global episode");

    let resolved = resolve_memory_uri(
        &store,
        "memory://search?q=Hyperion+quorum+canonical+global&scope=both&limit=25",
    )
    .expect("unscoped memory://search scope=both");

    let ids: Vec<&str> = resolved
        .entries
        .iter()
        .map(|entry| entry.id.as_str())
        .collect();
    assert!(
        ids.contains(&"ep_global_standard"),
        "user_global must never be dropped when >= 32 project scopes exist; got {ids:?}"
    );
    assert!(
        !ids.contains(&"ep_profile_only"),
        "profile scopes must not be scanned by memory://search?scope=both; got {ids:?}"
    );
    assert!(
        !ids.contains(&"ep_session_only"),
        "session scopes must not be scanned by memory://search?scope=both; got {ids:?}"
    );
}

#[tokio::test]
async fn memory_reflect_context_does_not_inject_additional_or_context_tokens() {
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope = project_scope("reflect-no-token-injection");
    let skey = scope_key(&scope);
    let now_ms = oms_memory_mnemopi::db::now_unix_ms();
    let one_day_ms: u64 = 86_400_000;

    // Anti-aligned 64-dim embedding ensures cosine = -1.0 (< min_vector_cosine) for the test
    // query so only lexical/fact/graph/temporal voices decide ranking.
    let anti_query_embedding: Vec<f32> = oms_memory_mnemopi::hash_ngram_embed(
        "quantum lattice\ncryptography",
        oms_memory_mnemopi::DEFAULT_EMBEDDING_DIM,
    )
    .into_iter()
    .map(|component| -component)
    .collect();

    // Old low-salience decoy containing the literal words "Additional" and "context".
    let mut decoy = NewEpisodeInput::new(
        &skey,
        "Additional context notes about unrelated botanical pruning schedules",
    );
    decoy.id = Some("ep_decoy_boilerplate".to_owned());
    decoy.importance = 0.1;
    decoy.created_at_ms = Some(now_ms.saturating_sub(60 * one_day_ms));
    decoy.embedding = Some(anti_query_embedding.clone());
    store.insert_episode(decoy).expect("insert decoy");
    store
        .insert_fact(
            &skey,
            "ep_decoy_boilerplate",
            "Additional",
            "context",
            "botanical",
            0.95,
        )
        .expect("insert decoy fact");
    store
        .insert_triple(
            &skey,
            "ep_decoy_boilerplate",
            "Additional",
            "context",
            "botanical",
            1.0,
        )
        .expect("insert decoy triple");

    // Recent high-salience episode with zero overlap with "additional" or "context".
    let mut recent = NewEpisodeInput::new(
        &skey,
        "Cluster observability dashboard tracks p99 tail latency",
    );
    recent.id = Some("ep_recent_high".to_owned());
    recent.importance = 0.95;
    recent.created_at_ms = Some(now_ms);
    recent.embedding = Some(anti_query_embedding);
    store.insert_episode(recent).expect("insert recent");

    let reflect = MemoryReflectTool::new(store, scope);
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

    let top_id = with_context.details_json["episodes"][0]["id"]
        .as_str()
        .expect("top episode id");
    assert_eq!(
        top_id, "ep_recent_high",
        "context must not inject literal `additional`/`context` tokens to boost unrelated memories"
    );

    // Passing `context` must yield the exact same ranking/scores as joining query + context directly.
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
        with_context.details_json["episodes"], joined_directly.details_json["episodes"],
        "context must not inject synthetic boilerplate tokens into effective_query"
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
    let ws = TempWorkspace::new("cancel-before-commit");
    let store = MnemopiStore::open_in_memory().expect("open store");
    let scope = project_scope("cancel-rollback");
    let retain = Arc::new(MemoryRetainTool::new(
        store.clone(),
        ws.path(),
        scope.clone(),
    ));
    let edit = Arc::new(MemoryEditTool::new(store.clone(), scope.clone()));

    // 1. Hold the SQLite lock on a helper thread while `memory_retain` enters `spawn_blocking`,
    //    then trigger cancel before releasing the lock so cancellation fires before `tx.commit()`.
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
    assert!(
        matches!(retain_result, Err(SdkError::Cancelled(_))),
        "cancelled memory_retain must return Cancelled, got {retain_result:?}"
    );
    assert_eq!(
        store
            .scope_counts(&scope)
            .expect("scope counts")
            .episodic_memory,
        0,
        "cancelled memory_retain must not commit any episode"
    );

    // 2. Same pre-commit cancellation check for `memory_edit`.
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
    assert!(
        matches!(edit_result, Err(SdkError::Cancelled(_))),
        "cancelled memory_edit must return Cancelled, got {edit_result:?}"
    );
    let stored = store
        .get_episode(&entry_id)
        .expect("get baseline episode")
        .expect("episode exists");
    assert_eq!(
        stored.content, "Original immutable text before cancelled edit",
        "cancelled memory_edit must leave episode untouched"
    );
}
