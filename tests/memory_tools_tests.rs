//! Integration tests for `oms-memory-mnemopi` agent-callable `oms_sdk::Tool` wrappers
//! (`memory_recall`, `memory_retain`, `memory_reflect`, `memory_edit`) and the `memory://`
//! internal URI reader.

use std::{fs, path::PathBuf, sync::Arc};

use oms_contracts::{
    ApprovalSeverity, BranchId, CapabilitySpec, ContentBlock, ContentDigest, ExecutionContextScope,
    LogicalCallId, MountMode, SchedulingClass, SessionId, SpeculationClass, ToolInvocation,
    ToolOutput, TurnId,
};
use oms_memory_mnemopi::{
    MAX_EVIDENCE_FILE_BYTES, MAX_MEMORY_URI_LEN, MAX_RECALL_TOP_K, MAX_URI_LIMIT,
    MAX_URI_OUTPUT_BYTES, MEMORY_EDIT_TOOL_ID, MEMORY_RECALL_TOOL_ID, MEMORY_REFLECT_TOOL_ID,
    MEMORY_RETAIN_TOOL_ID, MEMORY_STORE_HANDLE, MemoryEditTool, MemoryEntryId, MemoryRecallTool,
    MemoryReflectTool, MemoryRetainTool, MnemopiError, MnemopiMemorySystem, MnemopiStore,
    NewEpisodeInput, WORKSPACE_ROOT_HANDLE, mnemopi_tools, parse_memory_uri, resolve_memory_uri,
    resolve_memory_uri_for_scope, scope_key,
};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, ProgressReporter, SdkError, Tool, ToolExecutionContext,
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
        assert!(
            matches!(err, Err(SdkError::InvalidArgument(_))),
            "symlink `{link_path}` must be rejected, got {err:?}"
        );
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
