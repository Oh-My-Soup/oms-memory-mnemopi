//! Comprehensive verification suite for `oms-memory-mnemopi` (RFC-0001 v5 §4.4 Slot 2, §7 Phase 2).

use oms_contracts::{
    BlobRef, BranchId, ContentDigest, ExecutionContextScope, IdempotencyKey, ModuleId,
    ModuleManifest, PromptRegion, RetentionRecord, RetentionStatus, SessionId,
};
use oms_memory_mnemopi::{
    extract_relations_from_text, jaccard_similarity, mmr_rerank, scope_key, wilson_lower_bound,
    BeliefAuthority, BeliefObservation, BeliefStatus, EpisodeBeliefStatus, MemoryEditOp,
    MnemopiError, MnemopiMemorySystem, NewEpisodeInput, PolyphonicVoice, RecallOptions,
    WorkingMemoryInput, WILSON_Z_95,
};
use oms_sdk::MemorySystem;

fn test_scope(label: &str) -> ExecutionContextScope {
    ExecutionContextScope::Project {
        project_fingerprint: ContentDigest::sha256_of(label.as_bytes()),
        label: Some(label.to_owned()),
    }
}

/// Test 1: 5-voice Polyphonic Recall combines FTS5, cosine vector, 2-hop triple graph
/// (`A -> B -> C`), facts, and temporal decay cleanly + MMR deduplication.
#[test]
fn test_1_polyphonic_recall_five_voices_and_mmr() {
    let mem = MnemopiMemorySystem::open_in_memory().expect("open in-memory mnemopi");
    let scope = test_scope("polyphonic-5-voice");
    let skey = scope_key(&scope);

    let now_ms: u64 = 1_750_000_000_000;
    let one_day_ms: u64 = 86_400_000;

    // Controlled 4-dim embedding space so cosine voice hits are crystal-clear.
    let q_emb = vec![1.0_f32, 0.0, 0.0, 0.0];

    // 1. FTS5 + Fact + Recent episode
    let mut ep_fts_in = NewEpisodeInput::new(
        &skey,
        "Alice leads the Rust compiler optimization roadmap for Cargo builds",
    );
    ep_fts_in.id = Some("ep_fts_fact".to_owned());
    ep_fts_in.created_at_ms = Some(now_ms - 60_000);
    ep_fts_in.importance = 0.9;
    ep_fts_in.embedding = Some(vec![0.85, 0.5, 0.0, 0.0]);
    let ep_fts = mem.insert_episode(ep_fts_in).expect("insert ep_fts_fact");
    mem.insert_fact(&skey, &ep_fts.id, "Alice", "leads", "Rust compiler optimization", 0.95)
        .expect("insert fact");

    // 2. Near-duplicate of ep_fts_fact (must be deduplicated by MMR / near-dup threshold!)
    let mut ep_dup_in = NewEpisodeInput::new(
        &skey,
        "Alice leads the Rust compiler optimization roadmap for Cargo builds today",
    );
    ep_dup_in.id = Some("ep_near_dup".to_owned());
    ep_dup_in.created_at_ms = Some(now_ms - 120_000);
    ep_dup_in.importance = 0.89;
    ep_dup_in.embedding = Some(vec![0.84, 0.5, 0.0, 0.0]);
    mem.insert_episode(ep_dup_in).expect("insert ep_near_dup");

    // 3. Vector-only episode: ZERO shared keywords with query, but exact cosine = 1.0!
    let mut ep_vec_in = NewEpisodeInput::new(
        &skey,
        "Zephyr telemetry pipeline utilizes lock-free ring buffers",
    );
    ep_vec_in.id = Some("ep_vector_only".to_owned());
    ep_vec_in.created_at_ms = Some(now_ms - 3 * one_day_ms);
    ep_vec_in.importance = 0.7;
    ep_vec_in.embedding = Some(vec![1.0, 0.0, 0.0, 0.0]);
    mem.insert_episode(ep_vec_in).expect("insert ep_vector_only");

    // 4. 2-Hop Graph episodes: Alice -> Bob -> HyperionKernel (`A -> B -> C`)
    // Hop 1 episode links Alice -> Bob
    let mut ep_hop1_in = NewEpisodeInput::new(&skey, "Onboarding note about mentorship pair");
    ep_hop1_in.id = Some("ep_hop1".to_owned());
    ep_hop1_in.created_at_ms = Some(now_ms - 5 * one_day_ms);
    ep_hop1_in.importance = 0.6;
    ep_hop1_in.embedding = Some(vec![0.0, 1.0, 0.0, 0.0]);
    let ep_hop1 = mem.insert_episode(ep_hop1_in).expect("insert ep_hop1");
    mem.insert_triple(&skey, &ep_hop1.id, "Alice", "mentors", "Bob", 1.0)
        .expect("insert hop1 triple");

    // Hop 2 episode links Bob -> HyperionKernel (mentions neither Alice nor Rust!)
    let mut ep_hop2_in = NewEpisodeInput::new(
        &skey,
        "HyperionKernel scheduler achieves deterministic frame pacing",
    );
    ep_hop2_in.id = Some("ep_hop2".to_owned());
    ep_hop2_in.created_at_ms = Some(now_ms - 5 * one_day_ms);
    ep_hop2_in.importance = 0.6;
    ep_hop2_in.embedding = Some(vec![0.0, 0.0, 1.0, 0.0]);
    let ep_hop2 = mem.insert_episode(ep_hop2_in).expect("insert ep_hop2");
    mem.insert_triple(&skey, &ep_hop2.id, "Bob", "maintains", "HyperionKernel", 1.0)
        .expect("insert hop2 triple");

    // 5. Temporal contrast: very recent vs very stale unrelated episodes
    let mut ep_recent_in = NewEpisodeInput::new(&skey, "Fresh checkpoint logged minutes ago");
    ep_recent_in.id = Some("ep_recent".to_owned());
    ep_recent_in.created_at_ms = Some(now_ms - 1_000);
    ep_recent_in.importance = 0.8;
    ep_recent_in.embedding = Some(vec![0.0, 0.0, 0.0, 1.0]);
    mem.insert_episode(ep_recent_in).expect("insert ep_recent");

    let mut ep_stale_in = NewEpisodeInput::new(&skey, "Ancient archive snapshot from months back");
    ep_stale_in.id = Some("ep_stale".to_owned());
    ep_stale_in.created_at_ms = Some(now_ms - 60 * one_day_ms);
    ep_stale_in.importance = 0.8;
    ep_stale_in.embedding = Some(vec![0.0, 0.0, 0.0, 1.0]);
    mem.insert_episode(ep_stale_in).expect("insert ep_stale");

    let opts = RecallOptions {
        top_k: 6,
        query_embedding: Some(q_emb),
        now_ms: Some(now_ms),
        ..RecallOptions::default()
    };
    let hits = mem
        .recall(&scope, "Alice Rust compiler optimization", &opts)
        .expect("polyphonic recall");

    let ids: Vec<&str> = hits.iter().map(|h| h.episode.id.as_str()).collect();

    // Near-duplicate `ep_near_dup` must be deduplicated cleanly!
    assert!(
        !ids.contains(&"ep_near_dup"),
        "MMR near-duplicate filter should suppress ep_near_dup; got {ids:?}"
    );
    assert_eq!(ids[0], "ep_fts_fact", "multi-voice hit should rank #1");

    // Verify all 5 voices actively contributed across returned hits!
    let hit_fts = hits.iter().find(|h| h.episode.id == "ep_fts_fact").unwrap();
    assert!(hit_fts.voice_scores.contains_key(&PolyphonicVoice::Fts));
    assert!(hit_fts.voice_scores.contains_key(&PolyphonicVoice::Fact));
    assert!(hit_fts.voice_scores.contains_key(&PolyphonicVoice::Vector));
    assert!(hit_fts.voice_scores.contains_key(&PolyphonicVoice::Temporal));

    let hit_vec = hits.iter().find(|h| h.episode.id == "ep_vector_only").unwrap();
    assert!(hit_vec.voice_scores.contains_key(&PolyphonicVoice::Vector));
    assert!(!hit_vec.voice_scores.contains_key(&PolyphonicVoice::Fts));

    // Verify 2-hop triple traversal `Alice -> Bob -> HyperionKernel` surfaced `ep_hop2` via Graph voice!
    let hit_hop2 = hits
        .iter()
        .find(|h| h.episode.id == "ep_hop2")
        .expect("2-hop triple episode ep_hop2 must be recalled via Graph voice");
    assert!(
        hit_hop2.voice_scores.contains_key(&PolyphonicVoice::Graph),
        "ep_hop2 must carry Graph voice score"
    );
    assert!(!hit_hop2.voice_scores.contains_key(&PolyphonicVoice::Fts));

    // Verify temporal decay ranks recent strictly above stale!
    let hit_recent = hits.iter().find(|h| h.episode.id == "ep_recent").unwrap();
    let hit_stale = hits.iter().find(|h| h.episode.id == "ep_stale").unwrap();
    assert!(
        hit_recent.voice_scores[&PolyphonicVoice::Temporal]
            > hit_stale.voice_scores[&PolyphonicVoice::Temporal],
        "recent episode must beat stale episode on temporal voice"
    );

    // Also test deterministic local hash-ngram embedder fallback (query_embedding = None)
    // both on an auto-embedded episode (with f32 + packed binary sign vector) and fallback matching.
    let ep_auto = mem
        .insert_episode(NewEpisodeInput::new(
            &skey,
            "Quantum entanglement error correction stabilizers",
        ))
        .expect("insert auto-embedded episode");
    assert_eq!(ep_auto.embedding.len(), oms_memory_mnemopi::DEFAULT_EMBEDDING_DIM);
    assert_eq!(
        ep_auto.binary_vec.len(),
        oms_memory_mnemopi::DEFAULT_EMBEDDING_DIM / 8
    );

    let fallback_hits = mem
        .recall(
            &scope,
            "Quantum entanglement error correction",
            &RecallOptions {
                top_k: 3,
                query_embedding: None,
                now_ms: Some(now_ms),
                ..RecallOptions::default()
            },
        )
        .expect("fallback embedder recall");
    assert_eq!(fallback_hits[0].episode.id, ep_auto.id);
    assert!(fallback_hits[0]
        .voice_scores
        .contains_key(&PolyphonicVoice::Vector));

    // Verify standalone MMR diversity selection picks distinct item over slightly higher-scoring duplicate
    let mmr_items = vec![
        ("a", "rust async runtime tokio scheduler", 0.95_f64),
        ("b", "rust async runtime tokio scheduler pool", 0.92_f64),
        ("c", "sqlite wal journal fts5 bm25 index", 0.78_f64),
    ];
    let picked = mmr_rerank(
        mmr_items,
        2,
        0.7,
        None,
        |item| item.2,
        |x, y| jaccard_similarity(x.1, y.1),
    );
    assert_eq!(picked.len(), 2);
    assert_eq!(picked[0].0, "a");
    assert_eq!(
        picked[1].0, "c",
        "MMR should prefer diverse candidate `c` over redundant candidate `b`"
    );
}

/// Test 2: `BeliefLedger` detects contradiction & suppresses contradicted episode in recall.
#[test]
fn test_2_belief_ledger_contradiction_and_recall_suppression() {
    let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
    let scope = test_scope("belief-contradiction");
    let skey = scope_key(&scope);

    let ep_old = mem
        .insert_episode(NewEpisodeInput::new(
            &skey,
            "Production primary database runs on MySQL cluster",
        ))
        .expect("insert ep_old");
    let ep_new = mem
        .insert_episode(NewEpisodeInput::new(
            &skey,
            "Production primary database runs on PostgreSQL cluster",
        ))
        .expect("insert ep_new");
    let ep_corrected = mem
        .insert_episode(NewEpisodeInput::new(
            &skey,
            "Production primary database migrated to CockroachDB cluster",
        ))
        .expect("insert ep_corrected");

    // 1. Initial active belief -> MySQL
    let obs1 = mem
        .observe_belief(BeliefObservation::new(
            &skey,
            "production_db:engine",
            "MySQL",
            &ep_old.id,
        ))
        .expect("observe belief 1");
    assert_eq!(obs1.belief.status, BeliefStatus::Active);
    assert_eq!(obs1.surprise_score, 0.0);
    assert!(obs1.contradicted_belief_ids.is_empty());

    // 2. Contradicting belief -> PostgreSQL (marks ep_old's belief Contradicted!)
    let obs2 = mem
        .observe_belief(BeliefObservation::new(
            &skey,
            "production_db:engine",
            "PostgreSQL",
            &ep_new.id,
        ))
        .expect("observe belief 2");
    assert_eq!(obs2.contradicted_belief_ids, vec![obs1.belief.belief_id.clone()]);
    assert!(
        obs2.surprise_score > 0.0,
        "contradicting an active belief must produce positive surprise_score"
    );

    // Recall must suppress contradicted `ep_old` while surfacing active `ep_new`!
    let hits = mem
        .recall(
            &scope,
            "Production primary database cluster",
            &RecallOptions {
                top_k: 5,
                near_duplicate_jaccard: None,
                ..RecallOptions::default()
            },
        )
        .expect("recall after contradiction");
    let hit_ids: Vec<&str> = hits.iter().map(|h| h.episode.id.as_str()).collect();
    assert!(
        !hit_ids.contains(&ep_old.id.as_str()),
        "contradicted episode ep_old must be suppressed in recall; got {hit_ids:?}"
    );
    assert!(hit_ids.contains(&ep_new.id.as_str()));
    let new_hit = hits.iter().find(|h| h.episode.id == ep_new.id).unwrap();
    assert_eq!(new_hit.belief_status, EpisodeBeliefStatus::Active);

    // 3. Explicit user correction -> CockroachDB supersedes PostgreSQL!
    let mut corr_obs = BeliefObservation::new(
        &skey,
        "production_db:engine",
        "CockroachDB",
        &ep_corrected.id,
    );
    corr_obs.is_correction = true;
    corr_obs.authority = BeliefAuthority::User;
    let obs3 = mem.observe_belief(corr_obs).expect("observe correction");
    assert_eq!(obs3.superseded_belief_ids, vec![obs2.belief.belief_id.clone()]);

    let hits_after = mem
        .recall(
            &scope,
            "Production primary database cluster",
            &RecallOptions {
                top_k: 5,
                near_duplicate_jaccard: None,
                ..RecallOptions::default()
            },
        )
        .expect("recall after correction");
    let hit_ids_after: Vec<&str> = hits_after.iter().map(|h| h.episode.id.as_str()).collect();
    assert!(!hit_ids_after.contains(&ep_old.id.as_str()));
    assert!(
        !hit_ids_after.contains(&ep_new.id.as_str()),
        "superseded episode ep_new must also be suppressed in recall"
    );
    assert_eq!(hit_ids_after, vec![ep_corrected.id.as_str()]);

    // Verify ledger statuses directly.
    let all_beliefs = mem.list_beliefs(&skey).expect("list beliefs");
    let st_old = all_beliefs
        .iter()
        .find(|b| b.belief_id == obs1.belief.belief_id)
        .unwrap()
        .status;
    let st_new = all_beliefs
        .iter()
        .find(|b| b.belief_id == obs2.belief.belief_id)
        .unwrap()
        .status;
    let st_corr = all_beliefs
        .iter()
        .find(|b| b.belief_id == obs3.belief.belief_id)
        .unwrap()
        .status;
    assert_eq!(st_old, BeliefStatus::Contradicted);
    assert_eq!(st_new, BeliefStatus::Superseded);
    assert_eq!(st_corr, BeliefStatus::Active);
}

/// Test 3: `RewardLedger` Wilson lower-bound reranks positively rewarded episodes
/// above unrewarded and failed episodes.
#[test]
fn test_3_reward_ledger_wilson_lower_bound_reranking() {
    // Mathematical sanity checks on Wilson lower bound (z = 1.96)
    assert_eq!(wilson_lower_bound(0, 0, WILSON_Z_95), 0.0);
    let w_8_10 = wilson_lower_bound(8, 10, WILSON_Z_95);
    assert!(
        (w_8_10 - 0.49016).abs() < 0.002,
        "expected ~0.49016 for 8/10, got {w_8_10}"
    );
    assert!(
        wilson_lower_bound(10, 10, WILSON_Z_95) > wilson_lower_bound(1, 1, WILSON_Z_95),
        "Wilson lower bound must favor 10/10 proven evidence over 1/1 single trial"
    );

    let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
    let scope = test_scope("reward-wilson");
    let skey = scope_key(&scope);
    let ts: u64 = 1_750_000_000_000;

    // Three distinct episodes with identical baseline relevance (same query terms, importance, timestamp, embedding).
    let shared_emb = vec![1.0_f32, 0.0, 0.0, 0.0];
    let make_ep = |id: &str, content: &str| {
        let mut inp = NewEpisodeInput::new(&skey, content);
        inp.id = Some(id.to_owned());
        inp.created_at_ms = Some(ts);
        inp.importance = 0.7;
        inp.embedding = Some(shared_emb.clone());
        mem.insert_episode(inp).expect("insert episode")
    };

    // Give `ep_failed` lexicographically earliest ID so tie-breaking favors it WITHOUT reward rerank!
    let ep_failed = make_ep(
        "ep_a_failed",
        "Deployment playbook alpha: run smoke validation probes",
    );
    let ep_unrewarded = make_ep(
        "ep_b_unrewarded",
        "Deployment playbook beta: verify health endpoints carefully",
    );
    let ep_proven = make_ep(
        "ep_c_proven",
        "Deployment playbook gamma: execute canary rollback drills",
    );

    // Record 10/10 successes for ep_proven, 0/10 (10 failures) for ep_failed, and nothing for ep_unrewarded.
    for i in 0..10 {
        mem.record_reward(&skey, &ep_proven.id, true, Some(ts + i))
            .expect("record success");
        mem.record_reward(&skey, &ep_failed.id, false, Some(ts + i))
            .expect("record failure");
    }

    let proven_entry = mem.get_reward(&ep_proven.id).unwrap().unwrap();
    assert_eq!(proven_entry.successes, 10);
    assert_eq!(proven_entry.trials, 10);
    assert!(proven_entry.wilson_lower > 0.70);
    assert!(proven_entry.multiplier > 1.50);

    let failed_entry = mem.get_reward(&ep_failed.id).unwrap().unwrap();
    assert_eq!(failed_entry.successes, 0);
    assert_eq!(failed_entry.trials, 10);
    assert!(failed_entry.multiplier < 0.70);

    let hits = mem
        .recall(
            &scope,
            "Deployment playbook",
            &RecallOptions {
                top_k: 5,
                query_embedding: Some(shared_emb),
                now_ms: Some(ts),
                near_duplicate_jaccard: None,
                apply_reward_rerank: true,
                ..RecallOptions::default()
            },
        )
        .expect("recall with wilson reranking");

    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0].episode.id, ep_proven.id, "proven episode must rank #1");
    assert_eq!(
        hits[1].episode.id, ep_unrewarded.id,
        "unrewarded episode must rank above consistently failed episode"
    );
    assert_eq!(hits[2].episode.id, ep_failed.id, "failed episode must rank last");
    assert!(hits[0].score > hits[1].score);
    assert!(hits[1].score > hits[2].score);
}

/// Test 4: Working -> Episodic consolidation + structured `reflect` + `memory_edit`
/// (`Update`, `Forget`, `Invalidate`).
#[test]
fn test_4_consolidation_reflection_and_memory_edit() {
    let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
    let scope = test_scope("lifecycle-consolidate-edit");
    let skey = scope_key(&scope);

    // Stage working memory items awaiting consolidation.
    let mut wm1 = WorkingMemoryInput::new(&skey, "sess-1", "Gateway depends on Redis");
    wm1.created_at_ms = Some(1_750_000_001_000);
    mem.retain_working(wm1).expect("retain wm1");

    let mut wm2 = WorkingMemoryInput::new(&skey, "sess-1", "deploy_target is us-east-1");
    wm2.created_at_ms = Some(1_750_000_002_000);
    mem.retain_working(wm2).expect("retain wm2");

    let mut wm3 =
        WorkingMemoryInput::new(&skey, "sess-1", "correction: deploy_target is eu-west-1");
    wm3.created_at_ms = Some(1_750_000_003_000);
    mem.retain_working(wm3).expect("retain wm3");

    let report = mem.consolidate(&scope).expect("consolidate working memory");
    assert_eq!(report.promoted_episode_ids.len(), 3);
    assert_eq!(report.extracted_facts, 3);
    assert_eq!(report.extracted_triples, 3);
    assert_eq!(report.beliefs_recorded, 2);
    assert_eq!(
        report.contradictions_detected, 1,
        "consolidation must detect & resolve correction contradiction on deploy_target"
    );

    // Second consolidate call is a no-op (working items already marked consolidated).
    let report2 = mem.consolidate(&scope).expect("second consolidate");
    assert!(report2.promoted_episode_ids.is_empty());

    // Structured reflection synthesizes recalled episodes + active beliefs + triples.
    let reflection = mem
        .reflect(&scope, "Gateway deploy_target", &RecallOptions::default())
        .expect("reflect");
    assert!(!reflection.episodes.is_empty());
    assert!(!reflection.active_beliefs.is_empty());
    assert!(reflection.summary_text.contains("eu-west-1"));
    assert!(
        !reflection
            .episodes
            .iter()
            .any(|h| h.episode.id == report.promoted_episode_ids[1]),
        "superseded us-east-1 episode must not surface in reflection"
    );

    // 1. memory_edit::Update updates content + FTS5 index + digest/blob
    let ep_gateway_id = report.promoted_episode_ids[0].clone();
    let updated = mem
        .edit_memory(MemoryEditOp::Update {
            episode_id: ep_gateway_id.clone(),
            new_content: "Gateway depends on Valkey Sentinel cluster".to_owned(),
            new_embedding: None,
        })
        .expect("update episode");
    assert_eq!(updated.action, "update");
    assert!(updated
        .episode
        .as_ref()
        .unwrap()
        .content
        .contains("Valkey"));

    let valkey_hits = mem
        .recall(&scope, "Valkey Sentinel", &RecallOptions::default())
        .expect("recall updated content");
    assert_eq!(valkey_hits[0].episode.id, ep_gateway_id);
    assert!(valkey_hits[0]
        .voice_scores
        .contains_key(&PolyphonicVoice::Fts));

    // 2. memory_edit::Forget hides episode & removes FTS/facts/triples
    let forget_res = mem
        .edit_memory(MemoryEditOp::Forget {
            episode_id: ep_gateway_id.clone(),
        })
        .expect("forget episode");
    assert_eq!(forget_res.action, "forget");
    assert!(forget_res.episode.as_ref().unwrap().forgotten);

    let after_forget = mem
        .recall(&scope, "Valkey Sentinel", &RecallOptions::default())
        .expect("recall after forget");
    assert!(!after_forget.iter().any(|h| h.episode.id == ep_gateway_id));

    // 3. memory_edit::Invalidate marks episode invalidated + removes FTS + supersedes beliefs
    let ep_eu_id = report.promoted_episode_ids[2].clone();
    let inv_res = mem
        .edit_memory(MemoryEditOp::Invalidate {
            episode_id: ep_eu_id.clone(),
            reason: "region decommissioned".to_owned(),
        })
        .expect("invalidate episode");
    assert_eq!(inv_res.action, "invalidate");
    let inv_ep = inv_res.episode.unwrap();
    assert!(inv_ep.invalidated);
    assert_eq!(
        inv_ep.metadata.get("invalidation_reason").and_then(|v| v.as_str()),
        Some("region decommissioned")
    );

    let after_inv = mem
        .recall(&scope, "eu-west-1 deploy_target", &RecallOptions::default())
        .expect("recall after invalidate");
    assert!(
        after_inv.is_empty(),
        "no active episodes should remain after forgetting & invalidating all active episodes"
    );
}

/// Test 5: `oms_sdk::MemorySystem` compliance — idempotent `retain_exchange`, scope-isolated
/// `retrieve_contributions` (never targeting `SystemInstructions`), hard `delete_scope` across
/// ALL tables + FTS5 rows, file-backed WAL mode, and valid `oms-module.toml` manifest.
#[tokio::test]
async fn test_5_oms_sdk_memory_system_compliance_and_hard_delete() {
    // Validate oms-module.toml parses cleanly against oms-contracts::ModuleManifest.
    let manifest_src = include_str!("../oms-module.toml");
    let manifest = ModuleManifest::from_toml_str(manifest_src).expect("valid oms-module.toml");
    assert_eq!(manifest.module_id.as_str(), "oms/memory-mnemopi");
    assert_eq!(manifest.interfaces.len(), 1);

    // Open file-backed WAL store in a unique temp directory.
    let tmp_dir = std::env::temp_dir().join(format!(
        "oms-mnemopi-test-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let db_path = tmp_dir.join("mnemopi.sqlite3");
    let mem = MnemopiMemorySystem::open(&db_path).expect("open file-backed WAL mnemopi");

    assert_eq!(mem.module_identity().module_id.as_str(), "oms/memory-mnemopi");

    let session_a = SessionId::new(101);
    let branch_a = BranchId::new(1);
    let scope_a = ExecutionContextScope::Session {
        session_id: session_a,
        branch_id: branch_a,
    };
    let scope_b = ExecutionContextScope::Session {
        session_id: SessionId::new(202),
        branch_id: BranchId::new(1),
    };
    let skey_a = scope_key(&scope_a);
    let skey_b = scope_key(&scope_b);

    // 1. Idempotent `retain_exchange`
    let idem_key = IdempotencyKey::new("exchange:1:oms/memory-mnemopi").unwrap();
    let rec = RetentionRecord {
        idempotency_key: idem_key.clone(),
        exchange_entry_id: 1,
        module_id: ModuleId::new("oms/memory-mnemopi").unwrap(),
        session_id: session_a,
        branch_id: branch_a,
        status: RetentionStatus::RetentionRequested,
        payload_ref: BlobRef::new("blob:sha256:0000000000000000000000000000000000000000000000000000000000000001").unwrap(),
        created_at_unix_ms: 1_750_000_000_000,
        acknowledged_at_unix_ms: None,
    };
    mem.retain_exchange(rec.clone())
        .await
        .expect("first retain_exchange");
    mem.retain_exchange(rec.clone())
        .await
        .expect("duplicate retain_exchange must be idempotent");
    assert!(mem.is_retained(&idem_key).unwrap());
    assert_eq!(
        mem.retention_count(session_a).unwrap(),
        1,
        "duplicate retain_exchange must not create duplicate rows"
    );

    // 2. Populate scope_a and scope_b across EVERY table (including forbidden placement sanitization!)
    let mut ep_a_in = NewEpisodeInput::new(&skey_a, "Scope A secret architecture note on FTS5");
    // Attempt privileged SystemInstructions placement -> MUST be sanitized to TurnLocalRecall!
    ep_a_in.placement = PromptRegion::SystemInstructions;
    let ep_a = mem.insert_episode(ep_a_in).expect("insert ep_a");
    mem.insert_fact(&skey_a, &ep_a.id, "ScopeA", "uses", "FTS5", 0.9)
        .expect("fact a");
    mem.insert_triple(&skey_a, &ep_a.id, "ScopeA", "uses", "FTS5", 1.0)
        .expect("triple a");
    mem.observe_belief(BeliefObservation::new(&skey_a, "scope_a:db", "sqlite", &ep_a.id))
        .expect("belief a");
    mem.record_reward(&skey_a, &ep_a.id, true, None)
        .expect("reward a");

    let mut ep_b_in = NewEpisodeInput::new(&skey_b, "Scope B isolated memory on FTS5");
    ep_b_in.placement = PromptRegion::SessionStartMemory;
    let ep_b = mem.insert_episode(ep_b_in).expect("insert ep_b");
    mem.insert_fact(&skey_b, &ep_b.id, "ScopeB", "uses", "WAL", 0.9)
        .expect("fact b");

    // 3. Scope-isolated `retrieve_contributions` + NEVER SystemInstructions!
    let contribs_a = mem
        .retrieve_contributions(session_a, branch_a, "FTS5 architecture", &scope_a)
        .await
        .expect("retrieve scope_a");
    assert_eq!(contribs_a.len(), 1);
    assert_eq!(contribs_a[0].scope, scope_a);
    assert_ne!(
        contribs_a[0].placement,
        PromptRegion::SystemInstructions,
        "MemorySystem MUST NEVER emit PromptRegion::SystemInstructions"
    );
    assert_eq!(contribs_a[0].placement, PromptRegion::TurnLocalRecall);
    let bytes_a = mem
        .load_contribution_bytes(&contribs_a[0].content_ref)
        .expect("load blob a");
    assert_eq!(
        String::from_utf8(bytes_a).unwrap(),
        "Scope A secret architecture note on FTS5"
    );

    let contribs_b = mem
        .retrieve_contributions(SessionId::new(202), BranchId::new(1), "FTS5", &scope_b)
        .await
        .expect("retrieve scope_b");
    assert_eq!(contribs_b.len(), 1);
    assert_eq!(contribs_b[0].placement, PromptRegion::SessionStartMemory);

    // 4. Hard `delete_scope` removes ALL rows for scope_a (including FTS5!) while leaving scope_b intact.
    assert_eq!(mem.fts_total_count().unwrap(), 2);
    mem.delete_scope(&scope_a)
        .await
        .expect("hard delete scope_a");
    assert!(mem.is_scope_deleted(&scope_a).unwrap());

    let counts_a = mem.scope_counts(&scope_a).unwrap();
    assert_eq!(counts_a.working_memory, 0);
    assert_eq!(counts_a.episodic_memory, 0);
    assert_eq!(counts_a.fts_episodes, 0);
    assert_eq!(counts_a.facts, 0);
    assert_eq!(counts_a.triples, 0);
    assert_eq!(counts_a.belief_ledger, 0);
    assert_eq!(counts_a.reward_ledger, 0);
    assert_eq!(counts_a.contribution_blobs, 0);
    assert_eq!(counts_a.retention_log, 0);
    // FTS total count dropped from 2 -> 1 (only scope_b remains in fts_episodes!).
    assert_eq!(mem.fts_total_count().unwrap(), 1);

    let contribs_a_after = mem
        .retrieve_contributions(session_a, branch_a, "FTS5 architecture", &scope_a)
        .await
        .expect("retrieve deleted scope_a");
    assert!(contribs_a_after.is_empty());

    // Scope B remains completely intact!
    let contribs_b_after = mem
        .retrieve_contributions(SessionId::new(202), BranchId::new(1), "FTS5", &scope_b)
        .await
        .expect("retrieve intact scope_b");
    assert_eq!(contribs_b_after.len(), 1);

    // Clean up temporary directory.
    drop(mem);
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn h17_unicode_case_expansion_does_not_panic_in_relation_extraction_or_consolidation() {
    // Turkish dotted capital 'İ' (U+0130, 2 UTF-8 bytes) expands to 3 bytes under `.to_lowercase()`,
    // which previously shifted byte indices and panicked when slicing `sentence`.
    let r1 = extract_relations_from_text("İİ is x");
    assert_eq!(r1.len(), 1);
    assert_eq!(r1[0].subject, "İİ");
    assert_eq!(r1[0].predicate, "is");
    assert_eq!(r1[0].object, "x");

    let r2 = extract_relations_from_text("İa is é");
    assert_eq!(r2.len(), 1);
    assert_eq!(r2[0].subject, "İa");
    assert_eq!(r2[0].predicate, "is");
    assert_eq!(r2[0].object, "é");

    let r3 = extract_relations_from_text("correction: İİ is y");
    assert_eq!(r3.len(), 1);
    assert!(r3[0].is_correction);
    assert_eq!(r3[0].subject, "İİ");
    assert_eq!(r3[0].object, "y");

    // End-to-end working -> episodic consolidation with Unicode expanding text must succeed cleanly.
    let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
    let scope = test_scope("unicode-consolidate");
    let skey = scope_key(&scope);
    mem.retain_working(WorkingMemoryInput::new(&skey, "sess-u", "İİ is x; İa is é"))
        .expect("retain working");
    let report = mem.consolidate(&scope).expect("consolidate without panic");
    assert_eq!(report.promoted_episode_ids.len(), 1);
    assert_eq!(report.extracted_facts, 2);
    assert_eq!(report.extracted_triples, 2);
}

#[tokio::test]
async fn h18_cross_scope_identical_content_blobs_survive_sibling_delete_scope() {
    let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
    let scope_a = test_scope("tenant-scope-a");
    let scope_b = test_scope("tenant-scope-b");
    let skey_a = scope_key(&scope_a);
    let skey_b = scope_key(&scope_b);

    let shared_secret = "Shared identical architecture guidance blob content";
    let ep_a = mem
        .insert_episode(NewEpisodeInput::new(&skey_a, shared_secret))
        .expect("insert ep_a");
    // Scope B inserts the exact same content (same SHA-256 `blob_ref`)!
    let ep_b = mem
        .insert_episode(NewEpisodeInput::new(&skey_b, shared_secret))
        .expect("insert ep_b");
    assert_eq!(ep_a.blob_ref, ep_b.blob_ref);

    // Deleting Scope B must NOT delete Scope A's blob ownership or bytes!
    mem.delete_scope(&scope_b)
        .await
        .expect("delete scope_b");

    // Scope B's scoped lookup is gone (NotFound).
    let b_err = mem
        .load_contribution_bytes_scoped(&scope_b, &ep_b.blob_ref)
        .expect_err("deleted scope B must no longer own blob");
    assert!(matches!(b_err, MnemopiError::NotFound(_)), "{b_err:?}");

    // Scope A's blob MUST remain readable via both scoped and unscoped loaders!
    let bytes_scoped_a = mem
        .load_contribution_bytes_scoped(&scope_a, &ep_a.blob_ref)
        .expect("scope A scoped blob must survive sibling delete_scope");
    assert_eq!(bytes_scoped_a, shared_secret.as_bytes());

    let bytes_unscoped = mem
        .load_contribution_bytes(&ep_a.blob_ref)
        .expect("unscoped blob lookup must still find scope A's intact copy");
    assert_eq!(bytes_unscoped, shared_secret.as_bytes());
    assert_eq!(mem.scope_counts(&scope_a).unwrap().contribution_blobs, 1);
    assert_eq!(mem.scope_counts(&scope_b).unwrap().contribution_blobs, 0);
}

#[test]
fn m8_non_finite_floats_are_sanitized_before_sqlite_and_recall() {
    let mem = MnemopiMemorySystem::open_in_memory().expect("open mnemopi");
    let scope = test_scope("nan-float-guard");
    let skey = scope_key(&scope);

    // 1. Working memory with NaN / +Inf / -Inf importance must not violate NOT NULL constraints.
    for bad_imp in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut wm = WorkingMemoryInput::new(&skey, "sess-nan", "Redis caches hot session data");
        wm.importance = bad_imp;
        let saved = mem.retain_working(wm).expect("working insert guards non-finite float");
        assert!(saved.importance.is_finite());
        assert!((0.0..=1.0).contains(&saved.importance));
    }

    // 2. Episodic memory, facts, and triples with NaN / ±INFINITY must bind finite values.
    let mut ep_in = NewEpisodeInput::new(&skey, "Postgres stores durable ledger records");
    ep_in.importance = f64::NAN;
    let ep = mem
        .insert_episode(ep_in)
        .expect("episode insert guards NaN importance");
    assert!(ep.importance.is_finite());
    assert!((0.0..=1.0).contains(&ep.importance));

    let fact = mem
        .insert_fact(&skey, &ep.id, "Postgres", "stores", "ledger", f64::NAN)
        .expect("fact insert guards NaN confidence");
    assert!(fact.confidence.is_finite());
    assert!((0.0..=1.0).contains(&fact.confidence));

    let triple = mem
        .insert_triple(&skey, &ep.id, "Postgres", "stores", "ledger", f64::INFINITY)
        .expect("triple insert guards INFINITY weight");
    assert!(triple.weight.is_finite());
    assert!((0.0..=10.0).contains(&triple.weight));

    // 3. Recall with NaN / non-finite options produces strictly finite scores.
    let hits = mem
        .recall(
            &scope,
            "Postgres ledger",
            &RecallOptions {
                top_k: 5,
                rrf_k: f64::NAN,
                mmr_lambda: f64::NAN,
                near_duplicate_jaccard: Some(f64::NAN),
                temporal_decay_days: f64::NEG_INFINITY,
                min_vector_cosine: f64::NAN,
                ..RecallOptions::default()
            },
        )
        .expect("recall must tolerate non-finite options cleanly");
    assert!(!hits.is_empty());
    for hit in hits {
        assert!(hit.score.is_finite(), "hit score must be finite: {hit:?}");
        assert!(hit.rrf_score.is_finite());
    }
}
