//! Regression and invariant integration tests covering credential scrubbing on malformed HTTP 200
//! responses, monotonic hybrid+polyphonic fusion with MMR & `exclude_session`, per-row embedding
//! fingerprint integrity, strict scope isolation in lifecycle hooks, immediate in-flight HTTP
//! cancellation, and automatic `embedding_metadata` seeding on fresh writes and migrations.

use std::{
    fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, ContentDigest, ExecutionContextScope, IdempotencyKey, ModuleId,
    RetentionRecord, RetentionStatus, SecretHandleId, SessionId, TurnId,
};
use oms_memory_mnemopi::{
    EmbeddingFingerprint, EmbeddingProvider, HASH_NGRAM_PROVIDER_ID, HashNgramEmbeddingProvider,
    HybridRerankConfig, LocalDaemonEmbeddingConfig, LocalDenseEmbeddingProvider,
    LocalEmbeddingRunner, MemoryVisibilityScope, MnemopiError, MnemopiMemorySystem,
    NewEpisodeInput, OpenAiCompatibleEmbeddingProvider, OpenAiEmbeddingConfig, RecallOptions,
    ScopedRecallOptions, ToolOutcomeHookInput, TurnBeliefClaim, TurnCompletedHookInput,
    WorkingMemoryInput, hash_ngram_embed, hybrid_dense_lexical_recall, register_embedding_secret,
    scope_key,
};
use oms_provider_support::retry::RetryPolicy;
use oms_sdk::{CancelSignal, MemorySystem};
use oms_security_runtime::{LiveEpochFence, ScopedHttpCredentialBroker, StreamingLiteralRedactor};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
};

fn project_scope(label: &str) -> ExecutionContextScope {
    ExecutionContextScope::Project {
        project_fingerprint: ContentDigest::sha256_of(label.as_bytes()),
        label: Some(label.to_owned()),
    }
}

fn unique_temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "oms-mnemopi-inv-{label}-{}",
        uuid::Uuid::new_v4().simple()
    ));
    fs::create_dir_all(&dir).expect("create temp test directory");
    dir
}

async fn drain_http_request(stream: &mut TcpStream) {
    let mut raw = Vec::new();
    let mut buf = [0_u8; 4096];
    let header_end;
    loop {
        let read_len = stream.read(&mut buf).await.expect("read request bytes");
        if read_len == 0 {
            return;
        }
        raw.extend_from_slice(&buf[..read_len]);
        if let Some(pos) = raw.windows(4).position(|win| win == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
    }
    let head = String::from_utf8_lossy(&raw[..header_end]);
    let content_length = head
        .lines()
        .find_map(|line| {
            let (name, val) = line.split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case("content-length")
                .then(|| val.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    while raw.len() < header_end + content_length {
        let read_len = stream.read(&mut buf).await.expect("read body bytes");
        if read_len == 0 {
            break;
        }
        raw.extend_from_slice(&buf[..read_len]);
    }
}

async fn spawn_static_http_server(bodies: Vec<String>) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback server");
    let addr = listener.local_addr().expect("local_addr");
    let seq = Arc::new(AtomicUsize::new(0));
    let handle = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            drain_http_request(&mut stream).await;
            let idx = seq.fetch_add(1, Ordering::SeqCst);
            let body = bodies
                .get(idx)
                .or_else(|| bodies.last())
                .cloned()
                .unwrap_or_default();
            let wire = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream
                .write_all(wire.as_bytes())
                .await
                .expect("write mock HTTP response");
            stream.shutdown().await.expect("shutdown mock TCP stream");
        }
    });
    (format!("http://{addr}"), handle)
}

async fn spawn_hanging_http_server() -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind hanging server");
    let addr = listener.local_addr().expect("local_addr");
    let handle = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            tokio::spawn(async move {
                drain_http_request(&mut stream).await;
                tokio::time::sleep(Duration::from_secs(30)).await;
            });
        }
    });
    (format!("http://{addr}"), handle)
}

fn retention_record(
    key: &str,
    session_id: u64,
    entry_id: u64,
    payload: &[u8],
    created_at_unix_ms: u64,
) -> RetentionRecord {
    let digest = ContentDigest::sha256_of(payload);
    RetentionRecord {
        idempotency_key: IdempotencyKey::new(key).expect("idempotency key"),
        exchange_entry_id: entry_id,
        module_id: ModuleId::new("oms/memory-mnemopi").expect("module id"),
        session_id: SessionId::new(session_id),
        branch_id: BranchId::new(1),
        status: RetentionStatus::RetentionRequested,
        payload_ref: BlobRef::new(format!("blob:sha256:{}", digest.as_hex())).expect("blob ref"),
        created_at_unix_ms,
        acknowledged_at_unix_ms: None,
    }
}

#[derive(Debug)]
struct CountingLocalRunner {
    calls: AtomicUsize,
}

impl CountingLocalRunner {
    const fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl LocalEmbeddingRunner for CountingLocalRunner {
    fn runner_id(&self) -> &'static str {
        "local-counting:v1"
    }

    fn model_id(&self) -> &'static str {
        "counting-4d"
    }

    fn dimensions(&self) -> usize {
        4
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MnemopiError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(texts.iter().map(|_| vec![1.0_f32, 0.0, 0.0, 0.0]).collect())
    }
}

#[derive(Debug)]
struct MalformedVectorProvider {
    dimensions: usize,
    output: Vec<f32>,
}

#[async_trait]
impl EmbeddingProvider for MalformedVectorProvider {
    fn provider_id(&self) -> &'static str {
        "malformed-test:v1"
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MnemopiError> {
        Ok(texts.iter().map(|_| self.output.clone()).collect())
    }
}

#[tokio::test]
async fn http_ok_malformed_embedding_json_scrubs_credentials_and_opaque_broker_secrets() {
    let bearer_secret = "sk-live-http-200-echo-secret-99887766";
    let opaque_secret = "opaque_gateway_secret_token_alpha_beta_gamma";
    let (base_url, server) = spawn_static_http_server(vec![
        format!(r#"{{"data": "Bearer {bearer_secret}"}}"#),
        format!(r#"{{"data": "{opaque_secret}"}}"#),
        format!(r#"{{"embeddings": "Bearer {bearer_secret}"}}"#),
        format!(r#"{{"embeddings": "{opaque_secret}"}}"#),
    ])
    .await;

    let epochs = LiveEpochFence::initial();
    let redactor = StreamingLiteralRedactor::with_default_limit(Vec::new()).expect("redactor");
    let broker = Arc::new(
        ScopedHttpCredentialBroker::new(epochs)
            .expect("broker")
            .with_redactor(redactor),
    );
    let handle = SecretHandleId::new("opaque-embed-key").expect("handle");
    register_embedding_secret(&broker, handle.clone(), opaque_secret, &base_url)
        .expect("register opaque secret");

    let openai_cfg = OpenAiEmbeddingConfig::new(&base_url, "text-embedding-3-small", 4)
        .with_secret_handle(handle)
        .with_retry_policy(RetryPolicy::no_retry());
    let openai_provider =
        OpenAiCompatibleEmbeddingProvider::new(openai_cfg, Arc::clone(&broker)).expect("openai");

    let err_bearer = openai_provider
        .embed_one("trigger bearer echo")
        .await
        .expect_err("malformed HTTP 200 JSON must fail");
    let msg_bearer = err_bearer.to_string();
    assert!(
        !msg_bearer.contains(bearer_secret),
        "OpenAI HTTP 200 parse error leaked bearer secret: {msg_bearer}"
    );

    let err_opaque = openai_provider
        .embed_one("trigger opaque echo")
        .await
        .expect_err("malformed HTTP 200 JSON must fail");
    let msg_opaque = err_opaque.to_string();
    assert!(
        !msg_opaque.contains(opaque_secret),
        "OpenAI HTTP 200 parse error leaked broker-registered opaque secret: {msg_opaque}"
    );

    // LocalDaemonEmbeddingRunner must reject query strings & fragments and scrub HTTP 200 parse errors.
    assert!(
        LocalDenseEmbeddingProvider::daemon(
            &LocalDaemonEmbeddingConfig::new(format!("{base_url}/embed?token=abc"), "local-bge", 4),
            Arc::clone(&broker),
        )
        .is_err(),
        "loopback daemon endpoint must reject query strings"
    );
    assert!(
        LocalDenseEmbeddingProvider::daemon(
            &LocalDaemonEmbeddingConfig::new(format!("{base_url}/embed#frag"), "local-bge", 4),
            Arc::clone(&broker),
        )
        .is_err(),
        "loopback daemon endpoint must reject URL fragments"
    );

    let daemon_provider = LocalDenseEmbeddingProvider::daemon(
        &LocalDaemonEmbeddingConfig::new(format!("{base_url}/embed"), "local-bge", 4)
            .with_retry_policy(RetryPolicy::no_retry()),
        Arc::clone(&broker),
    )
    .expect("loopback daemon");

    let daemon_err_bearer = daemon_provider
        .embed_one("daemon bearer echo")
        .await
        .expect_err("malformed daemon HTTP 200 JSON must fail");
    assert!(
        !daemon_err_bearer.to_string().contains(bearer_secret),
        "daemon HTTP 200 parse error leaked bearer secret: {daemon_err_bearer}"
    );

    let daemon_err_opaque = daemon_provider
        .embed_one("daemon opaque echo")
        .await
        .expect_err("malformed daemon HTTP 200 JSON must fail");
    assert!(
        !daemon_err_opaque.to_string().contains(opaque_secret),
        "daemon HTTP 200 parse error leaked opaque secret: {daemon_err_opaque}"
    );

    server.abort();
}

#[tokio::test]
async fn scoped_hybrid_recall_preserves_monotonic_joint_ranking_mmr_and_exclude_session() {
    let provider: Arc<dyn EmbeddingProvider> = Arc::new(
        LocalDenseEmbeddingProvider::with_runner(Arc::new(CountingLocalRunner::new())).unwrap(),
    );
    let mem = MnemopiMemorySystem::open_in_memory()
        .expect("open mnemopi")
        .with_embedding_provider(provider);
    let scope = project_scope("hybrid-fusion-invariants");
    let skey = scope_key(&scope);

    // 1. Strong joint hit: exact FTS + perfect cosine [1, 0, 0, 0] + highest recency/importance.
    let mut joint_in = NewEpisodeInput::new(
        &skey,
        "PostgreSQL vacuum autovacuum tuning reduces WAL bloat in production clusters",
    );
    joint_in.importance = 0.9;
    joint_in.created_at_ms = Some(1_760_000_005_000);
    joint_in.embedding = Some(vec![1.0_f32, 0.0, 0.0, 0.0]);
    let ep_joint = mem
        .insert_episode_embedded(joint_in)
        .await
        .expect("insert joint episode");

    // 2. Near-duplicate of ep_joint (Jaccard > 0.8) with slightly lower cosine -> MUST be filtered by MMR!
    let mut dup_in = NewEpisodeInput::new(
        &skey,
        "PostgreSQL vacuum autovacuum tuning reduces WAL bloat in production clusters!",
    );
    dup_in.importance = 0.4;
    dup_in.created_at_ms = Some(1_760_000_001_000);
    dup_in.embedding = Some(vec![0.98_f32, 0.199, 0.0, 0.0]);
    let ep_dup = mem
        .insert_episode_embedded(dup_in)
        .await
        .expect("insert near-duplicate episode");

    // 3. Weaker hybrid-only semantic hit (zero lexical overlap, moderate cosine = 0.60, old timestamp
    //    and excluded from vector_voice via higher min_vector_cosine so it enters ONLY via hybrid).
    let mut hybrid_only_in = NewEpisodeInput::new(
        &skey,
        "Storage compaction background daemon manages page reclamation schedules",
    );
    hybrid_only_in.created_at_ms = Some(1_000);
    hybrid_only_in.embedding = Some(vec![0.6_f32, 0.8, 0.0, 0.0]);
    let ep_hybrid_only = mem
        .insert_episode_embedded(hybrid_only_in)
        .await
        .expect("insert hybrid-only episode");

    // Recall with min_vector_cosine = 0.90 so ep_hybrid_only (cos=0.60) is absent from vector voice
    // while hybrid_rerank (min_dense_cosine = 0.05) surfaces it!
    let mut opts = ScopedRecallOptions {
        recall: RecallOptions {
            top_k: 5,
            min_vector_cosine: 0.90,
            near_duplicate_jaccard: Some(0.8),
            now_ms: Some(1_760_000_005_000),
            query_embedding: Some(vec![1.0_f32, 0.0, 0.0, 0.0]),
            ..RecallOptions::default()
        },
        hybrid_rerank: Some(HybridRerankConfig::default()),
        include_reflection: false,
        include_exchanges: false,
    };

    let result = mem
        .recall_scoped(
            &scope,
            MemoryVisibilityScope::Project,
            "PostgreSQL vacuum autovacuum WAL bloat",
            &opts,
        )
        .await
        .expect("scoped hybrid recall");

    let hit_ids: Vec<&str> = result
        .hits
        .iter()
        .map(|item| item.hit.episode.id.as_str())
        .collect();
    assert_eq!(
        hit_ids.first().copied(),
        Some(ep_joint.id.as_str()),
        "joint hit must outrank weaker hybrid-only hit; got {hit_ids:?}"
    );
    assert!(
        !hit_ids.contains(&ep_dup.id.as_str()),
        "MMR near-duplicate must not be re-inserted from hybrid_by_id; got {hit_ids:?}"
    );
    let hybrid_only_hit = result
        .hits
        .iter()
        .find(|item| item.hit.episode.id == ep_hybrid_only.id)
        .expect("hybrid-only semantic hit must be surfaced alongside joint hit");
    assert!(
        result.hits[0].hit.score > hybrid_only_hit.hit.score,
        "joint score ({}) must exceed hybrid-only score ({})",
        result.hits[0].hit.score,
        hybrid_only_hit.hit.score
    );

    // 4. Retain exchanges in current session 42 and earlier session 7 -> exclude_session(42)
    //    must block session 42 even when include_exchanges = true and hybrid_rerank = Some(_)!
    let payload_current = b"PostgreSQL vacuum autovacuum current session exchange";
    let payload_prior = b"PostgreSQL vacuum autovacuum earlier session exchange";
    mem.retain_exchange(
        retention_record("ret:cur:42", 42, 1, payload_current, 1_760_000_000_000),
        payload_current,
        &scope,
    )
    .await
    .expect("retain current session exchange");
    mem.retain_exchange(
        retention_record("ret:old:7", 7, 2, payload_prior, 1_760_000_000_001),
        payload_prior,
        &scope,
    )
    .await
    .expect("retain prior session exchange");

    opts.include_exchanges = true;
    opts.recall.exclude_session = Some(SessionId::new(42));
    opts.recall.near_duplicate_jaccard = None;
    opts.recall.top_k = 10;

    let excluded_res = mem
        .recall_scoped(
            &scope,
            MemoryVisibilityScope::Project,
            "PostgreSQL vacuum autovacuum exchange",
            &opts,
        )
        .await
        .expect("scoped recall with exclude_session");
    let excluded_ids: Vec<&str> = excluded_res
        .hits
        .iter()
        .map(|item| item.hit.episode.id.as_str())
        .collect();
    assert!(
        !excluded_ids.contains(&"ep_ret:cur:42"),
        "current session exchange must be excluded when hybrid_rerank is enabled; got {excluded_ids:?}"
    );
    assert!(
        excluded_ids.contains(&"ep_ret:old:7"),
        "earlier session exchange should still be recallable; got {excluded_ids:?}"
    );

    // Direct hybrid_dense_lexical_recall must also enforce exclude_session across FTS + dense scans.
    let direct_excl_cfg = HybridRerankConfig {
        include_exchanges: true,
        exclude_session: Some(SessionId::new(42)),
        ..HybridRerankConfig::default()
    };
    let direct_excl_hits = {
        let conn = mem.store().lock().expect("lock sqlite");
        hybrid_dense_lexical_recall(
            &conn,
            &skey,
            "PostgreSQL vacuum autovacuum exchange",
            &[1.0_f32, 0.0, 0.0, 0.0],
            10,
            &direct_excl_cfg,
        )
        .expect("direct hybrid recall with exclude_session")
    };
    let direct_excl_ids: Vec<&str> = direct_excl_hits
        .iter()
        .map(|hit| hit.episode.id.as_str())
        .collect();
    assert!(
        !direct_excl_ids.contains(&"ep_ret:cur:42"),
        "direct hybrid_dense_lexical_recall must exclude current session exchange; got {direct_excl_ids:?}"
    );
    assert!(
        direct_excl_ids.contains(&"ep_ret:old:7"),
        "direct hybrid_dense_lexical_recall must still recall prior session exchange; got {direct_excl_ids:?}"
    );

    // 5. NaN min_dense_cosine must be sanitized to default (0.05) instead of silently dropping dense-only hits.
    let nan_cfg = HybridRerankConfig {
        min_dense_cosine: f64::NAN,
        ..HybridRerankConfig::default()
    };
    let nan_hits = {
        let conn = mem.store().lock().expect("lock sqlite");
        hybrid_dense_lexical_recall(
            &conn,
            &skey,
            "zzznonexistenttoken",
            &[1.0_f32, 0.0, 0.0, 0.0],
            5,
            &nan_cfg,
        )
        .expect("hybrid recall with NaN min_dense_cosine")
    };
    assert!(
        nan_hits
            .iter()
            .any(|hit| hit.episode.id == ep_hybrid_only.id),
        "NaN min_dense_cosine must be sanitized so dense-only candidates are not dropped"
    );
}

#[tokio::test]
async fn retention_and_sync_consolidate_preserve_hash_ngram_fingerprint_for_default_provider() {
    let mem = MnemopiMemorySystem::open_in_memory().expect("open default mnemopi");
    let scope = project_scope("default-hash-ngram-health");
    let skey = scope_key(&scope);

    let payload = b"User asked about SQLite WAL checkpoint durability";
    mem.retain_exchange(
        retention_record("ret:health:1", 1, 1, payload, 1_760_000_000_000),
        payload,
        &scope,
    )
    .await
    .expect("retain exchange");

    mem.retain_working(WorkingMemoryInput::new(
        &skey,
        "sess-1",
        "Gateway depends on Redis for session rate limiting",
    ))
    .expect("stage working memory");
    let report = mem.consolidate(&scope).expect("sync consolidate");
    assert_eq!(report.promoted_episode_ids.len(), 1);

    let diag = mem.diagnose().expect("diagnose default provider db");
    assert!(
        diag.healthy,
        "default HashNgramEmbeddingProvider must report healthy after retention & sync consolidate: {diag:?}"
    );
    assert_eq!(diag.mismatched_embedding_episodes, 0);

    let stats = mem.stats().expect("stats");
    assert_eq!(stats.stale_embedding_episodes, 0);
    assert_eq!(
        stats
            .active_embedding
            .as_ref()
            .map(|fp| fp.provider_id.as_str()),
        Some(HASH_NGRAM_PROVIDER_ID)
    );

    let queue = mem
        .queue_status(Some(&scope), MemoryVisibilityScope::Project)
        .expect("queue_status");
    assert_eq!(queue.stale_embedding_episodes, 0);
    assert!(!queue.rebuild_recommended);
}

#[tokio::test]
async fn consolidation_never_misstamps_preexisting_same_dimension_working_vectors_with_active_model()
 {
    let scope = project_scope("same-dim-provenance");
    let skey = scope_key(&scope);

    // Attach a 128d TF-IDF dense provider — SAME dimension (128) as hash-ngram, DIFFERENT vector space!
    let tfidf_128: Arc<dyn EmbeddingProvider> =
        Arc::new(LocalDenseEmbeddingProvider::offline_tfidf(128).expect("tfidf 128d"));
    let mem = MnemopiMemorySystem::open_in_memory()
        .expect("open mnemopi")
        .with_embedding_provider(Arc::clone(&tfidf_128));

    // Stage an item via sync `retain_working` (which stores a 128d hash-ngram vector).
    mem.retain_working(WorkingMemoryInput::new(
        &skey,
        "legacy-sess",
        "Legacy 128d hash-ngram staged memory before dense provider switch",
    ))
    .expect("stage legacy working item");

    // Run `on_turn_completed` with auto_consolidate = true under the 128d TF-IDF dense provider.
    let turn = TurnCompletedHookInput::new(
        SessionId::new(20),
        BranchId::new(1),
        TurnId::new(1),
        scope.clone(),
        "Fresh dense 128d turn memory about Rust async runtimes",
        "Recorded fresh dense memory.",
    );
    let outcome = mem.on_turn_completed(turn).await.expect("turn hook");
    let consolidated = outcome.consolidation.expect("consolidation report");
    assert_eq!(consolidated.promoted_episode_ids.len(), 2);

    // The pre-existing hash-ngram row MUST retain its hash-ngram fingerprint so diagnose & rebuild catch it!
    let diag_before = mem.diagnose().expect("diagnose before rebuild");
    assert!(!diag_before.healthy);
    assert_eq!(
        diag_before.mismatched_embedding_episodes, 1,
        "pre-existing same-dimension hash-ngram row must remain flagged as stale: {diag_before:?}"
    );
    assert_eq!(mem.stats().expect("stats").stale_embedding_episodes, 1);

    let rebuild = mem.rebuild_embeddings().await.expect("rebuild stale row");
    assert_eq!(rebuild.episodes_reembedded, 1);
    assert_eq!(rebuild.episodes_skipped, 1);
    assert!(mem.diagnose().expect("diagnose after rebuild").healthy);
}

#[tokio::test]
async fn sync_and_rebuild_reject_non_finite_and_wrong_dimension_provider_vectors() {
    let scope = project_scope("reject-invalid-vectors");
    let skey = scope_key(&scope);

    // 1. Non-finite (NaN) vector must be rejected by both sync_cancellable and rebuild_embeddings.
    let nan_provider: Arc<dyn EmbeddingProvider> = Arc::new(MalformedVectorProvider {
        dimensions: 4,
        output: vec![1.0_f32, f32::NAN, 0.0, 0.0],
    });
    let mem_nan = MnemopiMemorySystem::open_in_memory()
        .expect("open mnemopi")
        .with_embedding_provider(nan_provider);
    mem_nan
        .retain_working(WorkingMemoryInput::new(&skey, "sess-1", "Pending item"))
        .expect("stage working");
    assert!(
        mem_nan
            .sync(&scope, MemoryVisibilityScope::Project)
            .await
            .is_err(),
        "sync must reject NaN vectors before writing to working_memory"
    );

    mem_nan
        .insert_episode(NewEpisodeInput::new(&skey, "Stored episode for rebuild"))
        .expect("insert episode");
    assert!(
        mem_nan.rebuild_embeddings().await.is_err(),
        "rebuild_embeddings must reject NaN vectors before updating episodic_memory"
    );

    // 2. Wrong-dimension vector must be rejected by sync_cancellable before touching SQLite.
    let wrong_dim_provider: Arc<dyn EmbeddingProvider> = Arc::new(MalformedVectorProvider {
        dimensions: 8,
        output: vec![1.0_f32, 0.0, 0.0],
    });
    let mem_dim = MnemopiMemorySystem::open_in_memory()
        .expect("open mnemopi")
        .with_embedding_provider(wrong_dim_provider);
    mem_dim
        .retain_working(WorkingMemoryInput::new(&skey, "sess-2", "Pending dim item"))
        .expect("stage working");
    assert!(
        mem_dim
            .sync(&scope, MemoryVisibilityScope::Project)
            .await
            .is_err(),
        "sync must reject wrong-dimension vectors before writing to working_memory"
    );
}

#[tokio::test]
async fn retrieve_contributions_invokes_non_default_dimension_hash_ngram_provider() {
    let provider_256: Arc<dyn EmbeddingProvider> =
        Arc::new(HashNgramEmbeddingProvider::new(256).expect("256d hash-ngram"));
    let mem = MnemopiMemorySystem::open_in_memory()
        .expect("open mnemopi")
        .with_embedding_provider(provider_256);
    let scope = project_scope("hash-ngram-256-retrieval");
    let skey = scope_key(&scope);

    // Target episode has NO lexical overlap with query and lower recency/importance than the decoy,
    // but carries the exact 256d hash-ngram vector for the query.
    let mut ep_target_in = NewEpisodeInput::new(&skey, "alpha zeta placeholder");
    ep_target_in.created_at_ms = Some(1_000);
    ep_target_in.importance = 0.1;
    ep_target_in.embedding = Some(hash_ngram_embed("quantum_lattice_retrieval_probe", 256));
    let ep_target = mem
        .insert_episode_embedded(ep_target_in)
        .await
        .expect("insert 256d target");

    let mut ep_decoy_in = NewEpisodeInput::new(&skey, "omega theta recent note");
    ep_decoy_in.importance = 1.0;
    ep_decoy_in.embedding = Some(hash_ngram_embed("unrelated garden flowers", 256));
    let _ep_decoy = mem
        .insert_episode_embedded(ep_decoy_in)
        .await
        .expect("insert 256d decoy");

    let contributions = mem
        .retrieve_contributions(
            SessionId::new(1),
            BranchId::new(1),
            "quantum_lattice_retrieval_probe",
            &scope,
        )
        .await
        .expect("retrieve contributions");
    assert!(!contributions.is_empty(), "expected recalled contributions");
    assert_eq!(
        contributions[0].contribution_id,
        format!("mnemopi:{}", ep_target.id),
        "256d HashNgramEmbeddingProvider must embed the query at 256d so the 256d target ranks #1"
    );
}

#[tokio::test]
async fn lifecycle_hooks_enforce_scope_isolation_for_consolidation_belief_anchoring_and_single_embed()
 {
    let runner = Arc::new(CountingLocalRunner::new());
    let provider: Arc<dyn EmbeddingProvider> =
        Arc::new(LocalDenseEmbeddingProvider::with_runner(Arc::clone(&runner) as _).unwrap());
    let mem = MnemopiMemorySystem::open_in_memory()
        .expect("open mnemopi")
        .with_embedding_provider(provider);

    let proj = project_scope("hook-isolation-proj");
    let proj_key = scope_key(&proj);
    let global_key = scope_key(&ExecutionContextScope::UserGlobal);

    // Stage a pending working item in UserGlobal BEFORE running a Combined project turn hook.
    mem.retain_working(WorkingMemoryInput::new(
        &global_key,
        "global-sess",
        "UserGlobal pending note that must NOT be consolidated by a project turn hook",
    ))
    .expect("stage global working item");

    let mut turn = TurnCompletedHookInput::new(
        SessionId::new(33),
        BranchId::new(1),
        TurnId::new(5),
        proj.clone(),
        "Project database engine is PostgreSQL",
        "Noted PostgreSQL for project.",
    );
    turn.visibility = MemoryVisibilityScope::Combined;
    turn.auto_consolidate = true;
    turn.synthesize_reflection = true;
    turn.explicit_beliefs = vec![
        TurnBeliefClaim::new("project:db", "postgresql")
            .with_visibility(MemoryVisibilityScope::Project),
        TurnBeliefClaim::new("global:editor", "neovim")
            .with_visibility(MemoryVisibilityScope::Global),
    ];

    let turn_out = mem.on_turn_completed(turn).await.expect("turn hook");

    // 1. embed_text_best_effort must run ONLY ONCE even when synthesize_reflection = true!
    assert_eq!(
        runner.calls.load(Ordering::SeqCst),
        1,
        "on_turn_completed must reuse staged_embedding for reflection instead of embedding twice"
    );

    // 2. UserGlobal working memory must remain untouched (unconsolidated)!
    let global_queue = mem
        .queue_status(Some(&proj), MemoryVisibilityScope::Global)
        .expect("global queue status");
    assert_eq!(
        global_queue.pending_working_items, 1,
        "Combined project turn hook must NOT consolidate UserGlobal working memory"
    );
    let turn_cons = turn_out.consolidation.expect("project consolidation");
    assert_eq!(turn_cons.promoted_episode_ids.len(), 1);
    let proj_ep_id = &turn_cons.promoted_episode_ids[0];
    let proj_ep = mem
        .get_episode(proj_ep_id)
        .expect("get ep")
        .expect("ep exists");
    assert_eq!(proj_ep.scope_key, proj_key);

    // 3. Project belief is anchored to the Project episode; Global belief uses turn anchor (never Project ID).
    assert_eq!(turn_out.beliefs_observed.len(), 2);
    assert_eq!(turn_out.beliefs_observed[0].belief.scope_key, proj_key);
    assert_eq!(turn_out.beliefs_observed[0].belief.episode_id, *proj_ep_id);
    assert_eq!(turn_out.beliefs_observed[1].belief.scope_key, global_key);
    assert_eq!(
        turn_out.beliefs_observed[1].belief.episode_id,
        "turn:33:1:5"
    );

    // 4. on_tool_outcome: Project write scope + Global belief claim must NOT anchor to Project episode ID!
    let mut tool_proj_to_global = ToolOutcomeHookInput::new(
        SessionId::new(33),
        BranchId::new(1),
        TurnId::new(6),
        proj.clone(),
        "cargo_clippy",
        true,
    );
    tool_proj_to_global.visibility = MemoryVisibilityScope::Project;
    tool_proj_to_global.summary = "Project clippy succeeded cleanly".to_owned();
    tool_proj_to_global.retain_as_working = true;
    tool_proj_to_global.auto_consolidate = true;
    tool_proj_to_global.belief_observation = Some(
        TurnBeliefClaim::new("global:linter", "clippy")
            .with_visibility(MemoryVisibilityScope::Global),
    );
    let tool_out_1 = mem
        .on_tool_outcome(tool_proj_to_global)
        .await
        .expect("tool outcome proj->global");
    let global_belief = tool_out_1.belief_outcome.expect("global tool belief");
    assert_eq!(global_belief.belief.scope_key, global_key);
    assert_eq!(global_belief.belief.episode_id, "tool:cargo_clippy:33:6");

    // 5. on_tool_outcome: Global write scope + Project belief claim must NOT anchor to Global episode ID!
    let mut tool_global_to_proj = ToolOutcomeHookInput::new(
        SessionId::new(33),
        BranchId::new(1),
        TurnId::new(7),
        proj.clone(),
        "rustfmt",
        true,
    );
    tool_global_to_proj.visibility = MemoryVisibilityScope::Global;
    tool_global_to_proj.summary = "Global formatting check passed".to_owned();
    tool_global_to_proj.retain_as_working = true;
    tool_global_to_proj.auto_consolidate = false;
    tool_global_to_proj.belief_observation = Some(
        TurnBeliefClaim::new("project:formatter", "rustfmt")
            .with_visibility(MemoryVisibilityScope::Project),
    );
    let tool_out_2 = mem
        .on_tool_outcome(tool_global_to_proj)
        .await
        .expect("tool outcome global->proj");
    let proj_belief = tool_out_2.belief_outcome.expect("project tool belief");
    assert_eq!(proj_belief.belief.scope_key, proj_key);
    assert_eq!(proj_belief.belief.episode_id, "tool:rustfmt:33:7");
}

#[tokio::test]
async fn inflight_embedding_http_requests_cancel_immediately_without_waiting_for_timeout() {
    let (base_url, server) = spawn_hanging_http_server().await;
    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());

    // 1. OpenAiCompatibleEmbeddingProvider cancels an in-flight HTTP call promptly.
    let openai_provider = OpenAiCompatibleEmbeddingProvider::new(
        OpenAiEmbeddingConfig::new(&base_url, "text-embedding-3-small", 4)
            .with_timeout_ms(10_000)
            .with_retry_policy(RetryPolicy::no_retry()),
        Arc::clone(&broker),
    )
    .expect("openai provider");

    let (openai_cancel_sender, openai_cancel_signal) = CancelSignal::channel();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(40)).await;
        openai_cancel_sender
            .send(true)
            .expect("signal OpenAI cancellation");
    });
    let openai_started = Instant::now();
    let openai_err = openai_provider
        .embed_batch_cancellable(&["hang forever".to_owned()], &openai_cancel_signal)
        .await
        .expect_err("in-flight OpenAI request must cancel");
    let openai_elapsed = openai_started.elapsed();
    assert!(
        openai_err.to_string().contains("cancelled"),
        "expected cancellation error, got: {openai_err}"
    );
    assert!(
        openai_elapsed < Duration::from_secs(2),
        "OpenAI cancellation waited too long ({openai_elapsed:?} vs 10s timeout)"
    );

    // 2. LocalDaemonEmbeddingRunner cancels an in-flight HTTP call promptly.
    let daemon_provider = LocalDenseEmbeddingProvider::daemon(
        &LocalDaemonEmbeddingConfig::new(format!("{base_url}/embed"), "bge-local", 4)
            .with_timeout_ms(10_000)
            .with_retry_policy(RetryPolicy::no_retry()),
        Arc::clone(&broker),
    )
    .expect("daemon provider");

    let (daemon_cancel_sender, daemon_cancel_signal) = CancelSignal::channel();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(40)).await;
        daemon_cancel_sender
            .send(true)
            .expect("signal daemon cancellation");
    });
    let daemon_started = Instant::now();
    let daemon_err = daemon_provider
        .embed_batch_cancellable(&["hang daemon forever".to_owned()], &daemon_cancel_signal)
        .await
        .expect_err("in-flight daemon request must cancel");
    let daemon_elapsed = daemon_started.elapsed();
    assert!(
        daemon_err.to_string().contains("cancelled"),
        "expected cancellation error, got: {daemon_err}"
    );
    assert!(
        daemon_elapsed < Duration::from_secs(2),
        "local daemon cancellation waited too long ({daemon_elapsed:?} vs 10s timeout)"
    );

    server.abort();
}

#[tokio::test]
async fn first_provider_switch_reports_model_and_dimension_changes_for_fresh_and_migrated_dbs() {
    let dir = unique_temp_dir("auto-seed-metadata");
    let scope = project_scope("auto-seed-workspace");
    let skey = scope_key(&scope);

    // Part A: Fresh DB populated with insert_episode_embedded WITHOUT calling an initial no-op rebuild.
    let fresh_path = dir.join("fresh.sqlite");
    {
        let mem_first = MnemopiMemorySystem::open(&fresh_path).expect("open fresh db");
        mem_first
            .insert_episode_embedded(NewEpisodeInput::new(
                &skey,
                "Initial architectural note embedded with default provider",
            ))
            .await
            .expect("insert embedded episode");
        assert_eq!(
            mem_first
                .store()
                .active_embedding_fingerprint()
                .expect("read seeded metadata"),
            Some(EmbeddingFingerprint::hash_ngram(128))
        );
        drop(mem_first);
    }
    {
        let tfidf_64: Arc<dyn EmbeddingProvider> =
            Arc::new(LocalDenseEmbeddingProvider::offline_tfidf(64).expect("tfidf 64d"));
        let mem_switched = MnemopiMemorySystem::open(&fresh_path)
            .expect("reopen fresh db")
            .with_embedding_provider(tfidf_64);
        let report = mem_switched
            .rebuild_embeddings()
            .await
            .expect("first rebuild after switch");
        assert_eq!(
            report.previous_fingerprint,
            Some(EmbeddingFingerprint::hash_ngram(128))
        );
        assert!(report.model_changed);
        assert!(report.dimension_changed);
        assert_eq!(report.episodes_reembedded, 1);
        drop(mem_switched);
    }

    // Part B: Simulated legacy database with an existing episode and empty `embedding_metadata` +
    // empty per-row `embedding_fingerprint` (upgraded on reopen).
    let migrated_path = dir.join("migrated.sqlite");
    {
        let mem_legacy = MnemopiMemorySystem::open(&migrated_path).expect("open legacy db");
        mem_legacy
            .insert_episode(NewEpisodeInput::new(
                &skey,
                "Pre-upgrade episode stored before embedding_metadata existed",
            ))
            .expect("insert legacy episode");
        {
            let conn = mem_legacy.store().lock().expect("lock sqlite");
            conn.execute("DELETE FROM embedding_metadata", [])
                .expect("clear metadata");
            conn.execute("UPDATE episodic_memory SET embedding_fingerprint = ''", [])
                .expect("clear episode fingerprint");
        }
        drop(mem_legacy);
    }
    {
        let tfidf_64: Arc<dyn EmbeddingProvider> =
            Arc::new(LocalDenseEmbeddingProvider::offline_tfidf(64).expect("tfidf 64d"));
        let mem_upgraded = MnemopiMemorySystem::open(&migrated_path)
            .expect("reopen migrated db")
            .with_embedding_provider(tfidf_64);

        let stats = mem_upgraded.stats().expect("stats after migration");
        assert_eq!(
            stats.active_embedding,
            Some(EmbeddingFingerprint::hash_ngram(128)),
            "migration must seed embedding_metadata from existing active episodes"
        );
        let report = mem_upgraded
            .rebuild_embeddings()
            .await
            .expect("rebuild migrated db");
        assert!(report.model_changed);
        assert!(report.dimension_changed);
        assert_eq!(report.episodes_reembedded, 1);
        drop(mem_upgraded);
    }

    fs::remove_dir_all(&dir).expect("clean up temp dir");
}
