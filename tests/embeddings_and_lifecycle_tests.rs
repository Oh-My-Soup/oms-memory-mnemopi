//! Integration tests for dense neural embeddings (`OpenAiCompatibleEmbeddingProvider`,
//! `LocalDenseEmbeddingProvider`, hybrid dense+lexical cosine/BM25 reranking, SQLite fingerprint
//! persistence & rebuilds), live turn/tool lifecycle hooks, `MemoryVisibilityScope` isolation,
//! and `/memory` maintenance operations.

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    BranchId, ContentDigest, ExecutionContextScope, RedirectPolicy, SecretHandleId, SessionId,
    TurnId,
};
use oms_memory_mnemopi::{
    BeliefAuthority, BeliefObservation, BeliefStatus, EmbeddingProvider, HybridRerankConfig,
    LocalDaemonEmbeddingConfig, LocalDenseEmbeddingProvider, LocalEmbeddingRunner,
    MemoryMaintenanceOp, MemoryMaintenanceResult, MemoryVisibilityScope, MnemopiError,
    MnemopiMemorySystem, NewEpisodeInput, OpenAiCompatibleEmbeddingProvider, OpenAiEmbeddingConfig,
    RebuildEmbeddingsOptions, ScopedRecallOptions, ToolOutcomeHookInput, TurnBeliefClaim,
    TurnCompletedHookInput, WorkingMemoryInput, register_embedding_secret, scope_key,
};
use oms_provider_support::retry::RetryPolicy;
use oms_sdk::{CancelSignal, FixedClock};
use oms_security_runtime::{LiveEpochFence, ScopedHttpCredentialBroker, StreamingLiteralRedactor};
use serde_json::Value;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::Mutex as AsyncMutex,
};

fn project_scope(label: &str) -> ExecutionContextScope {
    ExecutionContextScope::Project {
        project_fingerprint: ContentDigest::sha256_of(label.as_bytes()),
        label: Some(label.to_owned()),
    }
}

fn unique_temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "oms-mnemopi-{label}-{}",
        uuid::Uuid::new_v4().simple()
    ));
    fs::create_dir_all(&dir).expect("create temp test directory");
    dir
}

#[derive(Debug, Clone)]
struct CapturedHttpRequest {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: String,
}

#[derive(Debug, Clone)]
struct MockHttpResponse {
    status: u16,
    reason: &'static str,
    headers: Vec<(String, String)>,
    body: String,
}

impl MockHttpResponse {
    fn json(status: u16, reason: &'static str, body: &Value) -> Self {
        Self {
            status,
            reason,
            headers: vec![("Content-Type".to_owned(), "application/json".to_owned())],
            body: body.to_string(),
        }
    }

    fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }
}

async fn read_http_request(stream: &mut TcpStream) -> CapturedHttpRequest {
    let mut raw = Vec::new();
    let mut buf = [0_u8; 4096];
    let header_end;
    loop {
        let read_len = stream.read(&mut buf).await.expect("read request bytes");
        assert!(read_len > 0, "unexpected EOF while reading HTTP headers");
        raw.extend_from_slice(&buf[..read_len]);
        if let Some(pos) = raw.windows(4).position(|win| win == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
    }

    let head_str = String::from_utf8(raw[..header_end].to_vec()).expect("utf8 headers");
    let mut lines = head_str.split("\r\n");
    let request_line = lines.next().expect("request line");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_owned();
    let path = parts.next().unwrap_or_default().to_owned();

    let mut headers = BTreeMap::new();
    let mut content_length = 0_usize;
    for line in lines {
        if let Some((name, val)) = line.split_once(':') {
            let lower = name.trim().to_ascii_lowercase();
            let trimmed = val.trim().to_owned();
            if lower == "content-length" {
                content_length = trimmed.parse().unwrap_or(0);
            }
            headers.insert(lower, trimmed);
        }
    }

    while raw.len() < header_end + content_length {
        let read_len = stream.read(&mut buf).await.expect("read body bytes");
        if read_len == 0 {
            break;
        }
        raw.extend_from_slice(&buf[..read_len]);
    }
    let body_bytes = &raw[header_end..(header_end + content_length).min(raw.len())];
    let body = String::from_utf8_lossy(body_bytes).into_owned();

    CapturedHttpRequest {
        method,
        path,
        headers,
        body,
    }
}

async fn write_http_response(stream: &mut TcpStream, resp: &MockHttpResponse) {
    let mut wire = format!(
        "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: close\r\n",
        resp.status,
        resp.reason,
        resp.body.len()
    );
    for (name, val) in &resp.headers {
        write!(wire, "{name}: {val}\r\n").expect("format header");
    }
    wire.push_str("\r\n");
    wire.push_str(&resp.body);
    stream
        .write_all(wire.as_bytes())
        .await
        .expect("write mock HTTP response");
    stream.shutdown().await.expect("shutdown mock TCP stream");
}

async fn spawn_mock_http_server<F>(
    handler: F,
) -> (
    String,
    Arc<AsyncMutex<Vec<CapturedHttpRequest>>>,
    tokio::task::JoinHandle<()>,
)
where
    F: Fn(usize, &CapturedHttpRequest) -> MockHttpResponse + Send + Sync + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback mock server");
    let addr = listener.local_addr().expect("mock server local_addr");
    let captured = Arc::new(AsyncMutex::new(Vec::new()));
    let captured_bg = Arc::clone(&captured);
    let counter = Arc::new(AtomicUsize::new(0));
    let handler = Arc::new(handler);

    let handle = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let req = read_http_request(&mut stream).await;
            let seq = counter.fetch_add(1, Ordering::SeqCst);
            captured_bg.lock().await.push(req.clone());
            let resp = handler(seq, &req);
            write_http_response(&mut stream, &resp).await;
        }
    });

    (format!("http://{addr}"), captured, handle)
}

#[derive(Debug)]
struct MockOnnxLocalRunner {
    runner_id: String,
    model_id: String,
    calls: AtomicUsize,
}

impl MockOnnxLocalRunner {
    fn new() -> Self {
        Self {
            runner_id: "local-onnx:bge-mini".to_owned(),
            model_id: "bge-mini-onnx-q8".to_owned(),
            calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl LocalEmbeddingRunner for MockOnnxLocalRunner {
    fn runner_id(&self) -> &str {
        &self.runner_id
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> usize {
        4
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MnemopiError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            let lower = text.to_ascii_lowercase();
            let vec = if lower.contains("database")
                || lower.contains("postgres")
                || lower.contains("sql")
            {
                vec![2.0_f32, 0.2, 0.0, 0.0]
            } else if lower.contains("rust") || lower.contains("borrow") || lower.contains("cargo")
            {
                vec![0.0_f32, 2.0, 0.2, 0.0]
            } else {
                vec![0.0_f32, 0.0, 0.2, 2.0]
            };
            out.push(vec);
        }
        Ok(out)
    }
}

#[tokio::test]
async fn openai_compatible_embeddings_batches_requests_injects_brokered_bearer_and_retries_transient_errors()
 {
    let secret_value = "sk-mnemopi-live-embed-secret-9876543210";
    let (base_url, captured, server) = spawn_mock_http_server(move |seq, req| {
        if seq == 0 {
            return MockHttpResponse::json(
                429,
                "Too Many Requests",
                &serde_json::json!({"error": {"message": "rate limited"}}),
            )
            .with_header("retry-after-ms", "5");
        }
        if seq == 1 {
            return MockHttpResponse::json(
                503,
                "Service Unavailable",
                &serde_json::json!({"error": {"message": "backend overloaded"}}),
            );
        }
        let body: Value = serde_json::from_str(&req.body).expect("valid JSON request");
        let inputs = body["input"].as_array().expect("input array");
        // Return embeddings in reverse index order to verify index reordering + L2 normalization.
        let mut rows = Vec::new();
        for idx in (0..inputs.len()).rev() {
            let text = inputs[idx].as_str().unwrap_or_default();
            let emb = if text.contains("alpha") {
                vec![3.0_f64, 4.0, 0.0, 0.0]
            } else if text.contains("beta") {
                vec![0.0_f64, 3.0, 4.0, 0.0]
            } else {
                vec![0.0_f64, 0.0, 3.0, 4.0]
            };
            rows.push(serde_json::json!({
                "index": idx,
                "embedding": emb,
            }));
        }
        MockHttpResponse::json(200, "OK", &serde_json::json!({ "data": rows }))
    })
    .await;

    let epochs = LiveEpochFence::initial();
    let redactor = StreamingLiteralRedactor::with_default_limit(Vec::new()).expect("redactor");
    let broker = Arc::new(
        ScopedHttpCredentialBroker::new(epochs)
            .expect("broker")
            .with_redactor(redactor)
            .expect("attach redactor"),
    );
    let handle = SecretHandleId::new("openai-embed-key").expect("handle");
    register_embedding_secret(&broker, handle.clone(), secret_value, &base_url)
        .expect("register embedding secret");

    let retry_policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(2))
        .with_max_delay(Duration::from_millis(10))
        .with_max_total_wait(Duration::from_secs(2));
    let config = OpenAiEmbeddingConfig::new(&base_url, "text-embedding-3-small", 4)
        .with_secret_handle(handle)
        .with_send_dimensions_param(true)
        .with_batch_size(2)
        .with_timeout_ms(5_000)
        .with_retry_policy(retry_policy);

    let provider = OpenAiCompatibleEmbeddingProvider::new(config, Arc::clone(&broker))
        .expect("construct OpenAI embedding provider")
        .with_clock(Arc::new(FixedClock::new(1_760_000_000_000)));
    assert_eq!(provider.endpoint_url(), format!("{base_url}/v1/embeddings"));
    assert_eq!(provider.dimensions(), 4);
    assert_eq!(
        provider.provider_id(),
        "openai-compat:text-embedding-3-small"
    );

    // Debug output must never leak secret bytes.
    let debug_text = format!("{provider:?}");
    assert!(!debug_text.contains(secret_value));

    let vectors = provider
        .embed_batch(&[
            "alpha topic".to_owned(),
            "beta topic".to_owned(),
            "gamma topic".to_owned(),
        ])
        .await
        .expect("batched embed with transient retry recovery");

    assert_eq!(vectors.len(), 3);
    assert!((vectors[0][0] - 0.6).abs() < 1e-5);
    assert!((vectors[0][1] - 0.8).abs() < 1e-5);
    assert!((vectors[1][1] - 0.6).abs() < 1e-5);
    assert!((vectors[1][2] - 0.8).abs() < 1e-5);
    assert!((vectors[2][2] - 0.6).abs() < 1e-5);
    assert!((vectors[2][3] - 0.8).abs() < 1e-5);

    let requests = captured.lock().await;
    // 2 retries on first batch (429, 503) + 1 success on batch 1 (2 items) + 1 success on batch 2 (1 item) = 4 HTTP calls.
    assert_eq!(requests.len(), 4);
    for req in requests.iter() {
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/embeddings");
        assert_eq!(
            req.headers.get("authorization").map(String::as_str),
            Some(format!("Bearer {secret_value}").as_str()),
            "broker must inject exact Bearer token at transport boundary"
        );
    }
    let last_payload: Value = serde_json::from_str(&requests[3].body).expect("json body");
    assert_eq!(last_payload["dimensions"], 4);
    assert_eq!(last_payload["input"].as_array().unwrap().len(), 1);

    server.abort();
}

#[tokio::test]
async fn openai_compatible_embeddings_refuses_redirects_scrubs_secrets_and_fences_stale_epochs() {
    let secret_value = "sk-top-secret-embed-key-must-never-leak-445566";
    let (evil_url, evil_captured, evil_server) = spawn_mock_http_server(|_, _| {
        MockHttpResponse::json(200, "OK", &serde_json::json!({"data": []}))
    })
    .await;

    let evil_target = format!("{evil_url}/v1/embeddings");
    let leaked_echo = secret_value.to_owned();
    let (base_url, captured, server) = spawn_mock_http_server(move |seq, _| {
        if seq == 0 {
            // 302 cross-origin redirect attempting to steal Authorization header.
            MockHttpResponse {
                status: 302,
                reason: "Found",
                headers: vec![("Location".to_owned(), evil_target.clone())],
                body: String::new(),
            }
        } else {
            // 401 unauthorized echoing the raw secret back in the upstream body.
            MockHttpResponse::json(
                401,
                "Unauthorized",
                &serde_json::json!({
                    "error": { "message": format!("invalid key Bearer {leaked_echo}") }
                }),
            )
        }
    })
    .await;

    let epochs = LiveEpochFence::initial();
    let redactor = StreamingLiteralRedactor::with_default_limit(Vec::new()).expect("redactor");
    let broker = Arc::new(
        ScopedHttpCredentialBroker::new(epochs.clone())
            .expect("broker")
            .with_redactor(redactor)
            .expect("attach redactor"),
    );
    let handle = SecretHandleId::new("embed-redirect-test").expect("handle");
    register_embedding_secret(&broker, handle.clone(), secret_value, &base_url)
        .expect("register secret");

    // 1. Non-DenyAll redirect policy is rejected at construction time (fail closed).
    let weak_cfg = OpenAiEmbeddingConfig::new(&base_url, "text-embedding-3-small", 4)
        .with_secret_handle(handle.clone())
        .with_redirect_policy(RedirectPolicy::SameOriginOnly);
    assert!(OpenAiCompatibleEmbeddingProvider::new(weak_cfg, Arc::clone(&broker)).is_err());

    // 2. DenyAll refuses 302 redirect immediately without retrying or contacting the redirect target.
    let cfg = OpenAiEmbeddingConfig::new(&base_url, "text-embedding-3-small", 4)
        .with_secret_handle(handle.clone())
        .with_retry_policy(
            RetryPolicy::default()
                .with_max_attempts(3)
                .with_base_delay(Duration::from_millis(1)),
        );
    let pinned_initial_epochs = epochs.current();
    let provider = OpenAiCompatibleEmbeddingProvider::new(cfg, Arc::clone(&broker))
        .expect("provider")
        .with_epochs(pinned_initial_epochs);

    let redirect_err = provider
        .embed_one("should not follow redirect")
        .await
        .expect_err("302 redirect must be denied by RedirectPolicy::DenyAll");
    assert!(
        redirect_err.to_string().contains("RedirectPolicy::DenyAll"),
        "unexpected error: {redirect_err}"
    );
    assert!(
        evil_captured.lock().await.is_empty(),
        "redirect target must NEVER receive a request or credential"
    );
    assert_eq!(
        captured.lock().await.len(),
        1,
        "security denial must not be retried"
    );

    // 3. HTTP 401 fails immediately without retry AND scrubs echoed secret from error text.
    let auth_err = provider
        .embed_one("unauthorized check")
        .await
        .expect_err("401 must fail");
    let auth_err_msg = auth_err.to_string();
    assert!(auth_err_msg.contains("401"), "{auth_err_msg}");
    assert!(
        !auth_err_msg.contains(secret_value),
        "raw API key leaked in error text: {auth_err_msg}"
    );
    assert_eq!(captured.lock().await.len(), 2);

    // 4. Advancing the LiveEpochFence immediately fences the stale provider before network I/O.
    epochs.bump_capability().expect("bump capability epoch");
    let fenced_err = provider
        .embed_one("stale epoch must fail closed")
        .await
        .expect_err("stale epoch must be rejected before I/O");
    assert!(!fenced_err.to_string().contains(secret_value));
    assert_eq!(
        captured.lock().await.len(),
        2,
        "fenced request must never reach the network"
    );

    server.abort();
    evil_server.abort();
}

#[tokio::test]
async fn local_dense_embeddings_support_offline_tfidf_loopback_daemon_and_custom_runner() {
    // 1. Offline zero-dependency TF-IDF dense projector fitted from SQLite store.
    let mem = MnemopiMemorySystem::open_in_memory().expect("open memory");
    let scope = project_scope("local-tfidf");
    let skey = scope_key(&scope);
    mem.insert_episode(NewEpisodeInput::new(
        &skey,
        "Rust ownership borrow checker prevents data races at compile time",
    ))
    .expect("insert ep 1");
    mem.insert_episode(NewEpisodeInput::new(
        &skey,
        "Kubernetes ingress TLS certificates rotate via cert-manager",
    ))
    .expect("insert ep 2");

    let tfidf_provider = LocalDenseEmbeddingProvider::offline_tfidf_from_store(64, mem.store())
        .expect("tfidf provider from store");
    assert_eq!(tfidf_provider.dimensions(), 64);
    assert_eq!(tfidf_provider.provider_id(), "local-dense:tfidf-proj-v1");
    let vecs = tfidf_provider
        .embed_batch(&[
            "Rust borrow checker".to_owned(),
            "Kubernetes TLS certificates".to_owned(),
        ])
        .await
        .expect("offline tfidf batch");
    assert_eq!(vecs.len(), 2);
    assert_eq!(vecs[0].len(), 64);
    assert_eq!(vecs[1].len(), 64);

    // 2. Loopback local daemon runner (supports both OpenAI and simple `{"embeddings": [...]}` JSON)
    //    and strictly rejects remote non-loopback hosts.
    let (daemon_url, _, daemon_server) = spawn_mock_http_server(|seq, _| {
        if seq == 0 {
            MockHttpResponse::json(
                200,
                "OK",
                &serde_json::json!({
                    "embeddings": [[0.0, 3.0, 4.0], [5.0, 0.0, 0.0]]
                }),
            )
        } else {
            MockHttpResponse::json(
                200,
                "OK",
                &serde_json::json!({
                    "data": [{"index": 0, "embedding": [0.0, 0.0, 1.0]}]
                }),
            )
        }
    })
    .await;

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let remote_rejected = LocalDenseEmbeddingProvider::daemon(
        &LocalDaemonEmbeddingConfig::new("https://api.example.com/v1/embeddings", "bge-small", 3),
        Arc::clone(&broker),
    );
    assert!(
        remote_rejected.is_err(),
        "local daemon mode must reject non-loopback remote hosts"
    );

    let daemon_provider = LocalDenseEmbeddingProvider::daemon(
        &LocalDaemonEmbeddingConfig::new(format!("{daemon_url}/embed"), "bge-small-local", 3),
        Arc::clone(&broker),
    )
    .expect("loopback daemon provider");
    let simple_vecs = daemon_provider
        .embed_batch(&["first".to_owned(), "second".to_owned()])
        .await
        .expect("simple daemon format");
    assert_eq!(simple_vecs.len(), 2);
    assert!((simple_vecs[0][1] - 0.6).abs() < 1e-5);
    assert!((simple_vecs[1][0] - 1.0).abs() < 1e-5);

    let openai_fmt_vec = daemon_provider
        .embed_one("third")
        .await
        .expect("openai daemon format");
    assert!((openai_fmt_vec[2] - 1.0).abs() < 1e-5);
    daemon_server.abort();

    // 3. Custom pluggable LocalEmbeddingRunner (simulating an ONNX runner).
    let runner = Arc::new(MockOnnxLocalRunner::new());
    let onnx_provider = LocalDenseEmbeddingProvider::with_runner(Arc::clone(&runner) as _)
        .expect("custom ONNX local runner")
        .with_batch_size(2);
    let onnx_vecs = onnx_provider
        .embed_batch(&[
            "PostgreSQL replication".to_owned(),
            "Rust borrow checker".to_owned(),
            "Frontend theme colors".to_owned(),
        ])
        .await
        .expect("custom runner embed");
    assert_eq!(onnx_vecs.len(), 3);
    assert_eq!(
        runner.calls.load(Ordering::SeqCst),
        2,
        "3 items at batch_size 2 = 2 calls"
    );
}

#[tokio::test]
async fn hybrid_dense_and_lexical_reranker_surfaces_semantic_matches_and_respects_beliefs_and_rewards()
 {
    let runner = Arc::new(MockOnnxLocalRunner::new());
    let provider: Arc<dyn EmbeddingProvider> =
        Arc::new(LocalDenseEmbeddingProvider::with_runner(runner).expect("local runner provider"));

    let mem = MnemopiMemorySystem::open_in_memory()
        .expect("open mnemopi")
        .with_embedding_provider(Arc::clone(&provider));
    let scope = project_scope("hybrid-ranking");
    let skey = scope_key(&scope);

    // 1. Strong on BOTH dense cosine and FTS5 BM25 lexical keywords.
    let ep_both = mem
        .insert_episode_embedded(NewEpisodeInput::new(
            &skey,
            "PostgreSQL database vacuum tuning reduces WAL bloat",
        ))
        .await
        .expect("insert ep_both");

    // 2. Semantic-only match: ZERO lexical overlap with "PostgreSQL vacuum", but dense vector matches database cluster!
    let mut ep_sem_in = NewEpisodeInput::new(
        &skey,
        "Primary relational storage engine handles transactional durability",
    );
    ep_sem_in.embedding = Some(vec![1.0_f32, 0.0, 0.0, 0.0]);
    let ep_semantic_only = mem
        .insert_episode_embedded(ep_sem_in)
        .await
        .expect("insert ep_semantic_only");

    // 3. Lexical-only match: shares "vacuum" keyword but orthogonal dense vector.
    let mut ep_lex_in = NewEpisodeInput::new(&skey, "Office vacuum cleaner schedule for Fridays");
    ep_lex_in.embedding = Some(vec![0.0_f32, 0.0, 0.0, 1.0]);
    let ep_lexical_only = mem
        .insert_episode_embedded(ep_lex_in)
        .await
        .expect("insert ep_lexical_only");

    // 4. Contradicted episode: strong match that MUST be suppressed by BeliefLedger!
    let ep_contradicted = mem
        .insert_episode_embedded(NewEpisodeInput::new(
            &skey,
            "PostgreSQL database vacuum is disabled globally",
        ))
        .await
        .expect("insert ep_contradicted");
    mem.observe_belief(BeliefObservation::new(
        &skey,
        "postgres:vacuum",
        "disabled",
        &ep_contradicted.id,
    ))
    .expect("observe old belief");
    mem.observe_belief(BeliefObservation::new(
        &skey,
        "postgres:vacuum",
        "enabled",
        &ep_both.id,
    ))
    .expect("contradict with active belief");

    // Record positive rewards on ep_both so Wilson reranking boosts it further.
    for tick in 0..5_u64 {
        mem.record_reward(&skey, &ep_both.id, true, Some(1_760_000_000_000 + tick))
            .expect("record reward");
    }

    let hybrid_hits = mem
        .hybrid_recall(
            &scope,
            "PostgreSQL database vacuum",
            5,
            &HybridRerankConfig::default(),
        )
        .await
        .expect("hybrid recall");

    let hit_ids: Vec<&str> = hybrid_hits
        .iter()
        .map(|hit| hit.episode.id.as_str())
        .collect();
    assert!(
        !hit_ids.contains(&ep_contradicted.id.as_str()),
        "contradicted episode must be suppressed in hybrid recall; got {hit_ids:?}"
    );
    assert_eq!(
        hit_ids[0], ep_both.id,
        "episode matching both dense cosine + BM25 + positive reward must rank #1"
    );
    assert!(
        hit_ids.contains(&ep_semantic_only.id.as_str()),
        "zero-keyword semantic match must be surfaced by dense cosine leg"
    );
    assert!(
        hit_ids.contains(&ep_lexical_only.id.as_str()),
        "lexical-only BM25 match must be surfaced by lexical leg"
    );
    let sem_hit = hybrid_hits
        .iter()
        .find(|hit| hit.episode.id == ep_semantic_only.id)
        .unwrap();
    assert!(sem_hit.dense_score > 0.9);
    assert_eq!(sem_hit.lexical_score, 0.0);

    let lex_hit = hybrid_hits
        .iter()
        .find(|hit| hit.episode.id == ep_lexical_only.id)
        .unwrap();
    assert!(lex_hit.lexical_score > 0.0);
    assert_eq!(lex_hit.dense_score, 0.0);
}

#[tokio::test]
async fn persisted_embedding_fingerprint_detects_model_and_dimension_changes_and_rebuilds_cleanly()
{
    let dir = unique_temp_dir("fingerprint-rebuild");
    let db_path = dir.join("mnemopi.sqlite");
    let scope = project_scope("rebuild-workspace");
    let skey = scope_key(&scope);

    // Step 1: Populate with default hash-ngram:v1 (128d) and persist active metadata.
    {
        let mem_v1 = MnemopiMemorySystem::open(&db_path).expect("open db v1");
        mem_v1
            .insert_episode_embedded(NewEpisodeInput::new(&skey, "Alpha architecture decision"))
            .await
            .expect("insert 1");
        mem_v1
            .insert_episode_embedded(NewEpisodeInput::new(&skey, "Beta cache invalidation guide"))
            .await
            .expect("insert 2");
        mem_v1
            .insert_episode_embedded(NewEpisodeInput::new(&skey, "Gamma release checklist"))
            .await
            .expect("insert 3");

        let initial_rebuild = mem_v1
            .rebuild_embeddings()
            .await
            .expect("record initial fingerprint");
        assert_eq!(initial_rebuild.episodes_scanned, 3);
        assert_eq!(initial_rebuild.episodes_reembedded, 0);
        assert_eq!(initial_rebuild.episodes_skipped, 3);

        let diag_v1 = mem_v1.diagnose().expect("diagnose v1");
        assert!(diag_v1.healthy, "expected healthy db: {diag_v1:?}");
        assert!(!diag_v1.embedding_rebuild_needed);
        drop(mem_v1);
    }

    // Step 2: Reopen with a different model & dimension (local TF-IDF 64d) -> stale detected!
    {
        let tfidf_64: Arc<dyn EmbeddingProvider> =
            Arc::new(LocalDenseEmbeddingProvider::offline_tfidf(64).expect("tfidf 64d"));
        let mem_v2 = MnemopiMemorySystem::open(&db_path)
            .expect("reopen db v2")
            .with_embedding_provider(Arc::clone(&tfidf_64));

        let stats_before = mem_v2.stats().expect("stats before rebuild");
        assert_eq!(stats_before.stale_embedding_episodes, 3);
        assert_eq!(
            stats_before
                .active_embedding
                .as_ref()
                .map(|fp| fp.dimensions),
            Some(128)
        );
        assert_eq!(stats_before.configured_embedding.dimensions, 64);

        let queue_before = mem_v2
            .queue_status(None, MemoryVisibilityScope::Combined)
            .expect("queue before rebuild");
        assert_eq!(queue_before.stale_embedding_episodes, 3);
        assert!(queue_before.rebuild_recommended);

        let diag_before = mem_v2.diagnose().expect("diagnose before rebuild");
        assert!(!diag_before.healthy);
        assert!(diag_before.embedding_rebuild_needed);
        assert_eq!(diag_before.mismatched_embedding_episodes, 3);

        // Trigger rebuild_embeddings -> updates all 3 vectors to 64d and updates metadata!
        let report = mem_v2
            .rebuild_embeddings()
            .await
            .expect("rebuild embeddings to 64d");
        assert!(report.model_changed);
        assert!(report.dimension_changed);
        assert_eq!(report.episodes_scanned, 3);
        assert_eq!(report.episodes_reembedded, 3);
        assert_eq!(report.episodes_skipped, 0);
        assert_eq!(report.active_fingerprint, tfidf_64.fingerprint());

        // Verify persisted vectors actually have 64 dimensions.
        let episodes = mem_v2.store().list_episodes(&skey, false).expect("list");
        assert_eq!(episodes.len(), 3);
        for ep in &episodes {
            assert_eq!(ep.embedding.len(), 64);
            assert_eq!(ep.binary_vec.len(), 8);
        }

        // Diagnostics & stats now clean!
        let diag_after = mem_v2.diagnose().expect("diagnose after rebuild");
        assert!(
            diag_after.healthy,
            "expected healthy after rebuild: {diag_after:?}"
        );
        assert!(!diag_after.embedding_rebuild_needed);
        assert_eq!(mem_v2.stats().expect("stats").stale_embedding_episodes, 0);

        // Incremental second rebuild is a no-op; forced rebuild re-embeds all 3.
        let noop_report = mem_v2.rebuild_embeddings().await.expect("noop rebuild");
        assert_eq!(noop_report.episodes_reembedded, 0);
        assert_eq!(noop_report.episodes_skipped, 3);
        assert_eq!(noop_report.batches_executed, 0);

        let forced_report = mem_v2
            .rebuild_embeddings_with_options(
                &RebuildEmbeddingsOptions {
                    scope_filter: None,
                    force: true,
                    batch_size: 2,
                },
                &CancelSignal::never(),
            )
            .await
            .expect("forced rebuild");
        assert_eq!(forced_report.episodes_reembedded, 3);
        assert_eq!(forced_report.batches_executed, 2);

        drop(mem_v2);
    }

    // All SQLite handles have been dropped before tempdir removal (Windows safety).
    fs::remove_dir_all(&dir).expect("clean up temp dir");
}

#[tokio::test]
async fn live_turn_and_tool_hooks_wire_consolidation_beliefs_rewards_and_reflection() {
    let mem = MnemopiMemorySystem::open_in_memory()
        .expect("open mnemopi")
        .with_embedding_provider(Arc::new(
            LocalDenseEmbeddingProvider::offline_tfidf(64).expect("tfidf 64d"),
        ));
    let proj_alpha = project_scope("workspace-alpha");
    let proj_beta = project_scope("workspace-beta");

    // Seed an unrelated episode in Project Beta to verify tool-outcome reward isolation.
    let ep_beta = mem
        .insert_episode_embedded(NewEpisodeInput::new(
            scope_key(&proj_beta),
            "Beta private deployment script",
        ))
        .await
        .expect("insert beta episode");

    // Turn 1: stage & auto-consolidate working memory + explicit belief + reflection.
    let mut turn1 = TurnCompletedHookInput::new(
        SessionId::new(10),
        BranchId::new(1),
        TurnId::new(1),
        proj_alpha.clone(),
        "deploy_target is us-east-1. Gateway depends on Redis.",
        "Recorded initial deployment target us-east-1.",
    );
    turn1.explicit_beliefs = vec![TurnBeliefClaim::new("release:channel", "canary")];
    turn1.synthesize_reflection = true;
    turn1.now_ms = Some(1_760_000_001_000);

    let out1 = mem.on_turn_completed(turn1).await.expect("turn 1 hook");
    assert_eq!(out1.visibility, MemoryVisibilityScope::Project);
    assert!(out1.staged_working_id.is_some());
    let cons1 = out1.consolidation.expect("auto consolidation report");
    assert_eq!(cons1.promoted_episode_ids.len(), 1);
    assert!(cons1.extracted_facts >= 2);
    assert!(cons1.extracted_triples >= 2);
    assert_eq!(out1.beliefs_observed.len(), 1);
    assert!(out1.reflection.is_some());
    let ep_turn1_id = cons1.promoted_episode_ids[0].clone();

    // Tool outcome hook: credit authorized ep_turn1_id, reject unrelated ep_beta, and record tool belief.
    let mut tool_in = ToolOutcomeHookInput::new(
        SessionId::new(10),
        BranchId::new(1),
        TurnId::new(1),
        proj_alpha.clone(),
        "cargo_test",
        true,
    );
    tool_in.recalled_episode_ids = vec![ep_turn1_id.clone(), ep_beta.id.clone()];
    tool_in.belief_observation = Some(
        TurnBeliefClaim::new("ci:cargo_test", "passing").with_authority(BeliefAuthority::Tool),
    );
    tool_in.now_ms = Some(1_760_000_002_000);

    let tool_out = mem.on_tool_outcome(tool_in).await.expect("tool outcome");
    assert_eq!(tool_out.rewards_recorded.len(), 1);
    assert_eq!(tool_out.rewards_recorded[0].episode_id, ep_turn1_id);
    assert_eq!(tool_out.rewards_recorded[0].successes, 1);
    assert_eq!(tool_out.skipped_episode_ids, vec![ep_beta.id.clone()]);
    assert!(
        mem.get_reward(&ep_beta.id)
            .expect("check beta reward")
            .is_none(),
        "tool outcome from workspace Alpha must never mutate reward ledger for workspace Beta"
    );
    let tool_belief = tool_out.belief_outcome.expect("tool belief");
    assert_eq!(tool_belief.belief.authority, BeliefAuthority::Tool);
    assert_eq!(tool_belief.belief.status, BeliefStatus::Active);

    // Turn 2: correction updates deploy_target -> eu-west-1, resolves contradiction, credits reward, reflects!
    let mut turn2 = TurnCompletedHookInput::new(
        SessionId::new(10),
        BranchId::new(1),
        TurnId::new(2),
        proj_alpha.clone(),
        "correction: deploy_target is eu-west-1",
        "Updated deploy_target to eu-west-1.",
    );
    turn2.recalled_episode_ids = vec![ep_turn1_id.clone(), ep_beta.id.clone()];
    turn2.turn_succeeded = Some(true);
    turn2.synthesize_reflection = true;
    turn2.now_ms = Some(1_760_000_003_000);

    let out2 = mem.on_turn_completed(turn2).await.expect("turn 2 hook");
    let cons2 = out2.consolidation.expect("turn 2 consolidation");
    assert_eq!(
        cons2.contradictions_detected, 1,
        "correction turn must resolve contradiction on deploy_target"
    );
    assert_eq!(out2.rewards_recorded.len(), 1);
    assert_eq!(out2.rewards_recorded[0].successes, 2);
    assert_eq!(out2.skipped_reward_episode_ids, vec![ep_beta.id.clone()]);

    let refl2 = out2.reflection.expect("turn 2 reflection");
    assert!(refl2.summary_text.contains("eu-west-1"));
    let active_deploy = refl2
        .active_beliefs
        .iter()
        .find(|belief| belief.claim_key == "deploy_target:is")
        .expect("active deploy_target belief");
    assert_eq!(active_deploy.stance, "eu-west-1");
}

#[tokio::test]
async fn scoped_recall_isolates_project_global_and_combined_visibility_across_workspaces() {
    let mem = MnemopiMemorySystem::open_in_memory()
        .expect("open mnemopi")
        .with_embedding_provider(Arc::new(
            LocalDenseEmbeddingProvider::offline_tfidf(64).expect("tfidf 64d"),
        ));

    let proj_alpha = project_scope("isolated-alpha");
    let proj_beta = project_scope("isolated-beta");

    // Store Alpha project-private memory (even when caller passes Combined to on_turn_completed,
    // turn content MUST land strictly in Alpha's project scope and NEVER leak into UserGlobal!).
    let mut alpha_turn = TurnCompletedHookInput::new(
        SessionId::new(1),
        BranchId::new(1),
        TurnId::new(1),
        proj_alpha.clone(),
        "Alpha secret nebula vault endpoint runs on port 9443",
        "Stored Alpha nebula endpoint.",
    );
    alpha_turn.visibility = MemoryVisibilityScope::Combined;
    let alpha_out = mem.on_turn_completed(alpha_turn).await.expect("alpha turn");
    assert_eq!(alpha_out.visibility, MemoryVisibilityScope::Project);
    assert_eq!(alpha_out.target_scope_key, scope_key(&proj_alpha));

    // Store Beta project-private memory.
    let beta_turn = TurnCompletedHookInput::new(
        SessionId::new(2),
        BranchId::new(1),
        TurnId::new(1),
        proj_beta.clone(),
        "Beta secret nebula vault endpoint runs on port 7443",
        "Stored Beta nebula endpoint.",
    );
    mem.on_turn_completed(beta_turn).await.expect("beta turn");

    // Store shared UserGlobal memory.
    let mut global_turn = TurnCompletedHookInput::new(
        SessionId::new(3),
        BranchId::new(1),
        TurnId::new(1),
        proj_alpha.clone(),
        "Global nebula convention prefers structured JSON logs",
        "Saved global convention.",
    );
    global_turn.visibility = MemoryVisibilityScope::Global;
    mem.on_turn_completed(global_turn)
        .await
        .expect("global turn");

    let opts = ScopedRecallOptions {
        hybrid_rerank: Some(HybridRerankConfig::default()),
        include_reflection: true,
        ..ScopedRecallOptions::default()
    };

    // 1. Project-only recall in Alpha sees ONLY Alpha.
    let alpha_proj = mem
        .recall_scoped(&proj_alpha, MemoryVisibilityScope::Project, "nebula", &opts)
        .await
        .expect("alpha project recall");
    assert_eq!(alpha_proj.hits.len(), 1);
    assert_eq!(
        alpha_proj.hits[0].visibility,
        MemoryVisibilityScope::Project
    );
    assert!(alpha_proj.hits[0].hit.episode.content.contains("9443"));

    // 2. Global-only recall sees ONLY UserGlobal (zero project leakage!).
    let global_only = mem
        .recall_scoped(&proj_beta, MemoryVisibilityScope::Global, "nebula", &opts)
        .await
        .expect("global recall");
    assert_eq!(global_only.hits.len(), 1);
    assert_eq!(
        global_only.hits[0].visibility,
        MemoryVisibilityScope::Global
    );
    assert!(
        global_only.hits[0]
            .hit
            .episode
            .content
            .contains("structured JSON logs")
    );

    // 3. Combined recall in Beta sees Beta + Global, NEVER Alpha!
    let beta_combined = mem
        .recall_scoped(&proj_beta, MemoryVisibilityScope::Combined, "nebula", &opts)
        .await
        .expect("beta combined recall");
    assert_eq!(beta_combined.hits.len(), 2);
    let beta_vis: Vec<MemoryVisibilityScope> = beta_combined
        .hits
        .iter()
        .map(|hit| hit.visibility)
        .collect();
    assert!(beta_vis.contains(&MemoryVisibilityScope::Project));
    assert!(beta_vis.contains(&MemoryVisibilityScope::Global));
    for hit in &beta_combined.hits {
        assert!(
            !hit.hit.episode.content.contains("9443"),
            "workspace Alpha private memory leaked into workspace Beta combined recall!"
        );
    }
    let reflection = beta_combined.reflection.expect("combined reflection");
    assert!(!reflection.summary_text.contains("9443"));
}

#[tokio::test]
async fn maintenance_ops_cover_view_stats_diagnose_queue_status_sync_clear_and_dispatcher() {
    let dir = unique_temp_dir("maintenance-ops");
    let db_path = dir.join("mnemopi.sqlite");
    let proj_a = project_scope("maint-project-a");
    let proj_b = project_scope("maint-project-b");
    let skey_a = scope_key(&proj_a);
    let skey_b = scope_key(&proj_b);
    let global_key = scope_key(&ExecutionContextScope::UserGlobal);
    let secret_marker = "TOPSECRET_CANARY_PROJECT_A_99112233";

    {
        let mem = MnemopiMemorySystem::open(&db_path)
            .expect("open WAL db")
            .with_embedding_provider(Arc::new(
                LocalDenseEmbeddingProvider::offline_tfidf(64).expect("tfidf 64d"),
            ));

        // Seed episodes in Project A, Project B, and Global + stage unconsolidated working memory.
        let ep_a = mem
            .insert_episode_embedded(NewEpisodeInput::new(
                &skey_a,
                format!("Project A architecture secret {secret_marker}"),
            ))
            .await
            .expect("insert ep_a");
        mem.insert_episode_embedded(NewEpisodeInput::new(
            &skey_b,
            "Project B durable release note",
        ))
        .await
        .expect("insert ep_b");
        mem.insert_episode_embedded(NewEpisodeInput::new(
            &global_key,
            "Global coding standard uses strict clippy lints",
        ))
        .await
        .expect("insert global");

        let mut wm = WorkingMemoryInput::new(&skey_a, "sess-9", "QueueWorker depends on Valkey");
        wm.created_at_ms = Some(1_760_000_050_000);
        mem.retain_working(wm).expect("stage working item");

        // Ensure embedding metadata is seeded for current 64d provider.
        mem.rebuild_embeddings().await.expect("seed metadata");

        // 1. queue_status reports the staged pending item.
        let q_before = mem
            .queue_status(Some(&proj_a), MemoryVisibilityScope::Project)
            .expect("queue_status before sync");
        assert_eq!(q_before.pending_working_items, 1);
        assert_eq!(
            q_before.oldest_pending_created_at_ms,
            Some(1_760_000_050_000)
        );
        assert_eq!(q_before.pending_by_scope.get(&skey_a), Some(&1));

        // 2. view renders bounded entries + markdown across Combined scope (A + Global, never B!).
        let view_report = mem
            .view(&proj_a, MemoryVisibilityScope::Combined, 20)
            .expect("memory view");
        assert_eq!(view_report.entries.len(), 2);
        assert_eq!(view_report.pending_working_count, 1);
        assert!(view_report.rendered_markdown.contains(&ep_a.id));
        assert!(
            view_report
                .rendered_markdown
                .contains("Global coding standard")
        );
        assert!(!view_report.rendered_markdown.contains("Project B"));

        // 3. stats captures consistent WAL snapshot metrics.
        let stats_before = mem.stats().expect("stats before sync");
        assert_eq!(stats_before.pending_working_memory, 1);
        assert_eq!(stats_before.active_episodes, 3);
        assert_eq!(stats_before.journal_mode.to_ascii_lowercase(), "wal");
        assert!(stats_before.contribution_blob_bytes > 0);

        // 4. Introduce FTS5 drift (delete ep_a's FTS row + insert dangling orphan row) -> diagnose catches both!
        {
            let conn = mem.store().lock().expect("lock sqlite");
            conn.execute(
                "DELETE FROM fts_episodes WHERE episode_id = ?1",
                rusqlite::params![ep_a.id],
            )
            .expect("remove fts row");
            conn.execute(
                "INSERT INTO fts_episodes (episode_id, content) VALUES ('ep_ghost_orphan', 'phantom')",
                [],
            )
            .expect("insert orphan fts row");
        }

        let diag_drift = mem.diagnose().expect("diagnose FTS drift");
        assert!(!diag_drift.healthy);
        assert!(!diag_drift.fts_in_sync());
        assert_eq!(diag_drift.missing_fts_episodes, 1);
        assert_eq!(diag_drift.orphan_fts_episodes, 1);
        assert!(diag_drift.schema_ok());
        assert!(diag_drift.belief_invariants_ok());

        // 5. sync consolidates pending working memory AND repairs FTS5 drift!
        let sync_report = mem
            .sync(&proj_a, MemoryVisibilityScope::Project)
            .await
            .expect("memory sync");
        assert_eq!(sync_report.total_promoted_episodes, 1);
        assert!(sync_report.fts_entries_repaired >= 2);

        let q_after = mem
            .queue_status(Some(&proj_a), MemoryVisibilityScope::Project)
            .expect("queue_status after sync");
        assert_eq!(q_after.pending_working_items, 0);

        let diag_repaired = mem.diagnose().expect("diagnose after sync");
        assert!(
            diag_repaired.healthy,
            "expected healthy after sync: {diag_repaired:?}"
        );
        assert!(diag_repaired.fts_in_sync());

        // 6. Exercise run_maintenance dispatcher for stats + clear (Project A only!).
        let dispatched_stats = mem
            .run_maintenance(MemoryMaintenanceOp::Stats, &CancelSignal::never())
            .await
            .expect("dispatch stats");
        assert!(matches!(
            dispatched_stats,
            MemoryMaintenanceResult::Stats(_)
        ));

        let clear_res = mem
            .run_maintenance(
                MemoryMaintenanceOp::Clear {
                    project_scope: proj_a.clone(),
                    visibility: MemoryVisibilityScope::Project,
                },
                &CancelSignal::never(),
            )
            .await
            .expect("dispatch clear Project A");
        let clear_report = match clear_res {
            MemoryMaintenanceResult::Clear(report) => report,
            other => panic!("expected Clear report, got {other:?}"),
        };
        assert_eq!(clear_report.cleared_scopes, vec![skey_a.clone()]);
        assert!(clear_report.wal_truncated);
        assert_eq!(mem.scope_counts(&proj_a).unwrap().episodic_memory, 0);
        assert_eq!(mem.scope_counts(&proj_a).unwrap().fts_episodes, 0);
        assert_eq!(
            mem.scope_counts(&proj_b).unwrap().episodic_memory,
            1,
            "clearing Project A must preserve Project B"
        );
        assert_eq!(
            mem.scope_counts(&ExecutionContextScope::UserGlobal)
                .unwrap()
                .episodic_memory,
            1,
            "clearing Project A must preserve UserGlobal"
        );

        // Drop all SQLite handles before inspecting raw DB/WAL bytes & deleting tempdir (Windows safety).
        drop(mem);
    }

    // Verify hard WAL-truncated erasure left ZERO secret_marker bytes in main DB or -wal sidecar!
    let main_bytes = fs::read(&db_path).expect("read sqlite file");
    assert!(
        !main_bytes
            .windows(secret_marker.len())
            .any(|win| win == secret_marker.as_bytes()),
        "erased Project A text must not remain in sqlite file after hard clear"
    );
    let wal_path = dir.join("mnemopi.sqlite-wal");
    if wal_path.exists() {
        let wal_bytes = fs::read(&wal_path).expect("read wal file");
        assert!(
            !wal_bytes
                .windows(secret_marker.len())
                .any(|win| win == secret_marker.as_bytes()),
            "erased Project A text must not remain in truncated WAL file"
        );
    }

    fs::remove_dir_all(&dir).expect("remove temp dir cleanly after handle drop");
}

#[tokio::test]
async fn diagnose_detects_corrupt_blobs_and_memory_system_retrieval_uses_attached_dense_provider() {
    use oms_contracts::PromptRegion;
    use oms_sdk::MemorySystem;

    let runner = Arc::new(MockOnnxLocalRunner::new());
    let provider: Arc<dyn EmbeddingProvider> =
        Arc::new(LocalDenseEmbeddingProvider::with_runner(Arc::clone(&runner) as _).unwrap());
    let mem = MnemopiMemorySystem::open_in_memory()
        .expect("open mnemopi")
        .with_embedding_provider(provider);

    let scope = project_scope("sdk-dense-retrieval");
    let skey = scope_key(&scope);
    let ep = mem
        .insert_episode_embedded(NewEpisodeInput::new(
            &skey,
            "Primary relational storage engine handles transactional durability",
        ))
        .await
        .expect("insert embedded episode");

    // Verify MemorySystem::retrieve_contributions invokes the attached dense provider and
    // respects Slot 2 placement invariants.
    let contributions = mem
        .retrieve_contributions(
            SessionId::new(77),
            BranchId::new(1),
            "PostgreSQL database durability",
            &scope,
        )
        .await
        .expect("retrieve contributions via dense provider");
    assert_eq!(contributions.len(), 1);
    assert_eq!(
        contributions[0].contribution_id,
        format!("mnemopi:{}", ep.id)
    );
    assert_ne!(contributions[0].placement, PromptRegion::SystemInstructions);
    assert!(
        runner.calls.load(Ordering::SeqCst) >= 2,
        "attached dense EmbeddingProvider must be invoked for both insertion and retrieval"
    );

    // Tamper with a contribution blob in SQLite -> diagnose() must detect SHA-256 corruption.
    {
        let conn = mem.store().lock().expect("lock sqlite");
        conn.execute(
            "UPDATE contribution_blobs SET bytes = ?1 WHERE scope_key = ?2",
            rusqlite::params![b"corrupted payload bytes".as_slice(), skey],
        )
        .expect("tamper blob bytes");
    }
    let diag = mem.diagnose().expect("diagnose corrupted blob");
    assert!(!diag.healthy);
    assert_eq!(diag.corrupt_blobs.len(), 1);
    assert!(
        diag.issues
            .iter()
            .any(|msg| msg.contains("failed SHA-256 verification")),
        "expected SHA-256 issue in {diag:?}"
    );
}
