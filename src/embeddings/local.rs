//! Pluggable local dense embedding backend supporting:
//! - Deterministic offline zero-dependency TF-IDF + L2-normalized dense projection
//!   ([`TfIdfDenseProjector`]),
//! - External loopback-only local embedding daemon / ONNX HTTP runner
//!   ([`LocalDaemonEmbeddingRunner`]), and
//! - Arbitrary host-supplied local / ONNX runners via [`LocalEmbeddingRunner`].

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::{
        Arc, PoisonError, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{HttpBrokerRequest, RedirectPolicy};
use oms_provider_support::{
    retry::{
        PreDeltaAttemptOutcome, PreDeltaRetryError, RetryPolicy, RetryableHttpOutcome,
        classify_http_response, execute_pre_delta_with_retry,
    },
    scrub::scrub_error_message,
};
use oms_sdk::{CancelSignal, Clock, HttpCredentialBroker, SdkError, SystemClock};
use oms_security_runtime::ScopedHttpCredentialBroker;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use url::{Host, Url};

use super::{
    DEFAULT_EMBEDDING_BATCH_SIZE, DEFAULT_EMBEDDING_TIMEOUT_MS, EmbeddingProvider,
    MAX_EMBEDDING_BATCH_SIZE, MAX_EMBEDDING_DIMENSIONS, MAX_EMBEDDING_INPUT_BYTES,
    MAX_EMBEDDING_TIMEOUT_MS, MIN_EMBEDDING_TIMEOUT_MS, clip_embedding_input,
    openai::{parse_openai_embeddings_response_with_broker, scrub_broker_error},
    race_with_cancel, validate_and_normalize_embedding,
};
use crate::db::{
    MnemopiError, MnemopiStore, deterministic_unit_vector, normalize_vector, tokenize_words,
};

/// Default vector dimensionality for the offline [`TfIdfDenseProjector`].
pub const DEFAULT_LOCAL_DENSE_DIM: usize = 256;

/// Minimum vector dimensionality for [`TfIdfDenseProjector`].
pub const MIN_LOCAL_DENSE_DIM: usize = 16;

/// Maximum unique vocabulary terms tracked by [`TfIdfDenseProjector`] IDF weights (`CS-37`).
pub const MAX_IDF_VOCAB_TERMS: usize = 65_536;

/// Maximum active episodes scanned when fitting IDF weights from SQLite (`CS-37`).
pub const MAX_CORPUS_FIT_DOCS: usize = 8_192;

const LOCAL_TFIDF_RUNNER_ID: &str = "local-dense:tfidf-proj-v1";
const LOCAL_DAEMON_RUNNER_PREFIX: &str = "local-daemon";
const MAX_ERROR_EXCERPT_BYTES: usize = 512;

/// English stop words downweighted in TF-IDF projection so high-information domain terms dominate.
const STOP_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could", "did",
    "do", "does", "for", "from", "had", "has", "have", "he", "her", "here", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "just", "me", "my", "no", "not", "of", "on", "or",
    "our", "out", "she", "should", "so", "some", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "us", "was", "we", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "would", "you", "your",
];

fn is_stop_word(word: &str) -> bool {
    STOP_WORDS.binary_search(&word).is_ok()
}

/// Pluggable local dense embedding runner trait (e.g. ONNX Runtime, local worker subprocess,
/// loopback daemon, or deterministic TF-IDF dense projector).
#[async_trait]
pub trait LocalEmbeddingRunner: Send + Sync + fmt::Debug {
    /// Stable runner identifier (included in SQLite embedding fingerprints).
    fn runner_id(&self) -> &str;

    /// Model identifier produced by this local runner.
    fn model_id(&self) -> &str;

    /// Fixed vector dimensionality emitted by this runner.
    fn dimensions(&self) -> usize;

    /// Compute dense embeddings for a bounded batch of clipped input strings.
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MnemopiError>;

    /// Cancellable variant of [`Self::embed_batch`].
    async fn embed_batch_cancellable(
        &self,
        texts: &[String],
        cancel: &CancelSignal,
    ) -> Result<Vec<Vec<f32>>, MnemopiError> {
        if cancel.is_cancelled() {
            return Err(MnemopiError::Internal(
                "local embedding runner cancelled".to_owned(),
            ));
        }
        self.embed_batch(texts).await
    }
}

/// Deterministic zero-dependency TF-IDF + multi-hash dense Rademacher projection runner.
///
/// Produces L2-normalized dense `f32` vectors across platforms with zero external ML binaries.
/// Optionally learns corpus IDF weights via [`Self::fit_corpus`] or [`Self::fit_from_store`].
pub struct TfIdfDenseProjector {
    dimensions: usize,
    model_id: String,
    doc_freq: RwLock<BTreeMap<String, u64>>,
    total_docs: AtomicU64,
}

impl fmt::Debug for TfIdfDenseProjector {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let vocab_size = self
            .doc_freq
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .len();
        formatter
            .debug_struct("TfIdfDenseProjector")
            .field("dimensions", &self.dimensions)
            .field("model_id", &self.model_id)
            .field("total_docs", &self.total_docs.load(Ordering::Relaxed))
            .field("vocab_size", &vocab_size)
            .finish()
    }
}

impl Default for TfIdfDenseProjector {
    fn default() -> Self {
        Self {
            dimensions: DEFAULT_LOCAL_DENSE_DIM,
            model_id: format!("tfidf-proj-d{DEFAULT_LOCAL_DENSE_DIM}"),
            doc_freq: RwLock::new(BTreeMap::new()),
            total_docs: AtomicU64::new(0),
        }
    }
}

impl TfIdfDenseProjector {
    /// Construct a deterministic TF-IDF dense projector with `dimensions` in
    /// `MIN_LOCAL_DENSE_DIM..=MAX_EMBEDDING_DIMENSIONS`.
    pub fn new(dimensions: usize) -> Result<Self, MnemopiError> {
        if !(MIN_LOCAL_DENSE_DIM..=MAX_EMBEDDING_DIMENSIONS).contains(&dimensions) {
            return Err(MnemopiError::InvalidArgument(format!(
                "local TF-IDF dense dimensions {dimensions} out of range {MIN_LOCAL_DENSE_DIM}..={MAX_EMBEDDING_DIMENSIONS}"
            )));
        }
        Ok(Self {
            dimensions,
            model_id: format!("tfidf-proj-d{dimensions}"),
            doc_freq: RwLock::new(BTreeMap::new()),
            total_docs: AtomicU64::new(0),
        })
    }

    /// Update corpus IDF document frequencies from a slice of document texts (bounded to
    /// [`MAX_IDF_VOCAB_TERMS`] unique terms).
    pub fn fit_corpus<S: AsRef<str>>(&self, documents: &[S]) {
        if documents.is_empty() {
            return;
        }
        let mut guard = self
            .doc_freq
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        for doc in documents.iter().take(MAX_CORPUS_FIT_DOCS) {
            let unique_tokens: BTreeSet<String> = tokenize_words(doc.as_ref())
                .into_iter()
                .filter(|token| token.len() >= 2)
                .collect();
            for token in unique_tokens {
                if let Some(count) = guard.get_mut(&token) {
                    *count = count.saturating_add(1);
                } else if guard.len() < MAX_IDF_VOCAB_TERMS {
                    guard.insert(token, 1);
                }
            }
            self.total_docs.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Fit IDF document frequencies from active episodes currently stored in `store`.
    pub fn fit_from_store(&self, store: &MnemopiStore) -> Result<usize, MnemopiError> {
        let cap = i64::try_from(MAX_CORPUS_FIT_DOCS).unwrap_or(8_192);
        let docs: Vec<String> = {
            let conn = store.lock()?;
            let mut stmt = conn.prepare(
                "SELECT content
                 FROM episodic_memory
                 WHERE forgotten = 0 AND invalidated = 0
                 ORDER BY created_at_ms DESC, id ASC
                 LIMIT ?1",
            )?;
            let rows = stmt.query_map([cap], |row| row.get::<_, String>(0))?;
            rows.collect::<Result<Vec<_>, _>>()?
        };
        let count = docs.len();
        self.fit_corpus(&docs);
        Ok(count)
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "document frequencies are bounded by MAX_CORPUS_FIT_DOCS and feed smooth logarithmic IDF weights"
    )]
    fn idf_weight(term: &str, df_table: &BTreeMap<String, u64>, total_docs: u64) -> f64 {
        let stop_factor = if is_stop_word(term) { 0.35 } else { 1.0 };
        if total_docs == 0 {
            return stop_factor;
        }
        let doc_freq = df_table.get(term).copied().unwrap_or(0);
        let idf = (((total_docs as f64) + 1.0) / ((doc_freq as f64) + 1.0)).ln() + 1.0;
        idf * stop_factor
    }

    /// Deterministically project one input text into an L2-normalized dense `Vec<f32>`.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "final dense coordinates are normalized f32 values"
    )]
    pub fn project_text(&self, text: &str) -> Vec<f32> {
        let dim = self.dimensions;
        let mut accum = vec![0.0_f64; dim];
        let tokens = tokenize_words(text);
        let df_guard = self.doc_freq.read().unwrap_or_else(PoisonError::into_inner);
        let total_docs = self.total_docs.load(Ordering::Relaxed);

        let mut unigram_tf: BTreeMap<&str, u32> = BTreeMap::new();
        for tok in &tokens {
            if tok.len() >= 2 {
                let entry = unigram_tf.entry(tok.as_str()).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }

        let mut bigram_tf: BTreeMap<String, u32> = BTreeMap::new();
        for window in tokens.windows(2) {
            if let [first, second] = window {
                if first.len() >= 2 && second.len() >= 2 {
                    let key = format!("{first} {second}");
                    let entry = bigram_tf.entry(key).or_insert(0);
                    *entry = entry.saturating_add(1);
                }
            }
        }

        let mut char_trigram_tf: BTreeMap<String, u32> = BTreeMap::new();
        for tok in &tokens {
            let chars: Vec<char> = tok.chars().collect();
            if chars.len() >= 3 {
                for tri in chars.windows(3) {
                    let key: String = tri.iter().collect();
                    let entry = char_trigram_tf.entry(key).or_insert(0);
                    *entry = entry.saturating_add(1);
                }
            }
        }

        for (term, count) in &unigram_tf {
            let sublinear_tf = 1.0 + f64::from(*count).ln();
            let weight = 2.0 * sublinear_tf * Self::idf_weight(term, &df_guard, total_docs);
            project_rademacher(&mut accum, b"u1:", term.as_bytes(), weight);
        }

        for (bigram, count) in &bigram_tf {
            let sublinear_tf = 1.0 + f64::from(*count).ln();
            let weight = 1.35 * sublinear_tf;
            project_rademacher(&mut accum, b"b2:", bigram.as_bytes(), weight);
        }

        for (trigram, count) in &char_trigram_tf {
            let sublinear_tf = 1.0 + f64::from(*count).ln();
            let weight = 0.65 * sublinear_tf;
            project_rademacher(&mut accum, b"c3:", trigram.as_bytes(), weight);
        }

        let trimmed = text.trim();
        if unigram_tf.is_empty()
            && bigram_tf.is_empty()
            && char_trigram_tf.is_empty()
            && !trimmed.is_empty()
        {
            project_rademacher(&mut accum, b"raw:", trimmed.as_bytes(), 1.0);
        }

        let as_f32: Vec<f32> = accum.into_iter().map(|val| val as f32).collect();
        normalize_vector(&as_f32).unwrap_or_else(|| {
            if trimmed.is_empty() {
                as_f32
            } else {
                deterministic_unit_vector(trimmed, dim)
            }
        })
    }
}

/// Sparse Johnson-Lindenstrauss / Rademacher projection using 4 independent signed coordinates
/// extracted from one SHA-256 digest (`1 / sqrt(4) = 0.5` energy preservation).
fn project_rademacher(accum: &mut [f64], domain: &[u8], feature: &[u8], weight: f64) {
    let dim = accum.len();
    if dim == 0 || !weight.is_finite() || weight == 0.0 {
        return;
    }
    let mut hasher = Sha256::new();
    hasher.update(domain);
    hasher.update(feature);
    let digest: [u8; 32] = hasher.finalize().into();

    let scaled = weight * 0.5;
    for &[b0, b1, b2, b3, sign_byte] in digest.as_chunks::<5>().0.iter().take(4) {
        let idx = (u32::from_le_bytes([b0, b1, b2, b3]) as usize) % dim;
        let sign = if (sign_byte & 1) == 0 { 1.0 } else { -1.0 };
        if let Some(target) = accum.get_mut(idx) {
            *target += sign * scaled;
        }
    }
}

#[async_trait]
impl LocalEmbeddingRunner for TfIdfDenseProjector {
    fn runner_id(&self) -> &str {
        LOCAL_TFIDF_RUNNER_ID
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MnemopiError> {
        Ok(texts.iter().map(|text| self.project_text(text)).collect())
    }
}

/// Configuration for [`LocalDaemonEmbeddingRunner`] connecting to a loopback-only external
/// local embedding daemon or ONNX HTTP server (e.g. `http://127.0.0.1:8080/v1/embeddings`).
#[derive(Debug, Clone)]
pub struct LocalDaemonEmbeddingConfig {
    pub endpoint_url: String,
    pub model: String,
    pub dimensions: usize,
    pub timeout_ms: u64,
    pub retry_policy: RetryPolicy,
}

impl LocalDaemonEmbeddingConfig {
    /// Construct a loopback local daemon configuration.
    pub fn new(
        endpoint_url: impl Into<String>,
        model: impl Into<String>,
        dimensions: usize,
    ) -> Self {
        Self {
            endpoint_url: endpoint_url.into(),
            model: model.into(),
            dimensions,
            timeout_ms: DEFAULT_EMBEDDING_TIMEOUT_MS,
            retry_policy: RetryPolicy::default(),
        }
    }

    /// Override the bounded request timeout in milliseconds.
    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms.clamp(MIN_EMBEDDING_TIMEOUT_MS, MAX_EMBEDDING_TIMEOUT_MS);
        self
    }

    /// Override the pre-delta [`RetryPolicy`].
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }
}

#[derive(Serialize)]
struct LocalDaemonRequest<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Deserialize)]
struct SimpleEmbeddingsResponse {
    embeddings: Vec<Vec<f32>>,
}

/// External loopback-only local embedding daemon / ONNX HTTP runner routed through
/// [`ScopedHttpCredentialBroker`] with [`RedirectPolicy::DenyAll`].
#[derive(Clone)]
pub struct LocalDaemonEmbeddingRunner {
    endpoint_url: String,
    runner_id: String,
    model_id: String,
    dimensions: usize,
    timeout_ms: u64,
    retry_policy: RetryPolicy,
    broker: Arc<ScopedHttpCredentialBroker>,
    clock: Arc<dyn Clock>,
}

impl fmt::Debug for LocalDaemonEmbeddingRunner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LocalDaemonEmbeddingRunner")
            .field("runner_id", &self.runner_id)
            .field("endpoint_url", &self.endpoint_url)
            .field("model_id", &self.model_id)
            .field("dimensions", &self.dimensions)
            .field("timeout_ms", &self.timeout_ms)
            .finish_non_exhaustive()
    }
}

impl LocalDaemonEmbeddingRunner {
    /// Construct a loopback-only local embedding daemon runner.
    ///
    /// Fails closed if `config.endpoint_url` does not target loopback (`127.0.0.1`, `::1`,
    /// or `localhost`), uses a non-HTTP scheme, or includes embedded credentials.
    pub fn new(
        config: &LocalDaemonEmbeddingConfig,
        broker: Arc<ScopedHttpCredentialBroker>,
    ) -> Result<Self, MnemopiError> {
        let model = config.model.trim();
        if model.is_empty() || model.len() > 256 || model.chars().any(char::is_control) {
            return Err(MnemopiError::InvalidArgument(
                "local daemon embedding model must be non-empty and <= 256 bytes".to_owned(),
            ));
        }
        if config.dimensions == 0 || config.dimensions > MAX_EMBEDDING_DIMENSIONS {
            return Err(MnemopiError::InvalidArgument(format!(
                "local daemon embedding dimensions {} out of range 1..={MAX_EMBEDDING_DIMENSIONS}",
                config.dimensions
            )));
        }
        let endpoint_url = validate_loopback_endpoint(&config.endpoint_url)?;
        let runner_id = format!("{LOCAL_DAEMON_RUNNER_PREFIX}:{model}");
        Ok(Self {
            endpoint_url,
            runner_id,
            model_id: model.to_owned(),
            dimensions: config.dimensions,
            timeout_ms: config
                .timeout_ms
                .clamp(MIN_EMBEDDING_TIMEOUT_MS, MAX_EMBEDDING_TIMEOUT_MS),
            retry_policy: config.retry_policy,
            broker,
            clock: Arc::new(SystemClock),
        })
    }

    /// Override the [`Clock`] used for pre-delta retry classification.
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    async fn embed_batch_inner(
        &self,
        texts: &[String],
        cancel: &CancelSignal,
    ) -> Result<Vec<Vec<f32>>, MnemopiError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let body = serde_json::to_vec(&LocalDaemonRequest {
            model: &self.model_id,
            input: texts,
        })?;
        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert("accept".to_owned(), "application/json".to_owned());

        let expected_count = texts.len();
        let expected_dim = self.dimensions;
        let policy = self.retry_policy;

        let result = execute_pre_delta_with_retry(
            &policy,
            cancel,
            self.clock.as_ref(),
            |delay: Duration| async move {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
            },
            |_attempt_num| {
                let req_body = body.clone();
                let req_headers = headers.clone();
                let broker = Arc::clone(&self.broker);
                let clock = Arc::clone(&self.clock);
                let endpoint_url = self.endpoint_url.clone();
                let timeout_ms = self.timeout_ms;
                let cancel_attempt = cancel.clone();

                async move {
                    let epochs = broker.epochs().current();
                    let request = HttpBrokerRequest {
                        method: "POST".to_owned(),
                        url: endpoint_url,
                        headers: req_headers,
                        body: req_body,
                        secret_handle: None,
                        credential_header: None,
                        credential_prefix: None,
                        credential_scope: None,
                        redirect_policy: RedirectPolicy::DenyAll,
                        timeout_ms,
                        lease_epoch: epochs.lease_epoch,
                        policy_epoch: epochs.policy_epoch,
                        capability_epoch: epochs.capability_epoch,
                    };

                    let Some(http_result) =
                        race_with_cancel(broker.execute_http(request), &cancel_attempt).await
                    else {
                        return PreDeltaAttemptOutcome::FatalError(MnemopiError::Internal(
                            "local embedding daemon request cancelled".to_owned(),
                        ));
                    };

                    let response = match http_result {
                        Ok(resp) => resp,
                        Err(sdk_err) => {
                            let is_transient = matches!(
                                sdk_err,
                                SdkError::TimedOut(_) | SdkError::ConnectionLost(_)
                            );
                            let scrubbed =
                                scrub_error_message(&broker.scrub_diagnostic(&sdk_err.to_string()));
                            let err = MnemopiError::Internal(format!(
                                "local embedding daemon broker error: {scrubbed}"
                            ));
                            return if is_transient {
                                PreDeltaAttemptOutcome::RetryableError {
                                    error: err,
                                    emitted_any_delta: false,
                                    retry_after: None,
                                }
                            } else {
                                PreDeltaAttemptOutcome::FatalError(err)
                            };
                        }
                    };

                    match classify_http_response(
                        response.status,
                        &response.headers,
                        clock.now_unix_ms(),
                        &policy,
                    ) {
                        RetryableHttpOutcome::Success => {
                            match parse_local_daemon_response(
                                &response.body,
                                expected_count,
                                expected_dim,
                                Some(broker.as_ref()),
                            ) {
                                Ok(vectors) => PreDeltaAttemptOutcome::Completed(vectors),
                                Err(parse_err) => PreDeltaAttemptOutcome::FatalError(
                                    scrub_broker_error(&broker, parse_err),
                                ),
                            }
                        }
                        RetryableHttpOutcome::Retryable {
                            status,
                            retry_after,
                        } => {
                            let excerpt = scrub_error_message(
                                &broker.scrubbed_error_excerpt(&response, MAX_ERROR_EXCERPT_BYTES),
                            );
                            PreDeltaAttemptOutcome::RetryableError {
                                error: MnemopiError::Internal(format!(
                                    "local embedding daemon transient HTTP {status}: {excerpt}"
                                )),
                                emitted_any_delta: false,
                                retry_after,
                            }
                        }
                        RetryableHttpOutcome::NonRetryable { status } => {
                            let excerpt = scrub_error_message(
                                &broker.scrubbed_error_excerpt(&response, MAX_ERROR_EXCERPT_BYTES),
                            );
                            PreDeltaAttemptOutcome::FatalError(MnemopiError::Internal(format!(
                                "local embedding daemon HTTP {status}: {excerpt}"
                            )))
                        }
                    }
                }
            },
        )
        .await;

        match result {
            Ok(vectors) => Ok(vectors),
            Err(PreDeltaRetryError::Cancelled) => Err(MnemopiError::Internal(
                "local embedding daemon request cancelled".to_owned(),
            )),
            Err(PreDeltaRetryError::Attempt(error)) => Err(error),
        }
    }
}

#[async_trait]
impl LocalEmbeddingRunner for LocalDaemonEmbeddingRunner {
    fn runner_id(&self) -> &str {
        &self.runner_id
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MnemopiError> {
        self.embed_batch_inner(texts, &CancelSignal::never()).await
    }

    async fn embed_batch_cancellable(
        &self,
        texts: &[String],
        cancel: &CancelSignal,
    ) -> Result<Vec<Vec<f32>>, MnemopiError> {
        self.embed_batch_inner(texts, cancel).await
    }
}

/// Pluggable local dense embedding provider wrapping any [`LocalEmbeddingRunner`] with
/// uniform input clipping, bounded batching, cancellation checks, and vector validation.
#[derive(Clone)]
pub struct LocalDenseEmbeddingProvider {
    runner: Arc<dyn LocalEmbeddingRunner>,
    batch_size: usize,
    max_input_bytes: usize,
}

impl fmt::Debug for LocalDenseEmbeddingProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LocalDenseEmbeddingProvider")
            .field("runner_id", &self.runner.runner_id())
            .field("model_id", &self.runner.model_id())
            .field("dimensions", &self.runner.dimensions())
            .field("batch_size", &self.batch_size)
            .field("max_input_bytes", &self.max_input_bytes)
            .finish()
    }
}

impl Default for LocalDenseEmbeddingProvider {
    fn default() -> Self {
        Self {
            runner: Arc::new(TfIdfDenseProjector::default()),
            batch_size: DEFAULT_EMBEDDING_BATCH_SIZE,
            max_input_bytes: MAX_EMBEDDING_INPUT_BYTES,
        }
    }
}

impl LocalDenseEmbeddingProvider {
    /// Create a zero-dependency offline TF-IDF dense projection provider at `dimensions`.
    pub fn offline_tfidf(dimensions: usize) -> Result<Self, MnemopiError> {
        let projector = TfIdfDenseProjector::new(dimensions)?;
        Self::with_runner(Arc::new(projector))
    }

    /// Create an offline TF-IDF dense provider pre-fitted on the active episodes of `store`.
    pub fn offline_tfidf_from_store(
        dimensions: usize,
        store: &MnemopiStore,
    ) -> Result<Self, MnemopiError> {
        let projector = TfIdfDenseProjector::new(dimensions)?;
        let _fitted = projector.fit_from_store(store)?;
        Self::with_runner(Arc::new(projector))
    }

    /// Create a loopback-only external local embedding daemon provider routed through `broker`.
    pub fn daemon(
        config: &LocalDaemonEmbeddingConfig,
        broker: Arc<ScopedHttpCredentialBroker>,
    ) -> Result<Self, MnemopiError> {
        let runner = LocalDaemonEmbeddingRunner::new(config, broker)?;
        Self::with_runner(Arc::new(runner))
    }

    /// Wrap any custom [`LocalEmbeddingRunner`] (such as an ONNX Runtime or fastembed worker).
    pub fn with_runner(runner: Arc<dyn LocalEmbeddingRunner>) -> Result<Self, MnemopiError> {
        let dim = runner.dimensions();
        if dim == 0 || dim > MAX_EMBEDDING_DIMENSIONS {
            return Err(MnemopiError::InvalidArgument(format!(
                "local embedding runner dimensions {dim} out of range 1..={MAX_EMBEDDING_DIMENSIONS}"
            )));
        }
        Ok(Self {
            runner,
            batch_size: DEFAULT_EMBEDDING_BATCH_SIZE,
            max_input_bytes: MAX_EMBEDDING_INPUT_BYTES,
        })
    }

    /// Override the maximum batch size per runner call (`1..=MAX_EMBEDDING_BATCH_SIZE`).
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.clamp(1, MAX_EMBEDDING_BATCH_SIZE);
        self
    }

    /// Override the maximum UTF-8 byte length per input (`256..=MAX_EMBEDDING_INPUT_BYTES`).
    pub fn with_max_input_bytes(mut self, max_input_bytes: usize) -> Self {
        self.max_input_bytes = max_input_bytes.clamp(256, MAX_EMBEDDING_INPUT_BYTES);
        self
    }

    /// Borrow the underlying [`LocalEmbeddingRunner`].
    pub fn runner(&self) -> &Arc<dyn LocalEmbeddingRunner> {
        &self.runner
    }
}

#[async_trait]
impl EmbeddingProvider for LocalDenseEmbeddingProvider {
    fn provider_id(&self) -> &str {
        self.runner.runner_id()
    }

    fn dimensions(&self) -> usize {
        self.runner.dimensions()
    }

    fn model_id(&self) -> &str {
        self.runner.model_id()
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MnemopiError> {
        self.embed_batch_cancellable(texts, &CancelSignal::never())
            .await
    }

    async fn embed_batch_cancellable(
        &self,
        texts: &[String],
        cancel: &CancelSignal,
    ) -> Result<Vec<Vec<f32>>, MnemopiError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let expected_dim = self.runner.dimensions();
        let mut all_vectors = Vec::with_capacity(texts.len());
        for raw_chunk in texts.chunks(self.batch_size) {
            if cancel.is_cancelled() {
                return Err(MnemopiError::Internal(
                    "local dense embedding batch cancelled".to_owned(),
                ));
            }
            let clipped: Vec<String> = raw_chunk
                .iter()
                .map(|text| clip_embedding_input(text, self.max_input_bytes))
                .collect();
            let raw_vectors = self
                .runner
                .embed_batch_cancellable(&clipped, cancel)
                .await?;
            if raw_vectors.len() != clipped.len() {
                return Err(MnemopiError::Internal(format!(
                    "local embedding runner returned {} vectors for {} inputs",
                    raw_vectors.len(),
                    clipped.len()
                )));
            }
            for (input_text, raw_vec) in clipped.iter().zip(raw_vectors) {
                if input_text.trim().is_empty()
                    && raw_vec.len() == expected_dim
                    && raw_vec.iter().all(|val| val.is_finite())
                {
                    all_vectors.push(normalize_vector(&raw_vec).unwrap_or(raw_vec));
                    continue;
                }
                let normalized = validate_and_normalize_embedding(&raw_vec, expected_dim)?;
                all_vectors.push(normalized);
            }
        }
        Ok(all_vectors)
    }
}

fn validate_loopback_endpoint(raw_url: &str) -> Result<String, MnemopiError> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return Err(MnemopiError::InvalidArgument(
            "local daemon URL must not be empty".to_owned(),
        ));
    }
    let parsed = Url::parse(trimmed).map_err(|error| {
        MnemopiError::InvalidArgument(format!("invalid local daemon URL: {error}"))
    })?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(MnemopiError::InvalidArgument(format!(
            "local daemon URL scheme `{}` is not supported; expected http or https",
            parsed.scheme()
        )));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(MnemopiError::InvalidArgument(
            "local daemon URL must not contain embedded userinfo".to_owned(),
        ));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(MnemopiError::InvalidArgument(
            "local daemon URL must not contain query parameters or fragments".to_owned(),
        ));
    }
    let is_loopback = match parsed.host() {
        Some(Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        Some(Host::Ipv4(addr)) => addr.is_loopback(),
        Some(Host::Ipv6(addr)) => addr.is_loopback(),
        None => false,
    };
    if !is_loopback {
        return Err(MnemopiError::InvalidArgument(
            "LocalDaemonEmbeddingRunner only permits loopback hosts (127.0.0.1, ::1, localhost)"
                .to_owned(),
        ));
    }
    Ok(parsed.to_string())
}

fn parse_local_daemon_response(
    body: &[u8],
    expected_count: usize,
    expected_dim: usize,
    broker: Option<&ScopedHttpCredentialBroker>,
) -> Result<Vec<Vec<f32>>, MnemopiError> {
    if let Ok(openai_vectors) =
        parse_openai_embeddings_response_with_broker(body, expected_count, expected_dim, broker)
    {
        return Ok(openai_vectors);
    }
    let simple: SimpleEmbeddingsResponse = serde_json::from_slice(body).map_err(|error| {
        let raw = format!("invalid local daemon embedding JSON response: {error}");
        let broker_scrubbed = match broker {
            Some(cred_broker) => cred_broker.scrub_diagnostic(&raw),
            None => raw,
        };
        MnemopiError::Internal(scrub_error_message(&broker_scrubbed))
    })?;
    if simple.embeddings.len() != expected_count {
        return Err(MnemopiError::Internal(format!(
            "local daemon embedding count mismatch: expected {expected_count}, got {}",
            simple.embeddings.len()
        )));
    }
    let mut normalized = Vec::with_capacity(expected_count);
    for raw_vec in simple.embeddings {
        normalized.push(validate_and_normalize_embedding(&raw_vec, expected_dim)?);
    }
    Ok(normalized)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::cosine_similarity;

    #[test]
    fn tfidf_dense_projector_is_deterministic_and_ranks_semantically_related_text_higher() {
        let projector = TfIdfDenseProjector::new(256).unwrap();
        projector.fit_corpus(&[
            "Rust compiler borrow checker lifetimes and ownership",
            "SQLite WAL journal checkpoint FTS5 full text search",
            "PostgreSQL replication streaming failover cluster",
        ]);

        let query_vec = projector.project_text("Rust borrow checker lifetimes");
        let rust_vec = projector.project_text("Rust compiler borrow checker ownership");
        let pg_vec = projector.project_text("PostgreSQL streaming replication failover");

        assert_eq!(query_vec.len(), 256);
        assert_eq!(
            query_vec,
            projector.project_text("Rust borrow checker lifetimes"),
            "projection must be deterministic"
        );
        let sim_rust = cosine_similarity(&query_vec, &rust_vec).unwrap();
        let sim_pg = cosine_similarity(&query_vec, &pg_vec).unwrap();
        assert!(
            sim_rust > sim_pg + 0.3,
            "expected sim_rust ({sim_rust}) >> sim_pg ({sim_pg})"
        );
    }

    #[test]
    fn loopback_validation_rejects_remote_hosts_and_allows_localhost() {
        assert!(validate_loopback_endpoint("http://127.0.0.1:8080/v1/embeddings").is_ok());
        assert!(validate_loopback_endpoint("http://localhost:11434/v1/embeddings").is_ok());
        assert!(validate_loopback_endpoint("http://[::1]:8080/embed").is_ok());
        assert!(validate_loopback_endpoint("").is_err());
        assert!(validate_loopback_endpoint("https://api.openai.com/v1/embeddings").is_err());
        assert!(validate_loopback_endpoint("http://10.0.0.5:8080/v1/embeddings").is_err());
        assert!(validate_loopback_endpoint("http://user:pass@127.0.0.1:8080/embed").is_err());
        assert!(validate_loopback_endpoint("http://127.0.0.1:8080/embed?key=secret").is_err());
        assert!(validate_loopback_endpoint("http://127.0.0.1:8080/embed#fragment").is_err());
    }

    #[test]
    fn tfidf_dense_projector_produces_unit_vectors_even_when_rademacher_buckets_cancel() {
        let projector = TfIdfDenseProjector::new(MIN_LOCAL_DENSE_DIM).unwrap();
        for sample in ["👍", "...", "???", ":)", "{}"] {
            let projected = projector.project_text(sample);
            let validated = validate_and_normalize_embedding(&projected, MIN_LOCAL_DENSE_DIM)
                .expect("symbol input must produce finite unit-norm vector");
            assert_eq!(validated.len(), MIN_LOCAL_DENSE_DIM);
        }

        // Verify a real Rademacher bucket cancellation on symbol-only text at minimum dimension
        // still falls back to a deterministic unit vector.
        let alphabet = ['!', '@', '#', '$', '%', '^', '&', '*'];
        let mut found_cancellation = false;
        for idx in 0..20_000_usize {
            let mut val = idx;
            let mut candidate = String::with_capacity(8);
            for _ in 0..6 {
                candidate.push(alphabet[val % alphabet.len()]);
                val /= alphabet.len();
            }
            let mut accum = vec![0.0_f64; MIN_LOCAL_DENSE_DIM];
            project_rademacher(&mut accum, b"raw:", candidate.as_bytes(), 1.0);
            if accum.iter().all(|&coord| coord == 0.0) {
                found_cancellation = true;
                let projected = projector.project_text(&candidate);
                assert_eq!(
                    projected,
                    deterministic_unit_vector(&candidate, MIN_LOCAL_DENSE_DIM)
                );
                assert!(validate_and_normalize_embedding(&projected, MIN_LOCAL_DENSE_DIM).is_ok());
                break;
            }
        }
        assert!(
            found_cancellation,
            "expected to exercise real Rademacher cancellation at minimum dimension"
        );
    }
}
