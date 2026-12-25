//! Remote OpenAI-compatible `/v1/embeddings` provider routed through
//! [`oms_security_runtime::ScopedHttpCredentialBroker`] (`reqwest` + `rustls-tls`) with
//! strict `RedirectPolicy::DenyAll` (`RFC-0001 R19`), bounded batching/timeouts, secret scrubbing,
//! and pre-delta retry via `oms-provider-support::retry`.

use std::{collections::BTreeMap, fmt, sync::Arc, time::Duration};

use async_trait::async_trait;
use oms_contracts::{CredentialScope, HttpBrokerRequest, RedirectPolicy, SecretHandleId};
use oms_provider_support::{
    retry::{
        PreDeltaAttemptOutcome, PreDeltaRetryError, RetryPolicy, RetryableHttpOutcome,
        classify_http_response, execute_pre_delta_with_retry,
    },
    scrub::scrub_error_message,
};
use oms_sdk::{CancelSignal, Clock, HttpCredentialBroker, SdkError, SystemClock};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochs, ScopedHttpCredentialBroker, canonical_origin,
};
use serde::{Deserialize, Serialize};
use url::Url;

use super::{
    DEFAULT_EMBEDDING_BATCH_SIZE, DEFAULT_EMBEDDING_TIMEOUT_MS, EmbeddingProvider,
    MAX_EMBEDDING_BATCH_SIZE, MAX_EMBEDDING_DIMENSIONS, MAX_EMBEDDING_INPUT_BYTES,
    MAX_EMBEDDING_TIMEOUT_MS, MIN_EMBEDDING_TIMEOUT_MS, clip_embedding_input, race_with_cancel,
    validate_and_normalize_embedding,
};
use crate::db::MnemopiError;

const MAX_MODEL_NAME_BYTES: usize = 256;
const MAX_EXTRA_HEADERS: usize = 16;
const MAX_ERROR_BODY_EXCERPT_BYTES: usize = 512;

/// Forbidden caller-supplied extra headers (anti-header-smuggling + broker-owned auth headers).
const FORBIDDEN_EXTRA_HEADERS: &[&str] = &[
    "authorization",
    "proxy-authorization",
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "x-api-key",
    "api-key",
];

/// Configuration for [`OpenAiCompatibleEmbeddingProvider`].
///
/// Holds only an opaque [`SecretHandleId`] (never raw API keys) and enforces
/// [`RedirectPolicy::DenyAll`] (`RFC-0001 R19`).
#[derive(Clone)]
pub struct OpenAiEmbeddingConfig {
    pub base_url: String,
    pub model: String,
    pub dimensions: usize,
    pub send_dimensions_param: bool,
    pub secret_handle: Option<SecretHandleId>,
    pub credential_header: Option<String>,
    pub credential_prefix: Option<String>,
    pub credential_scope: Option<CredentialScope>,
    pub redirect_policy: RedirectPolicy,
    pub batch_size: usize,
    pub timeout_ms: u64,
    pub max_input_bytes: usize,
    pub retry_policy: RetryPolicy,
    pub extra_headers: BTreeMap<String, String>,
}

impl fmt::Debug for OpenAiEmbeddingConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let extra_header_names: Vec<&str> = self.extra_headers.keys().map(String::as_str).collect();
        formatter
            .debug_struct("OpenAiEmbeddingConfig")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("dimensions", &self.dimensions)
            .field("send_dimensions_param", &self.send_dimensions_param)
            .field("secret_handle", &self.secret_handle)
            .field("credential_header", &self.credential_header)
            .field("credential_scope", &self.credential_scope)
            .field("redirect_policy", &self.redirect_policy)
            .field("batch_size", &self.batch_size)
            .field("timeout_ms", &self.timeout_ms)
            .field("max_input_bytes", &self.max_input_bytes)
            .field("retry_policy", &self.retry_policy)
            .field("extra_header_names", &extra_header_names)
            .finish_non_exhaustive()
    }
}

impl OpenAiEmbeddingConfig {
    /// Construct a default configuration targeting `base_url` and `model` at `dimensions`
    /// with [`RedirectPolicy::DenyAll`].
    pub fn new(base_url: impl Into<String>, model: impl Into<String>, dimensions: usize) -> Self {
        Self {
            base_url: base_url.into(),
            model: model.into(),
            dimensions,
            send_dimensions_param: false,
            secret_handle: None,
            credential_header: None,
            credential_prefix: None,
            credential_scope: None,
            redirect_policy: RedirectPolicy::DenyAll,
            batch_size: DEFAULT_EMBEDDING_BATCH_SIZE,
            timeout_ms: DEFAULT_EMBEDDING_TIMEOUT_MS,
            max_input_bytes: MAX_EMBEDDING_INPUT_BYTES,
            retry_policy: RetryPolicy::default(),
            extra_headers: BTreeMap::new(),
        }
    }

    /// Attach an opaque [`SecretHandleId`] resolved by [`ScopedHttpCredentialBroker`] at the
    /// transport boundary (`Authorization: Bearer <secret>` by default).
    pub fn with_secret_handle(mut self, handle: SecretHandleId) -> Self {
        self.secret_handle = Some(handle);
        if self.credential_header.is_none() {
            self.credential_header = Some("authorization".to_owned());
        }
        if self.credential_prefix.is_none() {
            self.credential_prefix = Some("Bearer ".to_owned());
        }
        self
    }

    /// Override the credential header name injected by the broker (default `"authorization"`).
    pub fn with_credential_header(mut self, header: impl Into<String>) -> Self {
        self.credential_header = Some(header.into());
        self
    }

    /// Override the credential value prefix injected by the broker (default `"Bearer "`).
    pub fn with_credential_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.credential_prefix = Some(prefix.into());
        self
    }

    /// Attach a [`CredentialScope`] binding the secret to a provider instance and account.
    pub fn with_credential_scope(mut self, scope: CredentialScope) -> Self {
        self.credential_scope = Some(scope);
        self
    }

    /// Toggle whether the JSON request body includes `"dimensions": <dim>`.
    pub const fn with_send_dimensions_param(mut self, enabled: bool) -> Self {
        self.send_dimensions_param = enabled;
        self
    }

    /// Configure the per-request batch size (clamped to `1..=MAX_EMBEDDING_BATCH_SIZE`).
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.clamp(1, MAX_EMBEDDING_BATCH_SIZE);
        self
    }

    /// Configure the bounded per-request timeout in milliseconds
    /// (clamped to `MIN_EMBEDDING_TIMEOUT_MS..=MAX_EMBEDDING_TIMEOUT_MS`).
    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms.clamp(MIN_EMBEDDING_TIMEOUT_MS, MAX_EMBEDDING_TIMEOUT_MS);
        self
    }

    /// Configure the maximum UTF-8 byte length per input (clamped to `256..=MAX_EMBEDDING_INPUT_BYTES`).
    pub fn with_max_input_bytes(mut self, max_input_bytes: usize) -> Self {
        self.max_input_bytes = max_input_bytes.clamp(256, MAX_EMBEDDING_INPUT_BYTES);
        self
    }

    /// Configure the bounded pre-delta [`RetryPolicy`] from `oms-provider-support::retry`.
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Set the explicit redirect policy. Only [`RedirectPolicy::DenyAll`] is permitted by
    /// [`OpenAiCompatibleEmbeddingProvider::new`] (`RFC-0001 R19`).
    pub fn with_redirect_policy(mut self, policy: RedirectPolicy) -> Self {
        self.redirect_policy = policy;
        self
    }

    /// Add an optional non-sensitive HTTP header (e.g. `"http-referer"`, `"x-title"`).
    pub fn with_extra_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_headers.insert(name.into(), value.into());
        self
    }
}

/// Resolve an OpenAI-compatible base URL into its canonical `/v1/embeddings` endpoint URL.
///
/// Enforces `http`/`https` schemes, non-empty host, and rejects embedded URL userinfo,
/// query strings, or fragments (`RFC-0001 R19`).
pub fn resolve_embeddings_endpoint(base_url: &str) -> Result<String, MnemopiError> {
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        return Err(MnemopiError::InvalidArgument(
            "embedding base_url must not be empty".to_owned(),
        ));
    }
    let mut parsed = Url::parse(trimmed).map_err(|error| {
        MnemopiError::InvalidArgument(format!("invalid embedding base_url: {error}"))
    })?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(MnemopiError::InvalidArgument(format!(
            "embedding base_url scheme `{}` is not supported; expected http or https",
            parsed.scheme()
        )));
    }
    if parsed.host_str().is_none() {
        return Err(MnemopiError::InvalidArgument(
            "embedding base_url must include a host".to_owned(),
        ));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(MnemopiError::InvalidArgument(
            "embedding base_url must not contain embedded userinfo credentials".to_owned(),
        ));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(MnemopiError::InvalidArgument(
            "embedding base_url must not contain query parameters or fragments".to_owned(),
        ));
    }

    let trimmed_path = parsed.path().trim_end_matches('/');
    let resolved_path = if trimmed_path.is_empty() {
        "/v1/embeddings".to_owned()
    } else if trimmed_path.ends_with("/embeddings") {
        trimmed_path.to_owned()
    } else {
        format!("{trimmed_path}/embeddings")
    };
    parsed.set_path(&resolved_path);
    Ok(parsed.to_string())
}

/// Register an embedding API secret into [`ScopedHttpCredentialBroker`] locked strictly to
/// the resolved `/v1/embeddings` origin, exact path prefix, `POST` method, and
/// [`RedirectPolicy::DenyAll`] (`RFC-0001 R19`).
pub fn register_embedding_secret(
    broker: &ScopedHttpCredentialBroker,
    handle: SecretHandleId,
    secret_value: impl Into<String>,
    base_url: &str,
) -> Result<(), MnemopiError> {
    let endpoint = resolve_embeddings_endpoint(base_url)?;
    let parsed = Url::parse(&endpoint).map_err(|error| {
        MnemopiError::InvalidArgument(format!("failed parsing resolved endpoint: {error}"))
    })?;
    let origin = canonical_origin(&parsed).map_err(map_sdk_error)?;
    let path_prefix = parsed.path().to_owned();
    let entry = BrokerSecretEntry::new(handle, secret_value, vec![origin], vec![path_prefix])
        .map_err(map_sdk_error)?
        .with_allowed_methods(["POST"])
        .with_max_redirect_policy(RedirectPolicy::DenyAll);
    broker.register_secret(entry).map_err(map_sdk_error)
}

#[derive(Serialize)]
struct OpenAiEmbeddingRequest<'a> {
    model: &'a str,
    input: &'a [String],
    encoding_format: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<usize>,
}

#[derive(Deserialize)]
struct OpenAiEmbeddingResponse {
    data: Vec<OpenAiEmbeddingRow>,
}

#[derive(Deserialize)]
struct OpenAiEmbeddingRow {
    index: usize,
    embedding: Vec<f32>,
}

/// Remote OpenAI-compatible `/v1/embeddings` provider backed by [`ScopedHttpCredentialBroker`]
/// (`reqwest` + `rustls-tls`) with `RedirectPolicy::DenyAll` (`RFC-0001 R19`) and bounded
/// pre-delta retry.
#[derive(Clone)]
pub struct OpenAiCompatibleEmbeddingProvider {
    config: OpenAiEmbeddingConfig,
    endpoint_url: String,
    provider_id: String,
    broker: Arc<ScopedHttpCredentialBroker>,
    clock: Arc<dyn Clock>,
    pinned_epochs: Option<LiveEpochs>,
}

impl fmt::Debug for OpenAiCompatibleEmbeddingProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiCompatibleEmbeddingProvider")
            .field("provider_id", &self.provider_id)
            .field("endpoint_url", &self.endpoint_url)
            .field("dimensions", &self.config.dimensions)
            .field("batch_size", &self.config.batch_size)
            .field("timeout_ms", &self.config.timeout_ms)
            .field("redirect_policy", &self.config.redirect_policy)
            .finish_non_exhaustive()
    }
}

impl OpenAiCompatibleEmbeddingProvider {
    /// Construct and validate a new [`OpenAiCompatibleEmbeddingProvider`].
    ///
    /// Fails closed if `config.redirect_policy != RedirectPolicy::DenyAll`, `base_url` is
    /// invalid or contains userinfo, `dimensions` is out of bounds, or `extra_headers`
    /// attempts to smuggle forbidden headers.
    pub fn new(
        config: OpenAiEmbeddingConfig,
        broker: Arc<ScopedHttpCredentialBroker>,
    ) -> Result<Self, MnemopiError> {
        if config.redirect_policy != RedirectPolicy::DenyAll {
            return Err(MnemopiError::InvalidArgument(
                "OpenAiCompatibleEmbeddingProvider requires RedirectPolicy::DenyAll (RFC-0001 R19)"
                    .to_owned(),
            ));
        }
        let model = config.model.trim().to_owned();
        if model.is_empty()
            || model.len() > MAX_MODEL_NAME_BYTES
            || model.chars().any(char::is_control)
        {
            return Err(MnemopiError::InvalidArgument(format!(
                "embedding model name must be non-empty, <= {MAX_MODEL_NAME_BYTES} bytes, and contain no control characters"
            )));
        }
        if config.dimensions == 0 || config.dimensions > MAX_EMBEDDING_DIMENSIONS {
            return Err(MnemopiError::InvalidArgument(format!(
                "embedding dimensions {} out of range 1..={MAX_EMBEDDING_DIMENSIONS}",
                config.dimensions
            )));
        }
        if config.extra_headers.len() > MAX_EXTRA_HEADERS {
            return Err(MnemopiError::InvalidArgument(format!(
                "extra_headers count {} exceeds maximum {MAX_EXTRA_HEADERS}",
                config.extra_headers.len()
            )));
        }
        let credential_header_lower = config
            .credential_header
            .as_deref()
            .unwrap_or("authorization")
            .to_ascii_lowercase();
        for (name, value) in &config.extra_headers {
            let lowered = name.trim().to_ascii_lowercase();
            if lowered.is_empty()
                || lowered == credential_header_lower
                || FORBIDDEN_EXTRA_HEADERS.contains(&lowered.as_str())
                || name.chars().any(char::is_control)
                || value.chars().any(char::is_control)
            {
                return Err(MnemopiError::InvalidArgument(format!(
                    "forbidden or invalid extra header `{name}`"
                )));
            }
        }

        let endpoint_url = resolve_embeddings_endpoint(&config.base_url)?;
        let mut normalized_config = config;
        normalized_config.model = model;
        if normalized_config.secret_handle.is_some()
            && normalized_config.credential_header.is_none()
            && normalized_config.credential_prefix.is_none()
        {
            normalized_config.credential_header = Some("authorization".to_owned());
            normalized_config.credential_prefix = Some("Bearer ".to_owned());
        }
        normalized_config.batch_size = normalized_config
            .batch_size
            .clamp(1, MAX_EMBEDDING_BATCH_SIZE);
        normalized_config.timeout_ms = normalized_config
            .timeout_ms
            .clamp(MIN_EMBEDDING_TIMEOUT_MS, MAX_EMBEDDING_TIMEOUT_MS);
        normalized_config.max_input_bytes = normalized_config
            .max_input_bytes
            .clamp(256, MAX_EMBEDDING_INPUT_BYTES);

        let provider_id = format!("openai-compat:{}", normalized_config.model);
        Ok(Self {
            config: normalized_config,
            endpoint_url,
            provider_id,
            broker,
            clock: Arc::new(SystemClock),
            pinned_epochs: None,
        })
    }

    /// Override the [`Clock`] used by pre-delta retry classification and `Retry-After` parsing.
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Pin explicit fencing [`LiveEpochs`] onto every brokered HTTP request so advancing the
    /// broker's [`oms_security_runtime::LiveEpochFence`] immediately fences stale requests.
    pub const fn with_epochs(mut self, epochs: LiveEpochs) -> Self {
        self.pinned_epochs = Some(epochs);
        self
    }

    /// Resolved `/v1/embeddings` endpoint URL.
    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }

    /// Immutable reference to the normalized configuration.
    pub const fn config(&self) -> &OpenAiEmbeddingConfig {
        &self.config
    }

    async fn embed_chunk(
        &self,
        chunk: &[String],
        cancel: &CancelSignal,
    ) -> Result<Vec<Vec<f32>>, MnemopiError> {
        let payload = OpenAiEmbeddingRequest {
            model: &self.config.model,
            input: chunk,
            encoding_format: "float",
            dimensions: self
                .config
                .send_dimensions_param
                .then_some(self.config.dimensions),
        };
        let body = serde_json::to_vec(&payload)?;

        let mut base_headers = BTreeMap::new();
        base_headers.insert("content-type".to_owned(), "application/json".to_owned());
        base_headers.insert("accept".to_owned(), "application/json".to_owned());
        for (key, value) in &self.config.extra_headers {
            base_headers.insert(key.to_ascii_lowercase(), value.clone());
        }

        let expected_count = chunk.len();
        let expected_dim = self.config.dimensions;
        let policy = self.config.retry_policy;

        let result = execute_pre_delta_with_retry(
            &policy,
            cancel,
            self.clock.as_ref(),
            |delay: Duration| async move {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
            },
            |_attempt_number| {
                let req_body = body.clone();
                let req_headers = base_headers.clone();
                let broker = Arc::clone(&self.broker);
                let clock = Arc::clone(&self.clock);
                let endpoint_url = self.endpoint_url.clone();
                let secret_handle = self.config.secret_handle.clone();
                let credential_header = self.config.credential_header.clone();
                let credential_prefix = self.config.credential_prefix.clone();
                let credential_scope = self.config.credential_scope.clone();
                let timeout_ms = self.config.timeout_ms;
                let pinned_epochs = self.pinned_epochs;
                let cancel_attempt = cancel.clone();

                async move {
                    let epochs = pinned_epochs.unwrap_or_else(|| broker.epochs().current());
                    let request = HttpBrokerRequest {
                        method: "POST".to_owned(),
                        url: endpoint_url,
                        headers: req_headers,
                        body: req_body,
                        secret_handle,
                        credential_header,
                        credential_prefix,
                        credential_scope,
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
                            "embedding request cancelled".to_owned(),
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
                                "embedding HTTP broker error: {scrubbed}"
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
                            match parse_openai_embeddings_response_with_broker(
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
                            let excerpt =
                                scrub_error_message(&broker.scrubbed_error_excerpt(
                                    &response,
                                    MAX_ERROR_BODY_EXCERPT_BYTES,
                                ));
                            PreDeltaAttemptOutcome::RetryableError {
                                error: MnemopiError::Internal(format!(
                                    "embedding endpoint transient HTTP {status}: {excerpt}"
                                )),
                                emitted_any_delta: false,
                                retry_after,
                            }
                        }
                        RetryableHttpOutcome::NonRetryable { status } => {
                            let excerpt =
                                scrub_error_message(&broker.scrubbed_error_excerpt(
                                    &response,
                                    MAX_ERROR_BODY_EXCERPT_BYTES,
                                ));
                            PreDeltaAttemptOutcome::FatalError(MnemopiError::Internal(format!(
                                "embedding endpoint HTTP {status}: {excerpt}"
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
                "embedding request cancelled".to_owned(),
            )),
            Err(PreDeltaRetryError::Attempt(error)) => Err(error),
        }
    }
}

#[async_trait]
impl EmbeddingProvider for OpenAiCompatibleEmbeddingProvider {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }

    fn dimensions(&self) -> usize {
        self.config.dimensions
    }

    fn model_id(&self) -> &str {
        &self.config.model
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
        let mut all_vectors = Vec::with_capacity(texts.len());
        for raw_chunk in texts.chunks(self.config.batch_size) {
            if cancel.is_cancelled() {
                return Err(MnemopiError::Internal(
                    "embedding batch cancelled".to_owned(),
                ));
            }
            let clipped: Vec<String> = raw_chunk
                .iter()
                .map(|text| clip_embedding_input(text, self.config.max_input_bytes))
                .collect();
            let chunk_vectors = self.embed_chunk(&clipped, cancel).await?;
            all_vectors.extend(chunk_vectors);
        }
        Ok(all_vectors)
    }
}

/// Scrub any credential literals (via `broker`) and credential patterns / excess length
/// (via `scrub_error_message`) from an embedding diagnostic error (`CS-55`, `RFC-0001 R19`).
pub(super) fn scrub_broker_error(
    broker: &ScopedHttpCredentialBroker,
    error: MnemopiError,
) -> MnemopiError {
    let raw = match error {
        MnemopiError::Internal(message) => message,
        other => other.to_string(),
    };
    MnemopiError::Internal(scrub_error_message(&broker.scrub_diagnostic(&raw)))
}

/// Parse an OpenAI-compatible `/v1/embeddings` JSON response body, verifying exact batch length,
/// unique `0..expected_count` indices, finite components, and exact vector dimensionality.
///
/// Parse errors are scrubbed through `broker` (when provided) and [`scrub_error_message`] so
/// unexpected upstream JSON string literals can never echo credentials (`CS-55`, `RFC-0001 R19`).
pub(super) fn parse_openai_embeddings_response_with_broker(
    body: &[u8],
    expected_count: usize,
    expected_dim: usize,
    broker: Option<&ScopedHttpCredentialBroker>,
) -> Result<Vec<Vec<f32>>, MnemopiError> {
    let parsed: OpenAiEmbeddingResponse = serde_json::from_slice(body).map_err(|error| {
        let raw = format!("invalid embedding JSON response: {error}");
        let broker_scrubbed = match broker {
            Some(cred_broker) => cred_broker.scrub_diagnostic(&raw),
            None => raw,
        };
        MnemopiError::Internal(scrub_error_message(&broker_scrubbed))
    })?;
    if parsed.data.len() != expected_count {
        return Err(MnemopiError::Internal(format!(
            "embedding response count mismatch: expected {expected_count}, got {}",
            parsed.data.len()
        )));
    }
    let mut ordered: Vec<Option<Vec<f32>>> = vec![None; expected_count];
    for row in parsed.data {
        let slot = ordered.get_mut(row.index).ok_or_else(|| {
            MnemopiError::Internal(format!(
                "embedding response index {} out of range 0..{expected_count}",
                row.index
            ))
        })?;
        if slot.is_some() {
            return Err(MnemopiError::Internal(format!(
                "duplicate embedding response index {}",
                row.index
            )));
        }
        let normalized = validate_and_normalize_embedding(&row.embedding, expected_dim)?;
        *slot = Some(normalized);
    }

    let mut vectors = Vec::with_capacity(expected_count);
    for (idx, maybe_vec) in ordered.into_iter().enumerate() {
        let vec = maybe_vec.ok_or_else(|| {
            MnemopiError::Internal(format!("missing embedding response index {idx}"))
        })?;
        vectors.push(vec);
    }
    Ok(vectors)
}

#[cfg(test)]
fn parse_openai_embeddings_response(
    body: &[u8],
    expected_count: usize,
    expected_dim: usize,
) -> Result<Vec<Vec<f32>>, MnemopiError> {
    parse_openai_embeddings_response_with_broker(body, expected_count, expected_dim, None)
}

fn map_sdk_error(error: SdkError) -> MnemopiError {
    match error {
        SdkError::InvalidArgument(msg) => MnemopiError::InvalidArgument(msg),
        SdkError::NotFound(msg) => MnemopiError::NotFound(msg),
        SdkError::MemoryDeleted(msg) => MnemopiError::MemoryDeleted(msg),
        other => MnemopiError::Internal(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_embeddings_endpoint_normalizes_paths_and_rejects_userinfo() {
        assert_eq!(
            resolve_embeddings_endpoint("https://api.openai.com").unwrap(),
            "https://api.openai.com/v1/embeddings"
        );
        assert_eq!(
            resolve_embeddings_endpoint("https://api.openai.com/v1/").unwrap(),
            "https://api.openai.com/v1/embeddings"
        );
        assert_eq!(
            resolve_embeddings_endpoint("https://api.openai.com/v1/embeddings").unwrap(),
            "https://api.openai.com/v1/embeddings"
        );
        assert_eq!(
            resolve_embeddings_endpoint("http://127.0.0.1:8080/api/v1").unwrap(),
            "http://127.0.0.1:8080/api/v1/embeddings"
        );
        assert!(resolve_embeddings_endpoint("https://user:secret@api.openai.com/v1").is_err());
        assert!(resolve_embeddings_endpoint("file:///tmp/embed").is_err());
        assert!(resolve_embeddings_endpoint("https://api.openai.com/v1?key=abc").is_err());
    }

    #[test]
    fn parse_openai_response_reorders_by_index_and_normalizes() {
        let body = br#"{
            "data": [
                {"index": 1, "embedding": [0.0, 3.0, 4.0]},
                {"index": 0, "embedding": [5.0, 0.0, 0.0]}
            ]
        }"#;
        let vectors = parse_openai_embeddings_response(body, 2, 3).unwrap();
        assert_eq!(vectors.len(), 2);
        assert!((vectors[0][0] - 1.0).abs() < 1e-5);
        assert!((vectors[1][1] - 0.6).abs() < 1e-5);
        assert!((vectors[1][2] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn parse_openai_response_rejects_duplicate_or_missing_indices() {
        let dup_body = br#"{
            "data": [
                {"index": 0, "embedding": [1.0, 0.0]},
                {"index": 0, "embedding": [0.0, 1.0]}
            ]
        }"#;
        assert!(parse_openai_embeddings_response(dup_body, 2, 2).is_err());
    }
}
