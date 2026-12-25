//! Pluggable dense neural embedding providers, local offline/daemon dense projectors,
//! and cosine-similarity + FTS5 BM25 hybrid reranking (`[P1-05]`).

mod hybrid;
mod local;
mod openai;

use std::{
    future::{Future, poll_fn},
    pin::pin,
    task::Poll,
};

use async_trait::async_trait;
use oms_sdk::CancelSignal;

pub use self::{
    hybrid::{
        DEFAULT_HYBRID_DENSE_WEIGHT, DEFAULT_HYBRID_LEXICAL_WEIGHT, HybridRecallHit,
        HybridRerankConfig, HybridScoreInput, HybridScoredItem, hybrid_dense_lexical_recall,
        hybrid_rerank_scores, normalize_fts5_bm25,
    },
    local::{
        DEFAULT_LOCAL_DENSE_DIM, LocalDaemonEmbeddingConfig, LocalDaemonEmbeddingRunner,
        LocalDenseEmbeddingProvider, LocalEmbeddingRunner, MAX_CORPUS_FIT_DOCS,
        MAX_IDF_VOCAB_TERMS, MIN_LOCAL_DENSE_DIM, TfIdfDenseProjector,
    },
    openai::{
        OpenAiCompatibleEmbeddingProvider, OpenAiEmbeddingConfig, register_embedding_secret,
        resolve_embeddings_endpoint,
    },
};
pub use crate::db::{DEFAULT_EMBEDDING_DIM, EmbeddingFingerprint, HASH_NGRAM_PROVIDER_ID};
use crate::db::{MnemopiError, hash_ngram_embed, normalize_vector};

/// Hard upper bound on embedding vector dimensionality accepted by providers (`CS-37`).
pub const MAX_EMBEDDING_DIMENSIONS: usize = 8_192;

/// Default maximum number of inputs sent in one embedding batch request (`CS-37`).
pub const DEFAULT_EMBEDDING_BATCH_SIZE: usize = 32;

/// Hard upper bound on inputs per embedding batch request (`CS-37`).
pub const MAX_EMBEDDING_BATCH_SIZE: usize = 128;

/// Hard upper bound on per-input UTF-8 byte length sent to an embedder (`CS-37`).
pub const MAX_EMBEDDING_INPUT_BYTES: usize = 16 * 1024;

/// Default request timeout for remote or daemon embedding requests (30 seconds).
pub const DEFAULT_EMBEDDING_TIMEOUT_MS: u64 = 30_000;

/// Minimum configurable request timeout for embedding requests (100 milliseconds).
pub const MIN_EMBEDDING_TIMEOUT_MS: u64 = 100;

/// Maximum configurable request timeout for embedding requests (120 seconds, `CS-37`).
pub const MAX_EMBEDDING_TIMEOUT_MS: u64 = 120_000;

/// Pluggable async embedding backend producing L2-normalized dense `f32` vectors.
///
/// Implementations include:
/// - [`HashNgramEmbeddingProvider`]: deterministic zero-dependency hash-ngram fallback
/// - [`LocalDenseEmbeddingProvider`]: offline TF-IDF dense projector, loopback local daemon,
///   or custom local/ONNX [`LocalEmbeddingRunner`]
/// - [`OpenAiCompatibleEmbeddingProvider`]: remote `/v1/embeddings` client routed through
///   [`oms_security_runtime::ScopedHttpCredentialBroker`] with `RedirectPolicy::DenyAll`
#[async_trait]
pub trait EmbeddingProvider: Send + Sync + std::fmt::Debug {
    /// Stable provider identifier (e.g. `"hash-ngram:v1"`, `"local-dense:tfidf-proj-v1"`,
    /// `"openai-compat:text-embedding-3-small"`).
    fn provider_id(&self) -> &str;

    /// Embedding vector dimensionality produced by this provider.
    fn dimensions(&self) -> usize;

    /// Model identifier produced by this provider (defaults to [`Self::provider_id`]).
    fn model_id(&self) -> &str {
        self.provider_id()
    }

    /// Deterministic fingerprint persisted in SQLite so provider/model/dimension changes
    /// cleanly detect stale vectors and trigger re-indexing.
    fn fingerprint(&self) -> EmbeddingFingerprint {
        EmbeddingFingerprint::new(self.provider_id(), self.model_id(), self.dimensions())
    }

    /// Embed a batch of input strings in order, returning one vector of length
    /// [`Self::dimensions`] per input.
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MnemopiError>;

    /// Cancellable variant of [`Self::embed_batch`].
    async fn embed_batch_cancellable(
        &self,
        texts: &[String],
        cancel: &CancelSignal,
    ) -> Result<Vec<Vec<f32>>, MnemopiError> {
        if cancel.is_cancelled() {
            return Err(MnemopiError::Internal(
                "embedding request cancelled before execution".to_owned(),
            ));
        }
        self.embed_batch(texts).await
    }

    /// Convenience helper to embed a single input string.
    async fn embed_one(&self, text: &str) -> Result<Vec<f32>, MnemopiError> {
        let mut vectors = self.embed_batch(&[text.to_owned()]).await?;
        vectors.pop().ok_or_else(|| {
            MnemopiError::Internal(
                "embedding provider returned empty batch for single input".to_owned(),
            )
        })
    }
}

/// Deterministic zero-dependency hash-ngram fallback implementing [`EmbeddingProvider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashNgramEmbeddingProvider {
    dimensions: usize,
    model_id: String,
}

impl Default for HashNgramEmbeddingProvider {
    fn default() -> Self {
        Self {
            dimensions: DEFAULT_EMBEDDING_DIM,
            model_id: format!("hash-ngram-{DEFAULT_EMBEDDING_DIM}"),
        }
    }
}

impl HashNgramEmbeddingProvider {
    /// Construct a deterministic hash-ngram provider with explicit `dimensions`
    /// (`1..=MAX_EMBEDDING_DIMENSIONS`).
    pub fn new(dimensions: usize) -> Result<Self, MnemopiError> {
        if dimensions == 0 || dimensions > MAX_EMBEDDING_DIMENSIONS {
            return Err(MnemopiError::InvalidArgument(format!(
                "embedding dimensions {dimensions} out of range 1..={MAX_EMBEDDING_DIMENSIONS}"
            )));
        }
        Ok(Self {
            dimensions,
            model_id: format!("hash-ngram-{dimensions}"),
        })
    }
}

#[async_trait]
impl EmbeddingProvider for HashNgramEmbeddingProvider {
    fn provider_id(&self) -> &str {
        HASH_NGRAM_PROVIDER_ID
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, MnemopiError> {
        Ok(texts
            .iter()
            .map(|text| hash_ngram_embed(text, self.dimensions))
            .collect())
    }
}

/// Clip `text` cleanly to at most `max_bytes` UTF-8 bytes using a head + tail window so both
/// opening context and trailing conclusions remain visible to the embedding model.
pub fn clip_embedding_input(text: &str, max_bytes: usize) -> String {
    const SEPARATOR: &str = "\n...\n";
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    if max_bytes <= SEPARATOR.len().saturating_add(2) {
        let cut = text.floor_char_boundary(max_bytes);
        return text.get(..cut).unwrap_or_default().to_owned();
    }
    let available = max_bytes.saturating_sub(SEPARATOR.len());
    let head_budget = available / 2;
    let tail_budget = available.saturating_sub(head_budget);
    let head_end = text.floor_char_boundary(head_budget);
    let tail_raw_start = text.len().saturating_sub(tail_budget);
    let tail_start = text.ceil_char_boundary(tail_raw_start);
    let head = text.get(..head_end).unwrap_or_default();
    let tail = text.get(tail_start..).unwrap_or_default();
    format!("{head}{SEPARATOR}{tail}")
}

/// Validate that `vector` has exact length `expected_dim`, contains only finite `f32` values,
/// has positive L2 norm, and return its L2-normalized form (fail closed, `CS-34`).
pub fn validate_and_normalize_embedding(
    vector: &[f32],
    expected_dim: usize,
) -> Result<Vec<f32>, MnemopiError> {
    if expected_dim == 0 || expected_dim > MAX_EMBEDDING_DIMENSIONS {
        return Err(MnemopiError::InvalidArgument(format!(
            "expected embedding dimension {expected_dim} out of range 1..={MAX_EMBEDDING_DIMENSIONS}"
        )));
    }
    if vector.len() != expected_dim {
        return Err(MnemopiError::Internal(format!(
            "embedding dimension mismatch: expected {expected_dim}, got {}",
            vector.len()
        )));
    }
    normalize_vector(vector).ok_or_else(|| {
        MnemopiError::Internal(
            "embedding provider returned non-finite or zero-norm vector".to_owned(),
        )
    })
}

/// Race an async operation against cooperative cancellation, dropping `fut` immediately
/// when `cancel` fires instead of waiting for network or daemon timeouts.
pub(super) async fn race_with_cancel<T>(
    fut: impl Future<Output = T>,
    cancel: &CancelSignal,
) -> Option<T> {
    if cancel.is_cancelled() {
        return None;
    }
    let mut cancel_wait = cancel.clone();
    let mut fut_pin = pin!(fut);
    let mut cancel_pin = pin!(cancel_wait.cancelled());
    poll_fn(|task_ctx| {
        if cancel_pin.as_mut().poll(task_ctx).is_ready() {
            return Poll::Ready(None);
        }
        if let Poll::Ready(output) = fut_pin.as_mut().poll(task_ctx) {
            return Poll::Ready(Some(output));
        }
        Poll::Pending
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_embedding_input_preserves_utf8_boundaries_and_head_tail() {
        let short = "hello world";
        assert_eq!(clip_embedding_input(short, 64), short);

        let long = format!("{}MIDDLE{}", "α".repeat(40), "Ω".repeat(40));
        let clipped = clip_embedding_input(&long, 48);
        assert!(clipped.len() <= 48, "clipped len {} > 48", clipped.len());
        assert!(clipped.starts_with('α'));
        assert!(clipped.ends_with('Ω'));
        assert!(clipped.contains("\n...\n"));
    }

    #[test]
    fn validate_and_normalize_embedding_rejects_wrong_dim_nan_and_zero_norm() {
        assert!(validate_and_normalize_embedding(&[1.0, 2.0], 3).is_err());
        assert!(validate_and_normalize_embedding(&[f32::NAN, 1.0], 2).is_err());
        assert!(validate_and_normalize_embedding(&[f32::INFINITY, 1.0], 2).is_err());
        assert!(validate_and_normalize_embedding(&[0.0, 0.0], 2).is_err());

        let normalized = validate_and_normalize_embedding(&[3.0, 4.0], 2).unwrap();
        assert!((normalized[0] - 0.6).abs() < 1e-5);
        assert!((normalized[1] - 0.8).abs() < 1e-5);
    }
}
