//! Local hash-ngram embeddings, vector math, embedding fingerprints, and vector encoding.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::text::tokenize_words;

/// Default dimension for deterministic local hash-ngram embeddings.
pub const DEFAULT_EMBEDDING_DIM: usize = 128;

/// Stable provider identifier for the deterministic hash-ngram embedding fallback.
pub const HASH_NGRAM_PROVIDER_ID: &str = "hash-ngram:v1";

/// Deterministic identity of an embedding provider, model, and vector dimensionality.
///
/// Persisted in SQLite (`embedding_metadata` and `episodic_memory`) so switching embedding
/// providers, models, or vector dimensions cleanly detects stale vectors and triggers
/// re-indexing (`rebuild_embeddings`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EmbeddingFingerprint {
    pub provider_id: String,
    pub model_id: String,
    pub dimensions: usize,
    pub fingerprint_sha256: String,
}

impl EmbeddingFingerprint {
    /// Construct an [`EmbeddingFingerprint`] with a platform-independent SHA-256 digest over
    /// `(provider_id, model_id, dimensions)`.
    pub fn new(
        provider_id: impl Into<String>,
        model_id: impl Into<String>,
        dimensions: usize,
    ) -> Self {
        let provider_id = provider_id.into();
        let model_id = model_id.into();
        let dim_u64 = u64::try_from(dimensions).unwrap_or(u64::MAX);
        let mut hasher = Sha256::new();
        hasher.update(provider_id.as_bytes());
        hasher.update(b"\x00");
        hasher.update(model_id.as_bytes());
        hasher.update(b"\x00");
        hasher.update(dim_u64.to_le_bytes());
        let fingerprint_sha256 = hex::encode(hasher.finalize());
        Self {
            provider_id,
            model_id,
            dimensions,
            fingerprint_sha256,
        }
    }

    /// Fingerprint for the built-in deterministic hash-ngram embedder at `dimensions`.
    pub fn hash_ngram(dimensions: usize) -> Self {
        Self::new(
            HASH_NGRAM_PROVIDER_ID,
            format!("hash-ngram-{dimensions}"),
            dimensions,
        )
    }

    /// Fingerprint for caller-supplied external vectors without a named provider.
    pub fn external(dimensions: usize) -> Self {
        Self::new("external", format!("external-{dimensions}"), dimensions)
    }
}

/// Deterministic local hash-ngram embedder fallback (feature hashing via SHA-256).
///
/// Produces an L2-normalized dense `Vec<f32>` of length `dim` using word unigrams,
/// word bigrams, and character 3-grams, falling back to a raw-byte projection for
/// non-whitespace inputs without alphanumeric word tokens (such as emoji, symbols,
/// or punctuation) and a deterministic unit-basis vector if signed bucket collisions
/// cancel every coordinate to `0.0`. Empty or whitespace-only inputs return a zero
/// vector of length `dim`. Identical inputs always yield identical vectors across
/// runs and platforms.
pub fn hash_ngram_embed(text: &str, dim: usize) -> Vec<f32> {
    if dim == 0 {
        return Vec::new();
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return vec![0.0_f32; dim];
    }

    let mut vec = vec![0.0_f32; dim];
    let project = |vec: &mut [f32], prefix: &[u8], feature: &[u8], weight: f32| {
        let mut hasher = Sha256::new();
        hasher.update(prefix);
        hasher.update(feature);
        let [d0, d1, d2, d3, first_sign, d5, d6, d7, d8, second_sign, ..] =
            <[u8; 32]>::from(hasher.finalize());
        // Two independent signed projections reduce hash collisions cleanly.
        let idx1 = u32::from_le_bytes([d0, d1, d2, d3]) as usize % dim;
        let sign1 = if (first_sign & 1) == 0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        if let Some(slot) = vec.get_mut(idx1) {
            *slot += sign1 * weight;
        }

        let idx2 = u32::from_le_bytes([d5, d6, d7, d8]) as usize % dim;
        let sign2 = if (second_sign & 1) == 0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        if let Some(slot) = vec.get_mut(idx2) {
            *slot += sign2 * (weight * 0.5);
        }
    };

    let tokens = tokenize_words(text);
    if tokens.is_empty() {
        project(&mut vec, b"raw:", trimmed.as_bytes(), 1.0);
    } else {
        for (i, tok) in tokens.iter().enumerate() {
            project(&mut vec, b"w1:", tok.as_bytes(), 2.0);
            if let Some(next) = tokens.get(i + 1) {
                let bigram = format!("{tok} {next}");
                project(&mut vec, b"w2:", bigram.as_bytes(), 1.5);
            }
            let chars: Vec<char> = tok.chars().collect();
            if chars.len() >= 3 {
                for win in chars.windows(3) {
                    let tri: String = win.iter().collect();
                    project(&mut vec, b"c3:", tri.as_bytes(), 0.75);
                }
            }
        }
    }

    normalize_vector(&vec).unwrap_or_else(|| deterministic_unit_vector(trimmed, dim))
}

/// Deterministic non-zero unit-basis fallback vector of length `dim` derived from
/// `SHA-256(b"unit:" || trimmed.as_bytes())`. Guarantees L2 norm `1.0` whenever `dim > 0`,
/// even if signed feature-hashing bucket collisions cancel every coordinate to `0.0`.
pub(crate) fn deterministic_unit_vector(trimmed: &str, dim: usize) -> Vec<f32> {
    if dim == 0 {
        return Vec::new();
    }
    let mut unit = vec![0.0_f32; dim];
    let mut hasher = Sha256::new();
    hasher.update(b"unit:");
    hasher.update(trimmed.as_bytes());
    let [d0, d1, d2, d3, sign_byte, ..] = <[u8; 32]>::from(hasher.finalize());
    let idx = (u32::from_le_bytes([d0, d1, d2, d3]) as usize) % dim;
    let sign = if (sign_byte & 1) == 0 {
        1.0_f32
    } else {
        -1.0_f32
    };
    if let Some(slot) = unit.get_mut(idx) {
        *slot = sign;
    }
    unit
}

/// L2-normalize an `f32` embedding vector. Returns `None` if empty, non-finite, or zero norm.
#[expect(
    clippy::cast_possible_truncation,
    reason = "normalized components lie in [-1, 1]; rounding to f32 is intended"
)]
pub fn normalize_vector(input: &[f32]) -> Option<Vec<f32>> {
    if input.is_empty() {
        return None;
    }
    let mut norm_sq = 0.0_f64;
    for &value in input {
        if !value.is_finite() {
            return None;
        }
        let vf = f64::from(value);
        norm_sq += vf * vf;
    }
    if norm_sq <= 0.0 {
        return None;
    }
    let norm = norm_sq.sqrt();
    Some(
        input
            .iter()
            .map(|&value| (f64::from(value) / norm) as f32)
            .collect(),
    )
}

/// Compute cosine similarity between two `f32` vectors.
pub fn cosine_similarity(lhs: &[f32], rhs: &[f32]) -> Option<f64> {
    if lhs.is_empty() || lhs.len() != rhs.len() {
        return None;
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in lhs.iter().zip(rhs.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    if norm_a <= 0.0 || norm_b <= 0.0 {
        return None;
    }
    Some((dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(-1.0, 1.0))
}

/// Serialize an `f32` slice into little-endian bytes for SQLite BLOB storage.
pub fn encode_f32_blob(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for &value in vec {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// Deserialize a little-endian `f32` BLOB back into `Vec<f32>`.
pub fn decode_f32_blob(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Pack the sign bits (`v >= 0.0` -> `1`, else `0`) of an embedding into a binary vector.
pub fn encode_binary_sign_vector(vec: &[f32]) -> Vec<u8> {
    let byte_len = vec.len().div_ceil(8);
    let mut packed = vec![0_u8; byte_len];
    for (byte, chunk) in packed.iter_mut().zip(vec.chunks(8)) {
        for (bit, &value) in chunk.iter().enumerate() {
            if value >= 0.0 {
                *byte |= 1_u8 << bit;
            }
        }
    }
    packed
}

/// Normalized Hamming similarity in `[0.0, 1.0]` between two packed binary sign vectors.
#[expect(
    clippy::cast_precision_loss,
    reason = "embedding bit counts stay far below 2^53"
)]
pub fn binary_hamming_similarity(lhs: &[u8], rhs: &[u8], bits: usize) -> Option<f64> {
    if bits == 0 || lhs.len() != rhs.len() {
        return None;
    }
    let mut diff_bits: u32 = 0;
    for (&x, &y) in lhs.iter().zip(rhs.iter()) {
        diff_bits += (x ^ y).count_ones();
    }
    let capped = (diff_bits as usize).min(bits);
    Some(1.0 - (capped as f64) / (bits as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn l2_norm(vec: &[f32]) -> f64 {
        vec.iter()
            .map(|&value| f64::from(value) * f64::from(value))
            .sum::<f64>()
            .sqrt()
    }

    fn raw_single_dim_projection_sum(text: &str) -> f32 {
        let project_scalar = |prefix: &[u8], feature: &[u8], weight: f32| -> f32 {
            let mut hasher = Sha256::new();
            hasher.update(prefix);
            hasher.update(feature);
            let [_, _, _, _, first_sign, _, _, _, _, second_sign, ..] =
                <[u8; 32]>::from(hasher.finalize());
            let sign1 = if (first_sign & 1) == 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            let sign2 = if (second_sign & 1) == 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            sign1 * weight + sign2 * (weight * 0.5)
        };

        let mut total = 0.0_f32;
        let tokens = tokenize_words(text);
        if tokens.is_empty() {
            total += project_scalar(b"raw:", text.trim().as_bytes(), 1.0);
        } else {
            for (idx, tok) in tokens.iter().enumerate() {
                total += project_scalar(b"w1:", tok.as_bytes(), 2.0);
                if let Some(next) = tokens.get(idx + 1) {
                    let bigram = format!("{tok} {next}");
                    total += project_scalar(b"w2:", bigram.as_bytes(), 1.5);
                }
                let chars: Vec<char> = tok.chars().collect();
                if chars.len() >= 3 {
                    for win in chars.windows(3) {
                        let tri: String = win.iter().collect();
                        total += project_scalar(b"c3:", tri.as_bytes(), 0.75);
                    }
                }
            }
        }
        total
    }

    #[test]
    fn hash_ngram_embed_produces_unit_vectors_for_symbol_and_emoji_inputs() {
        let samples = ["👍", "...", "???", ":)", "{}", "🎉🔥", "!@#$%^&*()"];
        for sample in samples {
            let vec = hash_ngram_embed(sample, DEFAULT_EMBEDDING_DIM);
            assert_eq!(vec.len(), DEFAULT_EMBEDDING_DIM);
            assert!(vec.iter().all(|value| value.is_finite()));
            let norm = l2_norm(&vec);
            assert!(
                (norm - 1.0).abs() < 1e-5,
                "expected unit L2 norm for `{sample}`, got {norm}"
            );
            assert_eq!(
                vec,
                hash_ngram_embed(sample, DEFAULT_EMBEDDING_DIM),
                "embedding must be deterministic for `{sample}`"
            );
        }

        assert_eq!(
            hash_ngram_embed("👍", DEFAULT_EMBEDDING_DIM),
            hash_ngram_embed("  👍\n\t ", DEFAULT_EMBEDDING_DIM),
            "surrounding whitespace must not alter symbol fallback embedding"
        );
        assert_ne!(
            hash_ngram_embed("👍", DEFAULT_EMBEDDING_DIM),
            hash_ngram_embed("...", DEFAULT_EMBEDDING_DIM),
            "distinct symbol inputs should produce distinct fallback vectors"
        );

        assert_eq!(
            hash_ngram_embed("", DEFAULT_EMBEDDING_DIM),
            vec![0.0_f32; DEFAULT_EMBEDDING_DIM]
        );
        assert_eq!(
            hash_ngram_embed("   \n\t  ", DEFAULT_EMBEDDING_DIM),
            vec![0.0_f32; DEFAULT_EMBEDDING_DIM]
        );
        assert_eq!(hash_ngram_embed("👍", 0), Vec::<f32>::new());
    }

    #[test]
    fn hash_ngram_embed_recovers_with_unit_vector_when_signed_buckets_cancel_to_zero() {
        let letters = [
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
        ];
        let mut cancelled_sample = None;
        'search: for first in letters {
            for second in letters {
                for third in letters {
                    let candidate = format!("{first} {second} {third}");
                    if raw_single_dim_projection_sum(&candidate) == 0.0_f32 {
                        cancelled_sample = Some(candidate);
                        break 'search;
                    }
                }
            }
        }
        let sample = cancelled_sample.expect("must find a real cancelling single-dim sample");
        let embedded = hash_ngram_embed(&sample, 1);
        assert_eq!(embedded.len(), 1);
        assert_eq!(
            embedded,
            deterministic_unit_vector(sample.trim(), 1),
            "cancelled projection must fall back to deterministic unit-basis vector"
        );
        assert!(
            (l2_norm(&embedded) - 1.0).abs() < 1e-6,
            "fallback vector must have exact unit L2 norm"
        );
        assert_eq!(deterministic_unit_vector(&sample, 0), Vec::<f32>::new());
    }
}
