//! SQLite WAL + FTS5 storage layer, vector encoding, deterministic local hash-ngram
//! embedder, and hard scope deletion for `oms-memory-mnemopi`.

use std::{
    path::Path,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::{SystemTime, UNIX_EPOCH},
};

use oms_contracts::{
    BlobRef, CanonicalMessage, ContentBlock, ContentDigest, ContractError, ExecutionContextScope,
    IdempotencyKey, PromptRegion, RetentionRecord, SessionId, ToolOutcome,
};
use oms_sdk::SdkError;
use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Default dimension for deterministic local hash-ngram embeddings.
pub const DEFAULT_EMBEDDING_DIM: usize = 128;

/// Error type for `oms-memory-mnemopi` operations.
#[derive(Debug, Error)]
pub enum MnemopiError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("contract error: {0}")]
    Contract(#[from] ContractError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("internal error: {0}")]
    Internal(String),
}

impl From<MnemopiError> for SdkError {
    fn from(err: MnemopiError) -> Self {
        match err {
            MnemopiError::InvalidArgument(msg) => Self::InvalidArgument(msg),
            MnemopiError::NotFound(msg) => Self::NotFound(msg),
            MnemopiError::Contract(contract) => Self::Contract(contract),
            other => Self::Internal(other.to_string()),
        }
    }
}

/// A recent session item awaiting consolidation into episodic memory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkingMemoryItem {
    pub id: String,
    pub scope_key: String,
    pub session_id: String,
    pub content: String,
    pub importance: f64,
    pub created_at_ms: u64,
    pub consolidated: bool,
    pub placement: PromptRegion,
    pub metadata: serde_json::Value,
    pub embedding: Vec<f32>,
}

/// A promoted episodic memory item indexed in FTS5 and vector storage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Episode {
    pub id: String,
    pub scope_key: String,
    pub content: String,
    pub tier: String,
    pub importance: f64,
    pub created_at_ms: u64,
    pub last_accessed_ms: u64,
    pub access_count: u64,
    pub embedding: Vec<f32>,
    pub binary_vec: Vec<u8>,
    pub forgotten: bool,
    pub invalidated: bool,
    pub placement: PromptRegion,
    pub content_digest: ContentDigest,
    pub blob_ref: BlobRef,
    pub metadata: serde_json::Value,
}

/// Structured fact extracted from or attached to an episode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactRecord {
    pub id: i64,
    pub scope_key: String,
    pub episode_id: String,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub confidence: f64,
    pub created_at_ms: u64,
}

/// Entity-relation-entity triple enabling 2-hop graph traversal in recall.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TripleRecord {
    pub id: i64,
    pub scope_key: String,
    pub episode_id: String,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub weight: f64,
    pub created_at_ms: u64,
}

/// Row counts across all memory tables for a specific scope.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeTableCounts {
    pub working_memory: usize,
    pub episodic_memory: usize,
    pub fts_episodes: usize,
    pub facts: usize,
    pub triples: usize,
    pub belief_ledger: usize,
    pub reward_ledger: usize,
    pub contribution_blobs: usize,
    pub retention_log: usize,
}

/// Input parameters for inserting an episode directly into `episodic_memory`.
#[derive(Debug, Clone)]
pub struct NewEpisodeInput {
    pub id: Option<String>,
    pub scope_key: String,
    pub content: String,
    pub tier: String,
    pub importance: f64,
    pub created_at_ms: Option<u64>,
    pub embedding: Option<Vec<f32>>,
    pub placement: PromptRegion,
    pub metadata: serde_json::Value,
}

impl NewEpisodeInput {
    /// Construct a default episodic memory input for `scope_key` and `content`.
    pub fn new(scope_key: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            id: None,
            scope_key: scope_key.into(),
            content: content.into(),
            tier: "episodic".to_owned(),
            importance: 0.5,
            created_at_ms: None,
            embedding: None,
            placement: PromptRegion::TurnLocalRecall,
            metadata: serde_json::Value::Object(serde_json::Map::new()),
        }
    }
}

/// Canonical deterministic scope key string for [`ExecutionContextScope`].
pub fn scope_key(scope: &ExecutionContextScope) -> String {
    match scope {
        ExecutionContextScope::UserGlobal => "user_global".to_owned(),
        ExecutionContextScope::Profile { profile_id } => format!("profile:{profile_id}"),
        ExecutionContextScope::Project {
            project_fingerprint,
            ..
        } => format!("project:{}", project_fingerprint.as_hex()),
        ExecutionContextScope::Session {
            session_id,
            branch_id,
        } => format!(
            "session:{}:branch:{}",
            session_id.as_u64(),
            branch_id.as_u64()
        ),
    }
}

/// Enforce RFC-0001 §4.4 Slot 2 placement invariant: memory contributions may ONLY target
/// `TurnLocalRecall` or `SessionStartMemory`, NEVER `SystemInstructions` or `ToolDefs`.
pub const fn sanitize_memory_placement(region: PromptRegion) -> PromptRegion {
    match region {
        PromptRegion::SessionStartMemory => PromptRegion::SessionStartMemory,
        PromptRegion::TurnLocalRecall
        | PromptRegion::SystemInstructions
        | PromptRegion::ToolDefs
        | PromptRegion::HistoricalExchanges
        | PromptRegion::VolatileTail
        | PromptRegion::CompactionEpoch => PromptRegion::TurnLocalRecall,
    }
}

/// Current UTC wall-clock time in Unix milliseconds.
pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
        })
}

/// Canonicalize a text label by trimming, collapsing internal whitespace, and lowercasing.
pub fn canonical_text(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Extract lowercase alphanumeric/underscore/hyphen word tokens from text.
pub fn tokenize_words(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == '-' {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// Deterministic local hash-ngram embedder fallback (feature hashing via SHA-256).
///
/// Produces an L2-normalized dense `Vec<f32>` of length `dim` using word unigrams,
/// word bigrams, and character 3-grams. Identical inputs always yield identical vectors
/// across runs and platforms.
pub fn hash_ngram_embed(text: &str, dim: usize) -> Vec<f32> {
    if dim == 0 {
        return Vec::new();
    }
    let mut vec = vec![0.0_f32; dim];
    let tokens = tokenize_words(text);
    if tokens.is_empty() {
        return vec;
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "both indices are reduced modulo dim, the length of the projected vector"
    )]
    let project = |vec: &mut [f32], prefix: &[u8], feature: &str, weight: f32| {
        let mut hasher = Sha256::new();
        hasher.update(prefix);
        hasher.update(feature.as_bytes());
        let [d0, d1, d2, d3, first_sign, d5, d6, d7, d8, second_sign, ..] =
            <[u8; 32]>::from(hasher.finalize());
        // Two independent signed projections reduce hash collisions cleanly.
        let idx1 = u32::from_le_bytes([d0, d1, d2, d3]) as usize % dim;
        let sign1 = if (first_sign & 1) == 0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        vec[idx1] += sign1 * weight;

        let idx2 = u32::from_le_bytes([d5, d6, d7, d8]) as usize % dim;
        let sign2 = if (second_sign & 1) == 0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        vec[idx2] += sign2 * (weight * 0.5);
    };

    for (i, tok) in tokens.iter().enumerate() {
        project(&mut vec, b"w1:", tok, 2.0);
        if let Some(next) = tokens.get(i + 1) {
            let bigram = format!("{tok} {next}");
            project(&mut vec, b"w2:", &bigram, 1.5);
        }
        let chars: Vec<char> = tok.chars().collect();
        if chars.len() >= 3 {
            for win in chars.windows(3) {
                let tri: String = win.iter().collect();
                project(&mut vec, b"c3:", &tri, 0.75);
            }
        }
    }

    normalize_vector(&vec).unwrap_or(vec)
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

pub(crate) fn region_to_db(region: PromptRegion) -> &'static str {
    match sanitize_memory_placement(region) {
        PromptRegion::SessionStartMemory => "session_start_memory",
        _ => "turn_local_recall",
    }
}

pub(crate) fn region_from_db(raw: &str) -> PromptRegion {
    match raw {
        "session_start_memory" => PromptRegion::SessionStartMemory,
        _ => PromptRegion::TurnLocalRecall,
    }
}

pub(crate) fn u64_to_i64(value: u64, field: &str) -> Result<i64, MnemopiError> {
    i64::try_from(value)
        .map_err(|_| MnemopiError::InvalidArgument(format!("`{field}` exceeds i64::MAX")))
}

pub(crate) fn i64_to_u64(value: i64, field: &str) -> Result<u64, MnemopiError> {
    u64::try_from(value)
        .map_err(|_| MnemopiError::Internal(format!("corrupt negative `{field}`: {value}")))
}

/// Guard against `NaN` / `±INFINITY` before clamping so SQLite `REAL NOT NULL` columns
/// never receive a `NULL`-coerced float and recall arithmetic never poisons rankings.
#[inline]
pub(crate) fn sanitize_finite_f64(value: f64, default: f64, min: f64, max: f64) -> f64 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        default
    }
}

/// Extract clean human-readable text (and optional message role) from canonical
/// exchange payload bytes (`CanonicalMessage` JSON, JSON object with `content`/`text`/`summary`,
/// or plain UTF-8 text). Returns `None` if no meaningful text is present so callers never
/// fabricate bogus placeholder prose into `working_memory`.
pub fn extract_retention_payload_text(bytes: &[u8]) -> Option<(String, Option<String>)> {
    if bytes.is_empty() {
        return None;
    }
    if let Ok(msg) = serde_json::from_slice::<CanonicalMessage>(bytes) {
        let mut parts = Vec::new();
        for block in &msg.content {
            match block {
                ContentBlock::Text { text } => {
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        parts.push(trimmed.to_owned());
                    }
                }
                ContentBlock::ToolResult(res) => {
                    if let ToolOutcome::Completed { output } = &res.outcome {
                        for cb in &output.content_blocks {
                            if let ContentBlock::Text { text } = cb {
                                let trimmed = text.trim();
                                if !trimmed.is_empty() {
                                    parts.push(trimmed.to_owned());
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if !parts.is_empty() {
            let role = format!("{:?}", msg.role).to_lowercase();
            return Some((parts.join("\n"), Some(role)));
        }
        return None;
    }

    let utf8 = std::str::from_utf8(bytes).ok()?;
    let trimmed = utf8.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(obj) = val.as_object() {
            for key in ["content", "text", "summary"] {
                if let Some(text) = obj.get(key).and_then(|field| field.as_str()) {
                    let s_trimmed = text.trim();
                    if !s_trimmed.is_empty() {
                        let role = obj
                            .get("role")
                            .and_then(|field| field.as_str())
                            .map(ToOwned::to_owned);
                        return Some((s_trimmed.to_owned(), role));
                    }
                }
            }
        }
        return None;
    }
    Some((trimmed.to_owned(), None))
}

/// Thread-safe SQLite WAL + FTS5 backing store for `oms-memory-mnemopi`.
#[derive(Clone)]
pub struct MnemopiStore {
    conn: Arc<Mutex<Connection>>,
}

impl std::fmt::Debug for MnemopiStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MnemopiStore").finish_non_exhaustive()
    }
}

impl MnemopiStore {
    /// Open or create a file-backed SQLite WAL + FTS5 store.
    ///
    /// The database file has mode `0o600`, and a symlinked path is refused.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, MnemopiError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        prepare_private_sqlite_file(path)?;
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        configure_and_init_schema(&conn, true)?;
        harden_sqlite_db_files(path)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Open an isolated in-memory SQLite + FTS5 store (ideal for tests and ephemeral runs).
    pub fn open_in_memory() -> Result<Self, MnemopiError> {
        let conn = Connection::open_in_memory()?;
        configure_and_init_schema(&conn, false)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Lock the guarded SQLite connection.
    pub fn lock(&self) -> Result<MutexGuard<'_, Connection>, MnemopiError> {
        self.conn
            .lock()
            .map_err(|_| MnemopiError::Internal("mnemopi sqlite mutex poisoned".to_owned()))
    }

    /// Insert an episode directly into `episodic_memory`, `fts_episodes`, and `contribution_blobs`.
    pub fn insert_episode(&self, input: NewEpisodeInput) -> Result<Episode, MnemopiError> {
        let mut conn = self.lock()?;
        insert_episode_conn(&mut conn, input)
    }

    /// Fetch a single episode by `episode_id`.
    pub fn get_episode(&self, episode_id: &str) -> Result<Option<Episode>, MnemopiError> {
        let conn = self.lock()?;
        get_episode_conn(&conn, episode_id)
    }

    /// List episodes for `scope_key`. If `include_inactive` is false, excludes forgotten/invalidated rows.
    pub fn list_episodes(
        &self,
        scope_key: &str,
        include_inactive: bool,
    ) -> Result<Vec<Episode>, MnemopiError> {
        let conn = self.lock()?;
        let sql = if include_inactive {
            "SELECT id, scope_key, content, tier, importance, created_at_ms, last_accessed_ms,
                    access_count, embedding_blob, binary_vec, forgotten, invalidated, placement,
                    content_digest, blob_ref, metadata_json
             FROM episodic_memory
             WHERE scope_key = ?1
             ORDER BY created_at_ms DESC, id ASC"
        } else {
            "SELECT id, scope_key, content, tier, importance, created_at_ms, last_accessed_ms,
                    access_count, embedding_blob, binary_vec, forgotten, invalidated, placement,
                    content_digest, blob_ref, metadata_json
             FROM episodic_memory
             WHERE scope_key = ?1 AND forgotten = 0 AND invalidated = 0
             ORDER BY created_at_ms DESC, id ASC"
        };
        let mut stmt = conn.prepare(sql)?;
        let rows = stmt.query_map(params![scope_key], map_episode_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Insert a structured fact linked to `episode_id` and `scope_key`.
    pub fn insert_fact(
        &self,
        scope_key: &str,
        episode_id: &str,
        subject: &str,
        predicate: &str,
        object: &str,
        confidence: f64,
    ) -> Result<FactRecord, MnemopiError> {
        let conn = self.lock()?;
        insert_fact_conn(
            &conn,
            scope_key,
            episode_id,
            subject,
            predicate,
            object,
            confidence,
            now_unix_ms(),
        )
    }

    /// Insert an entity triple `(subject, predicate, object)` linked to `episode_id` and `scope_key`.
    pub fn insert_triple(
        &self,
        scope_key: &str,
        episode_id: &str,
        subject: &str,
        predicate: &str,
        object: &str,
        weight: f64,
    ) -> Result<TripleRecord, MnemopiError> {
        let conn = self.lock()?;
        insert_triple_conn(
            &conn,
            scope_key,
            episode_id,
            subject,
            predicate,
            object,
            weight,
            now_unix_ms(),
        )
    }

    /// List all structured facts for `scope_key`.
    pub fn list_facts(&self, scope_key: &str) -> Result<Vec<FactRecord>, MnemopiError> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT id, scope_key, episode_id, subject, predicate, object, confidence, created_at_ms
             FROM facts WHERE scope_key = ?1 ORDER BY id ASC",
        )?;
        let rows = stmt.query_map(params![scope_key], |row| {
            Ok(FactRecord {
                id: row.get(0)?,
                scope_key: row.get(1)?,
                episode_id: row.get(2)?,
                subject: row.get(3)?,
                predicate: row.get(4)?,
                object: row.get(5)?,
                confidence: row.get(6)?,
                created_at_ms: u64::try_from(row.get::<_, i64>(7)?).unwrap_or(0),
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// List all triples for `scope_key`.
    pub fn list_triples(&self, scope_key: &str) -> Result<Vec<TripleRecord>, MnemopiError> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT id, scope_key, episode_id, subject, predicate, object, weight, created_at_ms
             FROM triples WHERE scope_key = ?1 ORDER BY id ASC",
        )?;
        let rows = stmt.query_map(params![scope_key], |row| {
            Ok(TripleRecord {
                id: row.get(0)?,
                scope_key: row.get(1)?,
                episode_id: row.get(2)?,
                subject: row.get(3)?,
                predicate: row.get(4)?,
                object: row.get(5)?,
                weight: row.get(6)?,
                created_at_ms: u64::try_from(row.get::<_, i64>(7)?).unwrap_or(0),
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Load the stored content bytes for a contribution `BlobRef`, validating its SHA-256 digest.
    pub fn load_contribution_bytes(&self, blob_ref: &BlobRef) -> Result<Vec<u8>, MnemopiError> {
        let conn = self.lock()?;
        let row: Option<(String, Vec<u8>)> = conn
            .query_row(
                "SELECT sha256_hex, bytes FROM contribution_blobs WHERE blob_ref = ?1 LIMIT 1",
                params![blob_ref.as_str()],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let (stored_hex, bytes) = row.ok_or_else(|| {
            MnemopiError::NotFound(format!("contribution blob `{blob_ref}` not found"))
        })?;
        let actual_hex = hex::encode(Sha256::digest(&bytes));
        if actual_hex != stored_hex {
            return Err(MnemopiError::Internal(format!(
                "contribution blob integrity mismatch for `{blob_ref}`"
            )));
        }
        Ok(bytes)
    }

    /// Load the stored content bytes for a contribution `BlobRef` strictly scoped to `scope`,
    /// validating its SHA-256 digest.
    pub fn load_contribution_bytes_scoped(
        &self,
        scope: &ExecutionContextScope,
        blob_ref: &BlobRef,
    ) -> Result<Vec<u8>, MnemopiError> {
        self.load_contribution_bytes_for_scope_key(&scope_key(scope), blob_ref)
    }

    /// Load the stored content bytes for a contribution `BlobRef` strictly scoped to `scope_key`,
    /// validating its SHA-256 digest.
    pub fn load_contribution_bytes_for_scope_key(
        &self,
        scope_key: &str,
        blob_ref: &BlobRef,
    ) -> Result<Vec<u8>, MnemopiError> {
        let conn = self.lock()?;
        let row: Option<(String, Vec<u8>)> = conn
            .query_row(
                "SELECT sha256_hex, bytes
                 FROM contribution_blobs
                 WHERE scope_key = ?1 AND blob_ref = ?2",
                params![scope_key, blob_ref.as_str()],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let (stored_hex, bytes) = row.ok_or_else(|| {
            MnemopiError::NotFound(format!(
                "contribution blob `{blob_ref}` not found in scope `{scope_key}`"
            ))
        })?;
        let actual_hex = hex::encode(Sha256::digest(&bytes));
        if actual_hex != stored_hex {
            return Err(MnemopiError::Internal(format!(
                "contribution blob integrity mismatch for `{blob_ref}`"
            )));
        }
        Ok(bytes)
    }

    /// Record a `RetentionRecord` idempotently by `idempotency_key`.
    /// Returns `Ok(true)` if newly inserted, `Ok(false)` if already present.
    pub fn record_retention_idempotent(
        &self,
        record: &RetentionRecord,
    ) -> Result<bool, MnemopiError> {
        self.record_retention_idempotent_with_payload(record, None)
    }

    /// Record a `RetentionRecord` idempotently by `idempotency_key`, optionally ingesting
    /// the real canonical exchange `payload_bytes` into `contribution_blobs` and `working_memory`.
    ///
    /// - When `payload_bytes` is provided and `record.payload_ref` uses `blob:sha256:<hex>`,
    ///   verifies the SHA-256 digest fail-closed before persisting.
    /// - Never fabricates bogus placeholder prose into `working_memory` when real payload bytes
    ///   are unavailable; stages `working_memory` only when real readable text can be extracted
    ///   from `payload_bytes` or an already-stored scoped blob matching `record.payload_ref`.
    pub fn record_retention_idempotent_with_payload(
        &self,
        record: &RetentionRecord,
        payload_bytes: Option<&[u8]>,
    ) -> Result<bool, MnemopiError> {
        if let Some(bytes) = payload_bytes {
            if let Some(expected_hex) = record.payload_ref.as_str().strip_prefix("blob:sha256:") {
                let actual_hex = hex::encode(Sha256::digest(bytes));
                if !actual_hex.eq_ignore_ascii_case(expected_hex) {
                    return Err(MnemopiError::InvalidArgument(format!(
                        "retention payload digest mismatch for `{}`: expected `{expected_hex}`, got `{actual_hex}`",
                        record.payload_ref
                    )));
                }
            }
        }

        let session_scope = ExecutionContextScope::Session {
            session_id: record.session_id,
            branch_id: record.branch_id,
        };
        let skey = scope_key(&session_scope);
        let sid_i64 = u64_to_i64(record.session_id.as_u64(), "session_id")?;
        let bid_i64 = u64_to_i64(record.branch_id.as_u64(), "branch_id")?;
        let entry_i64 = u64_to_i64(record.exchange_entry_id, "exchange_entry_id")?;
        let now_i64 = u64_to_i64(now_unix_ms(), "retained_at_ms")?;
        let record_json = serde_json::to_string(record)?;

        let mut conn = self.lock()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let changed = tx.execute(
            "INSERT OR IGNORE INTO retention_log
                (idempotency_key, scope_key, session_id, branch_id, exchange_entry_id,
                 module_id, payload_ref, record_json, retained_at_ms)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                record.idempotency_key.as_str(),
                skey,
                sid_i64,
                bid_i64,
                entry_i64,
                record.module_id.as_str(),
                record.payload_ref.as_str(),
                record_json,
                now_i64,
            ],
        )?;

        // Resolve real payload bytes either from the caller or an existing scoped blob.
        let effective_payload: Option<Vec<u8>> = if let Some(bytes) = payload_bytes {
            let sha_hex = hex::encode(Sha256::digest(bytes));
            tx.execute(
                "INSERT OR IGNORE INTO contribution_blobs (scope_key, blob_ref, sha256_hex, bytes)
                 VALUES (?1, ?2, ?3, ?4)",
                params![skey, record.payload_ref.as_str(), sha_hex, bytes],
            )?;
            Some(bytes.to_vec())
        } else {
            let row: Option<(String, Vec<u8>)> = tx
                .query_row(
                    "SELECT sha256_hex, bytes
                     FROM contribution_blobs
                     WHERE scope_key = ?1 AND blob_ref = ?2",
                    params![skey, record.payload_ref.as_str()],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?;
            match row {
                Some((stored_hex, bytes)) => {
                    let actual_hex = hex::encode(Sha256::digest(&bytes));
                    if actual_hex == stored_hex {
                        Some(bytes)
                    } else {
                        return Err(MnemopiError::Internal(format!(
                            "contribution blob integrity mismatch for `{}`",
                            record.payload_ref
                        )));
                    }
                }
                None => None,
            }
        };

        if let Some(bytes) = effective_payload.as_deref() {
            if let Some((content, role)) = extract_retention_payload_text(bytes) {
                let wm_id = format!("ret:{}", record.idempotency_key.as_str());
                let emb = hash_ngram_embed(&content, DEFAULT_EMBEDDING_DIM);
                let emb_blob = encode_f32_blob(&emb);
                let bin_vec = encode_binary_sign_vector(&emb);
                let mut meta = serde_json::Map::new();
                meta.insert(
                    "idempotency_key".to_owned(),
                    serde_json::Value::String(record.idempotency_key.as_str().to_owned()),
                );
                meta.insert(
                    "exchange_entry_id".to_owned(),
                    serde_json::Value::from(record.exchange_entry_id),
                );
                meta.insert(
                    "module_id".to_owned(),
                    serde_json::Value::String(record.module_id.as_str().to_owned()),
                );
                meta.insert(
                    "payload_ref".to_owned(),
                    serde_json::Value::String(record.payload_ref.as_str().to_owned()),
                );
                meta.insert("has_payload".to_owned(), serde_json::Value::Bool(true));
                if let Some(speaker) = role {
                    meta.insert("role".to_owned(), serde_json::Value::String(speaker));
                }
                tx.execute(
                    "INSERT OR IGNORE INTO working_memory
                        (id, scope_key, session_id, content, importance, created_at_ms, consolidated,
                         placement, metadata_json, embedding_blob, binary_vec)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0, ?7, ?8, ?9, ?10)",
                    params![
                        wm_id,
                        skey,
                        record.session_id.to_string(),
                        content,
                        0.6_f64,
                        now_i64,
                        region_to_db(PromptRegion::TurnLocalRecall),
                        serde_json::Value::Object(meta).to_string(),
                        emb_blob,
                        bin_vec,
                    ],
                )?;
            }
        }

        if changed > 0 {
            tx.execute(
                "DELETE FROM deleted_scopes WHERE scope_key = ?1",
                params![skey],
            )?;
        }
        tx.commit()?;
        Ok(changed > 0)
    }

    /// Check whether `idempotency_key` has been recorded in `retention_log`.
    pub fn is_retained(&self, idempotency_key: &IdempotencyKey) -> Result<bool, MnemopiError> {
        let conn = self.lock()?;
        let found: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM retention_log WHERE idempotency_key = ?1",
                params![idempotency_key.as_str()],
                |row| row.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    /// Count retention log entries recorded for `session_id`.
    pub fn retention_count(&self, session_id: SessionId) -> Result<usize, MnemopiError> {
        let sid_i64 = u64_to_i64(session_id.as_u64(), "session_id")?;
        let conn = self.lock()?;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM retention_log WHERE session_id = ?1",
            params![sid_i64],
            |row| row.get(0),
        )?;
        Ok(usize::try_from(count).unwrap_or(0))
    }

    /// Hard-delete ALL rows across EVERY table (including `fts_episodes`) for `scope`.
    pub fn delete_scope_hard(&self, scope: &ExecutionContextScope) -> Result<(), MnemopiError> {
        let skey = scope_key(scope);
        let scope_json = serde_json::to_string(scope)?;
        let now_i64 = u64_to_i64(now_unix_ms(), "deleted_at_ms")?;

        let mut conn = self.lock()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        // 1. Delete FTS5 index entries for all episodes in this scope BEFORE deleting episodic_memory.
        tx.execute(
            "DELETE FROM fts_episodes
             WHERE episode_id IN (SELECT id FROM episodic_memory WHERE scope_key = ?1)",
            params![skey],
        )?;

        // 2. Hard-delete from all dependent tables for this scope.
        tx.execute(
            "DELETE FROM reward_ledger WHERE scope_key = ?1",
            params![skey],
        )?;
        tx.execute(
            "DELETE FROM belief_ledger WHERE scope_key = ?1",
            params![skey],
        )?;
        tx.execute("DELETE FROM triples WHERE scope_key = ?1", params![skey])?;
        tx.execute("DELETE FROM facts WHERE scope_key = ?1", params![skey])?;
        tx.execute(
            "DELETE FROM episodic_memory WHERE scope_key = ?1",
            params![skey],
        )?;
        tx.execute(
            "DELETE FROM working_memory WHERE scope_key = ?1",
            params![skey],
        )?;
        tx.execute(
            "DELETE FROM contribution_blobs WHERE scope_key = ?1",
            params![skey],
        )?;
        tx.execute(
            "DELETE FROM retention_log WHERE scope_key = ?1",
            params![skey],
        )?;

        if let ExecutionContextScope::Session {
            session_id,
            branch_id,
        } = scope
        {
            let sid_i64 = u64_to_i64(session_id.as_u64(), "session_id")?;
            let bid_i64 = u64_to_i64(branch_id.as_u64(), "branch_id")?;
            tx.execute(
                "DELETE FROM retention_log WHERE session_id = ?1 AND branch_id = ?2",
                params![sid_i64, bid_i64],
            )?;
        }

        // 3. Record deletion tombstone.
        tx.execute(
            "INSERT INTO deleted_scopes (scope_key, scope_json, deleted_at_ms)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(scope_key) DO UPDATE SET deleted_at_ms = excluded.deleted_at_ms",
            params![skey, scope_json, now_i64],
        )?;

        tx.commit()?;
        Ok(())
    }

    /// Return whether a scope currently has a deletion tombstone.
    pub fn is_scope_deleted(&self, scope: &ExecutionContextScope) -> Result<bool, MnemopiError> {
        let skey = scope_key(scope);
        let conn = self.lock()?;
        let found: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM deleted_scopes WHERE scope_key = ?1",
                params![skey],
                |row| row.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    /// Inspect row counts across every table for `scope` (plus matching FTS5 entries).
    pub fn scope_counts(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<ScopeTableCounts, MnemopiError> {
        let skey = scope_key(scope);
        let conn = self.lock()?;
        let count_where = |table: &str| -> Result<usize, MnemopiError> {
            let sql = format!("SELECT COUNT(*) FROM {table} WHERE scope_key = ?1");
            let count: i64 = conn.query_row(&sql, params![skey], |row| row.get(0))?;
            Ok(usize::try_from(count).unwrap_or(0))
        };
        let fts_count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM fts_episodes f
             JOIN episodic_memory e ON e.id = f.episode_id
             WHERE e.scope_key = ?1",
            params![skey],
            |row| row.get(0),
        )?;

        Ok(ScopeTableCounts {
            working_memory: count_where("working_memory")?,
            episodic_memory: count_where("episodic_memory")?,
            fts_episodes: usize::try_from(fts_count).unwrap_or(0),
            facts: count_where("facts")?,
            triples: count_where("triples")?,
            belief_ledger: count_where("belief_ledger")?,
            reward_ledger: count_where("reward_ledger")?,
            contribution_blobs: count_where("contribution_blobs")?,
            retention_log: count_where("retention_log")?,
        })
    }

    /// Total number of rows currently indexed in `fts_episodes` across all scopes.
    pub fn fts_total_count(&self) -> Result<usize, MnemopiError> {
        let conn = self.lock()?;
        let count: i64 =
            conn.query_row("SELECT COUNT(*) FROM fts_episodes", [], |row| row.get(0))?;
        Ok(usize::try_from(count).unwrap_or(0))
    }
}

pub(crate) fn insert_episode_conn(
    conn: &mut Connection,
    input: NewEpisodeInput,
) -> Result<Episode, MnemopiError> {
    if input.scope_key.trim().is_empty() {
        return Err(MnemopiError::InvalidArgument(
            "scope_key must not be empty".to_owned(),
        ));
    }
    if input.content.trim().is_empty() {
        return Err(MnemopiError::InvalidArgument(
            "episode content must not be empty".to_owned(),
        ));
    }
    let id = input
        .id
        .unwrap_or_else(|| format!("ep_{}", uuid::Uuid::new_v4().simple()));
    let created_at_ms = input.created_at_ms.unwrap_or_else(now_unix_ms);
    let created_i64 = u64_to_i64(created_at_ms, "created_at_ms")?;
    let placement = sanitize_memory_placement(input.placement);
    let importance = sanitize_finite_f64(input.importance, 0.5, 0.0, 1.0);

    let embedding = match input.embedding {
        Some(vector) => normalize_vector(&vector)
            .unwrap_or_else(|| hash_ngram_embed(&input.content, DEFAULT_EMBEDDING_DIM)),
        None => hash_ngram_embed(&input.content, DEFAULT_EMBEDDING_DIM),
    };
    let emb_blob = encode_f32_blob(&embedding);
    let binary_vec = encode_binary_sign_vector(&embedding);

    let content_digest = ContentDigest::sha256_of(input.content.as_bytes());
    let blob_ref = BlobRef::new(format!("blob:sha256:{}", content_digest.as_hex()))?;
    let metadata_json = serde_json::to_string(&input.metadata)?;

    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    tx.execute(
        "INSERT OR IGNORE INTO contribution_blobs (scope_key, blob_ref, sha256_hex, bytes)
         VALUES (?1, ?2, ?3, ?4)",
        params![
            input.scope_key,
            blob_ref.as_str(),
            content_digest.as_hex(),
            input.content.as_bytes(),
        ],
    )?;
    tx.execute(
        "INSERT INTO episodic_memory
            (id, scope_key, content, tier, importance, created_at_ms, last_accessed_ms,
             access_count, embedding_blob, binary_vec, forgotten, invalidated, placement,
             content_digest, blob_ref, metadata_json)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6, 0, ?7, ?8, 0, 0, ?9, ?10, ?11, ?12)",
        params![
            id,
            input.scope_key,
            input.content,
            input.tier,
            importance,
            created_i64,
            emb_blob,
            binary_vec,
            region_to_db(placement),
            content_digest.as_hex(),
            blob_ref.as_str(),
            metadata_json,
        ],
    )?;
    tx.execute(
        "INSERT INTO fts_episodes (episode_id, content) VALUES (?1, ?2)",
        params![id, input.content],
    )?;
    tx.execute(
        "DELETE FROM deleted_scopes WHERE scope_key = ?1",
        params![input.scope_key],
    )?;
    tx.commit()?;

    Ok(Episode {
        id,
        scope_key: input.scope_key,
        content: input.content,
        tier: input.tier,
        importance,
        created_at_ms,
        last_accessed_ms: created_at_ms,
        access_count: 0,
        embedding,
        binary_vec,
        forgotten: false,
        invalidated: false,
        placement,
        content_digest,
        blob_ref,
        metadata: input.metadata,
    })
}

pub(crate) fn get_episode_conn(
    conn: &Connection,
    episode_id: &str,
) -> Result<Option<Episode>, MnemopiError> {
    conn.query_row(
        "SELECT id, scope_key, content, tier, importance, created_at_ms, last_accessed_ms,
                access_count, embedding_blob, binary_vec, forgotten, invalidated, placement,
                content_digest, blob_ref, metadata_json
         FROM episodic_memory WHERE id = ?1",
        params![episode_id],
        map_episode_row,
    )
    .optional()
    .map_err(MnemopiError::from)
}

#[expect(
    clippy::too_many_arguments,
    reason = "the parameters mirror the columns of the facts table"
)]
pub(crate) fn insert_fact_conn(
    conn: &Connection,
    scope_key: &str,
    episode_id: &str,
    subject: &str,
    predicate: &str,
    object: &str,
    confidence: f64,
    created_at_ms: u64,
) -> Result<FactRecord, MnemopiError> {
    let created_i64 = u64_to_i64(created_at_ms, "created_at_ms")?;
    let safe_confidence = sanitize_finite_f64(confidence, 0.8, 0.0, 1.0);
    conn.execute(
        "INSERT INTO facts (scope_key, episode_id, subject, predicate, object, confidence, created_at_ms)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        params![scope_key, episode_id, subject, predicate, object, safe_confidence, created_i64],
    )?;
    let id = conn.last_insert_rowid();
    Ok(FactRecord {
        id,
        scope_key: scope_key.to_owned(),
        episode_id: episode_id.to_owned(),
        subject: subject.to_owned(),
        predicate: predicate.to_owned(),
        object: object.to_owned(),
        confidence: safe_confidence,
        created_at_ms,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "the parameters mirror the columns of the triples table"
)]
pub(crate) fn insert_triple_conn(
    conn: &Connection,
    scope_key: &str,
    episode_id: &str,
    subject: &str,
    predicate: &str,
    object: &str,
    weight: f64,
    created_at_ms: u64,
) -> Result<TripleRecord, MnemopiError> {
    let created_i64 = u64_to_i64(created_at_ms, "created_at_ms")?;
    let w = sanitize_finite_f64(weight, 1.0, 0.0, 10.0);
    conn.execute(
        "INSERT INTO triples (scope_key, episode_id, subject, predicate, object, weight, created_at_ms)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        params![scope_key, episode_id, subject, predicate, object, w, created_i64],
    )?;
    let id = conn.last_insert_rowid();
    Ok(TripleRecord {
        id,
        scope_key: scope_key.to_owned(),
        episode_id: episode_id.to_owned(),
        subject: subject.to_owned(),
        predicate: predicate.to_owned(),
        object: object.to_owned(),
        weight: w,
        created_at_ms,
    })
}

pub(crate) fn map_episode_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Episode> {
    let id: String = row.get(0)?;
    let scope_key: String = row.get(1)?;
    let content: String = row.get(2)?;
    let tier: String = row.get(3)?;
    let importance: f64 = row.get(4)?;
    let created_at_ms = u64::try_from(row.get::<_, i64>(5)?).unwrap_or(0);
    let last_accessed_ms = u64::try_from(row.get::<_, i64>(6)?).unwrap_or(0);
    let access_count = u64::try_from(row.get::<_, i64>(7)?).unwrap_or(0);
    let emb_blob: Vec<u8> = row.get(8)?;
    let binary_vec: Vec<u8> = row.get(9)?;
    let forgotten: i64 = row.get(10)?;
    let invalidated: i64 = row.get(11)?;
    let placement_str: String = row.get(12)?;
    let digest_hex: String = row.get(13)?;
    let blob_ref_str: String = row.get(14)?;
    let metadata_json: String = row.get(15)?;

    let content_digest = ContentDigest::from_hex(&digest_hex)
        .unwrap_or_else(|_| ContentDigest::sha256_of(content.as_bytes()));
    let blob_ref = BlobRef::new(blob_ref_str)
        .or_else(|_| BlobRef::new(format!("blob:sha256:{}", content_digest.as_hex())))
        .map_err(|error| {
            rusqlite::Error::FromSqlConversionFailure(
                14,
                rusqlite::types::Type::Text,
                Box::new(error),
            )
        })?;
    let metadata: serde_json::Value =
        serde_json::from_str(&metadata_json).unwrap_or_else(|_| serde_json::json!({}));

    Ok(Episode {
        id,
        scope_key,
        content,
        tier,
        importance,
        created_at_ms,
        last_accessed_ms,
        access_count,
        embedding: decode_f32_blob(&emb_blob),
        binary_vec,
        forgotten: forgotten != 0,
        invalidated: invalidated != 0,
        placement: region_from_db(&placement_str),
        content_digest,
        blob_ref,
        metadata,
    })
}

/// Held while [`prepare_private_sqlite_file`] has a database file open. Closing any descriptor of a
/// file drops all POSIX locks that the process holds on it, including those of a SQLite connection
/// that another thread opened in the meantime.
static CREATE_LOCK: Mutex<()> = Mutex::new(());

/// Refuse a symlinked database, and create a missing one with mode `0o600` before SQLite opens it.
/// SQLite itself would create it with the umask permissions.
fn prepare_private_sqlite_file(path: &Path) -> Result<(), MnemopiError> {
    if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err(MnemopiError::InvalidArgument(format!(
            "refusing to open symlinked SQLite database `{}`",
            path.display()
        )));
    }

    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let _guard = CREATE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    // Close the file here, before the guard is released.
    let created = options.open(path).map(drop);
    match created {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(MnemopiError::Internal(format!(
            "failed to create SQLite database `{}`: {error}",
            path.display()
        ))),
    }
}

/// Set mode `0o600` on a database that already existed, and on its WAL and SHM files.
fn harden_sqlite_db_files(path: &Path) -> Result<(), MnemopiError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).map_err(
            |error| {
                MnemopiError::Internal(format!(
                    "failed to set 0o600 on SQLite database `{}`: {error}",
                    path.display()
                ))
            },
        )?;
        for suffix in ["-wal", "-shm"] {
            let mut sidecar = path.as_os_str().to_os_string();
            sidecar.push(suffix);
            let sidecar_path = Path::new(&sidecar);
            if std::fs::symlink_metadata(sidecar_path).is_ok_and(|meta| meta.is_file()) {
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "best effort: SQLite may remove a sidecar between the stat and the chmod"
                )]
                let _ =
                    std::fs::set_permissions(sidecar_path, std::fs::Permissions::from_mode(0o600));
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

fn configure_and_init_schema(conn: &Connection, expect_wal: bool) -> Result<(), MnemopiError> {
    let mode: String = conn.query_row("PRAGMA journal_mode = WAL;", [], |row| row.get(0))?;
    if expect_wal && !mode.eq_ignore_ascii_case("wal") {
        return Err(MnemopiError::Internal(format!(
            "failed to enable WAL mode; got `{mode}`"
        )));
    }
    conn.execute_batch(
        "PRAGMA synchronous = FULL;
         PRAGMA foreign_keys = ON;
         PRAGMA busy_timeout = 5000;

         BEGIN IMMEDIATE;

         CREATE TABLE IF NOT EXISTS working_memory (
             id              TEXT PRIMARY KEY,
             scope_key       TEXT NOT NULL,
             session_id      TEXT NOT NULL,
             content         TEXT NOT NULL,
             importance      REAL NOT NULL DEFAULT 0.5,
             created_at_ms   INTEGER NOT NULL,
             consolidated    INTEGER NOT NULL DEFAULT 0,
             placement       TEXT NOT NULL DEFAULT 'turn_local_recall',
             metadata_json   TEXT NOT NULL DEFAULT '{}',
             embedding_blob  BLOB NOT NULL,
             binary_vec      BLOB NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_working_scope
             ON working_memory(scope_key, consolidated, created_at_ms);

         CREATE TABLE IF NOT EXISTS episodic_memory (
             id                TEXT PRIMARY KEY,
             scope_key         TEXT NOT NULL,
             content           TEXT NOT NULL,
             tier              TEXT NOT NULL DEFAULT 'episodic',
             importance        REAL NOT NULL DEFAULT 0.5,
             created_at_ms     INTEGER NOT NULL,
             last_accessed_ms  INTEGER NOT NULL,
             access_count      INTEGER NOT NULL DEFAULT 0,
             embedding_blob    BLOB NOT NULL,
             binary_vec        BLOB NOT NULL,
             forgotten         INTEGER NOT NULL DEFAULT 0,
             invalidated       INTEGER NOT NULL DEFAULT 0,
             placement         TEXT NOT NULL DEFAULT 'turn_local_recall',
             content_digest    TEXT NOT NULL,
             blob_ref          TEXT NOT NULL,
             metadata_json     TEXT NOT NULL DEFAULT '{}'
         );
         CREATE INDEX IF NOT EXISTS idx_episodic_scope
             ON episodic_memory(scope_key, forgotten, invalidated, created_at_ms DESC);

         CREATE VIRTUAL TABLE IF NOT EXISTS fts_episodes USING fts5(
             episode_id UNINDEXED,
             content,
             tokenize='porter unicode61'
         );

         CREATE TABLE IF NOT EXISTS facts (
             id             INTEGER PRIMARY KEY AUTOINCREMENT,
             scope_key      TEXT NOT NULL,
             episode_id     TEXT NOT NULL,
             subject        TEXT NOT NULL,
             predicate      TEXT NOT NULL,
             object         TEXT NOT NULL,
             confidence     REAL NOT NULL DEFAULT 0.8,
             created_at_ms  INTEGER NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_facts_scope_subject
             ON facts(scope_key, lower(subject));
         CREATE INDEX IF NOT EXISTS idx_facts_episode
             ON facts(episode_id);

         CREATE TABLE IF NOT EXISTS triples (
             id             INTEGER PRIMARY KEY AUTOINCREMENT,
             scope_key      TEXT NOT NULL,
             episode_id     TEXT NOT NULL,
             subject        TEXT NOT NULL,
             predicate      TEXT NOT NULL,
             object         TEXT NOT NULL,
             weight         REAL NOT NULL DEFAULT 1.0,
             created_at_ms  INTEGER NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_triples_scope_subject
             ON triples(scope_key, lower(subject));
         CREATE INDEX IF NOT EXISTS idx_triples_scope_object
             ON triples(scope_key, lower(object));
         CREATE INDEX IF NOT EXISTS idx_triples_episode
             ON triples(episode_id);

         CREATE TABLE IF NOT EXISTS belief_ledger (
             belief_id                 TEXT PRIMARY KEY,
             scope_key                 TEXT NOT NULL,
             claim_key                 TEXT NOT NULL,
             stance                    TEXT NOT NULL,
             evidence_digest           TEXT NOT NULL,
             status                    TEXT NOT NULL,
             superseded_by             TEXT,
             supporting_episodes_json  TEXT NOT NULL DEFAULT '[]',
             episode_id                TEXT NOT NULL,
             surprise_score            REAL NOT NULL DEFAULT 0.0,
             confidence                REAL NOT NULL DEFAULT 0.5,
             authority                 TEXT NOT NULL DEFAULT 'user',
             is_correction             INTEGER NOT NULL DEFAULT 0,
             created_at_ms             INTEGER NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_belief_scope_claim
             ON belief_ledger(scope_key, claim_key, status);
         CREATE INDEX IF NOT EXISTS idx_belief_episode
             ON belief_ledger(scope_key, episode_id);

         CREATE TABLE IF NOT EXISTS reward_ledger (
             episode_id     TEXT PRIMARY KEY,
             scope_key      TEXT NOT NULL,
             successes      INTEGER NOT NULL DEFAULT 0,
             trials         INTEGER NOT NULL DEFAULT 0,
             updated_at_ms  INTEGER NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_reward_scope
             ON reward_ledger(scope_key);

         CREATE TABLE IF NOT EXISTS retention_log (
             idempotency_key    TEXT PRIMARY KEY,
             scope_key          TEXT NOT NULL,
             session_id         INTEGER NOT NULL,
             branch_id          INTEGER NOT NULL,
             exchange_entry_id  INTEGER NOT NULL,
             module_id          TEXT NOT NULL,
             payload_ref        TEXT NOT NULL,
             record_json        TEXT NOT NULL,
             retained_at_ms     INTEGER NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_retention_session
             ON retention_log(session_id, branch_id);

         CREATE TABLE IF NOT EXISTS contribution_blobs (
             scope_key   TEXT NOT NULL,
             blob_ref    TEXT NOT NULL,
             sha256_hex  TEXT NOT NULL,
             bytes       BLOB NOT NULL,
             PRIMARY KEY (scope_key, blob_ref)
         );
         CREATE INDEX IF NOT EXISTS idx_blobs_scope
             ON contribution_blobs(scope_key);
         CREATE INDEX IF NOT EXISTS idx_blobs_ref
             ON contribution_blobs(blob_ref);

         CREATE TABLE IF NOT EXISTS deleted_scopes (
             scope_key      TEXT PRIMARY KEY,
             scope_json     TEXT NOT NULL,
             deleted_at_ms  INTEGER NOT NULL
         );

         COMMIT;",
    )?;

    // Idempotent H29 schema migration: ensure `superseded_by` and `supporting_episodes_json`
    // exist on pre-existing DBs, normalize status casing, safely supersede any older duplicate
    // active rows per `(scope_key, claim_key)`, and enforce the single-active-belief invariant
    // via a partial unique index.
    let existing_belief_cols: Vec<String> = {
        let mut stmt = conn.prepare("PRAGMA table_info(belief_ledger)")?;
        let cols: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<Result<Vec<_>, _>>()?;
        cols
    };
    if !existing_belief_cols
        .iter()
        .any(|column| column == "superseded_by")
    {
        conn.execute(
            "ALTER TABLE belief_ledger ADD COLUMN superseded_by TEXT",
            [],
        )?;
    }
    if !existing_belief_cols
        .iter()
        .any(|column| column == "supporting_episodes_json")
    {
        conn.execute(
            "ALTER TABLE belief_ledger ADD COLUMN supporting_episodes_json TEXT NOT NULL DEFAULT '[]'",
            [],
        )?;
    }
    conn.execute_batch(
        "BEGIN IMMEDIATE;

         UPDATE belief_ledger
         SET status = 'Active'
         WHERE lower(status) = 'active' AND status != 'Active';

         UPDATE belief_ledger
         SET status = 'Superseded'
         WHERE lower(status) = 'superseded' AND status != 'Superseded';

         UPDATE belief_ledger
         SET status = 'Contradicted'
         WHERE lower(status) = 'contradicted' AND status != 'Contradicted';

         UPDATE belief_ledger
         SET status = 'Superseded',
             superseded_by = COALESCE(
                 superseded_by,
                 (SELECT k.belief_id
                  FROM belief_ledger k
                  WHERE k.scope_key = belief_ledger.scope_key
                    AND k.claim_key = belief_ledger.claim_key
                    AND lower(k.status) = 'active'
                  ORDER BY k.created_at_ms DESC, k.rowid DESC
                  LIMIT 1)
             )
         WHERE lower(status) = 'active'
           AND EXISTS (
               SELECT 1
               FROM belief_ledger newer
               WHERE newer.scope_key = belief_ledger.scope_key
                 AND newer.claim_key = belief_ledger.claim_key
                 AND lower(newer.status) = 'active'
                 AND (
                     newer.created_at_ms > belief_ledger.created_at_ms
                     OR (newer.created_at_ms = belief_ledger.created_at_ms
                         AND newer.rowid > belief_ledger.rowid)
                 )
           );

         CREATE UNIQUE INDEX IF NOT EXISTS idx_beliefs_single_active
             ON belief_ledger(scope_key, claim_key)
             WHERE lower(status) = 'active';

         COMMIT;",
    )?;
    Ok(())
}
