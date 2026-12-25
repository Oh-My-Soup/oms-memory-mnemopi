//! `oms-memory-mnemopi` — Pure-Rust Mnemopi cognitive memory backend for OMS v2
//! (RFC-0001 v5 §4.4 Slot 2, §7 Phase 2).
//!
//! # Key Capabilities
//! - SQLite WAL + FTS5 (`porter unicode61`) persistent & in-memory storage (`db`)
//! - 5-Voice Polyphonic Recall (`fts`, `vector`, `graph`, `fact`, `temporal`) via Reciprocal Rank
//!   Fusion (`1 / (k + rank)`) + MMR diversity selection (`recall`)
//! - Belief Ledger with contradiction detection, surprise scoring, and recall suppression (`beliefs`)
//! - Reward Ledger with Wilson Score Lower Bound (`z = 1.96`) reranking (`rewards`)
//! - Working -> Episodic consolidation, structured reflection, and `Update | Forget | Invalidate`
//!   memory editing (`consolidate`)
//! - Full [`oms_sdk::MemorySystem`] compliance: emits deterministic [`PromptContribution`]s in
//!   `TurnLocalRecall` / `SessionStartMemory` (NEVER `SystemInstructions`), idempotent
//!   `retain_exchange` that makes exchanges recallable in the scope of their session, and hard
//!   `delete_scope` across all tables and FTS5 rows.

#![forbid(unsafe_code)]

pub mod beliefs;
pub mod consolidate;
pub mod db;
pub mod embeddings;
pub mod lifecycle;
pub mod maintenance;
pub mod recall;
pub mod rewards;
pub mod tools;
pub mod uri;

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use async_trait::async_trait;
pub use beliefs::{
    BeliefAuthority, BeliefLedger, BeliefObservation, BeliefObserveOutcome, BeliefRecord,
    BeliefStatus, EpisodeBeliefStatus, subject_slot_hash,
};
pub use consolidate::{
    ConsolidationReport, ExtractedRelation, MemoryEditOp, MemoryEditResult, ReflectionSummary,
    WorkingMemoryInput, consolidate, edit_memory, extract_relations_from_text, reflect,
    retain_working,
};
pub use db::{
    DEFAULT_EMBEDDING_DIM, EmbeddingFingerprint, Episode, FactRecord, HASH_NGRAM_PROVIDER_ID,
    MnemopiError, MnemopiStore, NewEpisodeInput, ScopeTableCounts, TripleRecord, WorkingMemoryItem,
    binary_hamming_similarity, canonical_text, cosine_similarity, decode_f32_blob,
    encode_binary_sign_vector, encode_f32_blob, extract_retention_payload_text, hash_ngram_embed,
    normalize_vector, sanitize_memory_placement, scope_key, tokenize_words,
};
pub use embeddings::{
    DEFAULT_EMBEDDING_BATCH_SIZE, DEFAULT_EMBEDDING_TIMEOUT_MS, DEFAULT_HYBRID_DENSE_WEIGHT,
    DEFAULT_HYBRID_LEXICAL_WEIGHT, DEFAULT_LOCAL_DENSE_DIM, EmbeddingProvider,
    HashNgramEmbeddingProvider, HybridRecallHit, HybridRerankConfig, HybridScoreInput,
    HybridScoredItem, LocalDaemonEmbeddingConfig, LocalDaemonEmbeddingRunner,
    LocalDenseEmbeddingProvider, LocalEmbeddingRunner, MAX_CORPUS_FIT_DOCS,
    MAX_EMBEDDING_BATCH_SIZE, MAX_EMBEDDING_DIMENSIONS, MAX_EMBEDDING_INPUT_BYTES,
    MAX_EMBEDDING_TIMEOUT_MS, MAX_IDF_VOCAB_TERMS, MIN_EMBEDDING_TIMEOUT_MS, MIN_LOCAL_DENSE_DIM,
    OpenAiCompatibleEmbeddingProvider, OpenAiEmbeddingConfig, TfIdfDenseProjector,
    clip_embedding_input, hybrid_dense_lexical_recall, hybrid_rerank_scores, normalize_fts5_bm25,
    register_embedding_secret, resolve_embeddings_endpoint, validate_and_normalize_embedding,
};
pub use lifecycle::{
    MAX_HOOK_BELIEFS, MAX_HOOK_EPISODE_IDS, MemoryVisibilityScope, ScopedRecallHit,
    ScopedRecallOptions, ScopedRecallResult, ToolOutcomeHookInput, ToolOutcomeReport,
    TurnBeliefClaim, TurnCompletedHookInput, TurnCompletedOutcome,
};
pub use maintenance::{
    DEFAULT_VIEW_LIMIT, EmbeddingRebuildReport, MAX_DIAGNOSE_ISSUES, MAX_MAINTENANCE_OUTPUT_BYTES,
    MAX_QUEUE_SCOPES, MAX_VIEW_BELIEFS, MAX_VIEW_LIMIT, MemoryClearReport, MemoryMaintenanceOp,
    MemoryMaintenanceResult, MemoryQueueStatus, MemorySyncReport, MemoryViewEntry,
    MemoryViewReport, MnemopiDiagnosticsReport, MnemopiStatsReport, RebuildEmbeddingsOptions,
};
use oms_contracts::{
    ArtifactDigest, BlobRef, BranchId, ExecutionContextScope, IdempotencyKey, ModuleId,
    ModuleIdentity, ModuleTransport, PromptContribution, PromptRegion, PublisherId,
    RetentionRecord, SessionId, StoreTrustRootId, TargetTriple, TrustClass,
};
use oms_sdk::{MemorySystem, SdkError, Tool};
pub use recall::{
    DEFAULT_MMR_LAMBDA, DEFAULT_NEAR_DUPLICATE_JACCARD, DEFAULT_TEMPORAL_DECAY_DAYS,
    GRAPH_VOICE_MAX_DEPTH, GRAPH_VOICE_MAX_FRONTIER, POLYPHONIC_RRF_K, PolyphonicVoice, RecallHit,
    RecallOptions, VOICE_MAX_RESULTS, VoiceHit, combine_voices_rrf, fact_voice, fts_voice,
    graph_voice, jaccard_similarity, mmr_rerank, polyphonic_recall, temporal_voice, vector_voice,
};
pub use rewards::{
    RewardEntry, RewardLedger, WILSON_Z_95, conservative_reward_score_bp, reward_rerank_multiplier,
    wilson_lower_bound, wilson_upper_bound,
};
use semver::Version;
pub use tools::{
    DEFAULT_RECALL_TOP_K, DEFAULT_REFLECT_TOP_K, DEFAULT_RETAIN_IMPORTANCE,
    MAX_AUDIT_TRAIL_ENTRIES, MAX_CONTENT_BYTES, MAX_CONTEXT_BYTES, MAX_EVIDENCE_FILE_BYTES,
    MAX_EVIDENCE_PATH_BYTES, MAX_EXTRACTED_RELATIONS, MAX_MEMORY_ENTRY_ID_LEN,
    MAX_MEMORY_QUERY_BYTES, MAX_PREVIEW_BYTES, MAX_RECALL_TOP_K, MAX_REFLECT_BELIEFS,
    MAX_REFLECT_TOP_K, MAX_REFLECT_TRIPLES, MAX_TAG_BYTES, MAX_TAGS, MAX_TOOL_OUTPUT_BYTES,
    MEMORY_EDIT_TOOL_ID, MEMORY_RECALL_TOOL_ID, MEMORY_REFLECT_TOOL_ID, MEMORY_RETAIN_TOOL_ID,
    MEMORY_STORE_HANDLE, MemoryAuditEntry, MemoryEditTool, MemoryEntryId, MemoryRecallTool,
    MemoryReflectTool, MemoryRetainTool, MemoryScope, MemoryScopeFilter, ValidatedEvidence,
    WORKSPACE_ROOT_HANDLE, mnemopi_tools,
};
pub use uri::{
    DEFAULT_URI_LIMIT, MAX_MEMORY_URI_LEN, MAX_URI_LIMIT, MAX_URI_OUTPUT_BYTES, MEMORY_URI_SCHEME,
    MemoryUri, MemoryUriEntry, MemoryUriResource, parse_memory_uri, resolve_memory_uri,
    resolve_memory_uri_for_scope,
};

use crate::recall::recall_with_few_exchanges;

/// Messages of earlier sessions that one prompt gets. Each has at most 2 KiB.
const MAX_RECALLED_EXCHANGES: usize = 5;

/// Target triple of this build. Cargo only tells it to build scripts, and a crate with one needs an
/// extra approval in a static profile.
fn host_target_triple() -> String {
    let system = if cfg!(target_os = "macos") {
        "apple-darwin"
    } else if cfg!(all(windows, target_env = "gnu")) {
        "pc-windows-gnu"
    } else if cfg!(windows) {
        "pc-windows-msvc"
    } else if cfg!(target_env = "musl") {
        "unknown-linux-musl"
    } else {
        "unknown-linux-gnu"
    };
    format!("{}-{system}", std::env::consts::ARCH)
}

/// Pure-Rust Mnemopi cognitive memory system implementing [`oms_sdk::MemorySystem`].
#[derive(Clone)]
pub struct MnemopiMemorySystem {
    store: MnemopiStore,
    identity: ModuleIdentity,
    trust_class: TrustClass,
    default_recall_options: RecallOptions,
    embedding_provider: Arc<dyn EmbeddingProvider>,
}

impl std::fmt::Debug for MnemopiMemorySystem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MnemopiMemorySystem")
            .field("module_id", &self.identity.module_id)
            .field("trust_class", &self.trust_class)
            .field("embedding_provider", &self.embedding_provider.provider_id())
            .finish_non_exhaustive()
    }
}

impl MnemopiMemorySystem {
    /// Deterministic default [`ModuleIdentity`] matching `oms-module.toml`, with the target that
    /// this crate was built for.
    #[expect(
        clippy::expect_used,
        reason = "every identifier is a fixed valid literal, so construction cannot fail"
    )]
    pub fn default_module_identity() -> ModuleIdentity {
        ModuleIdentity {
            store_trust_root_id: StoreTrustRootId::new("local-builtin")
                .expect("static StoreTrustRootId"),
            publisher_id: PublisherId::new("oms-dev").expect("static PublisherId"),
            module_id: ModuleId::new("oms/memory-mnemopi").expect("static ModuleId"),
            version: Version::new(0, 1, 0),
            target_triple: TargetTriple::new(host_target_triple()).expect("static TargetTriple"),
            transport: ModuleTransport::StaticRust,
            artifact_digest: ArtifactDigest::sha256_of(b"oms/memory-mnemopi:0.1.0"),
        }
    }

    /// Open (or create) a file-backed SQLite WAL + FTS5 `MnemopiMemorySystem`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, MnemopiError> {
        Self::open_with_identity(
            path,
            Self::default_module_identity(),
            TrustClass::TrustedStatic,
        )
    }

    /// Open a file-backed `MnemopiMemorySystem` with explicit [`ModuleIdentity`] and [`TrustClass`].
    pub fn open_with_identity(
        path: impl AsRef<Path>,
        identity: ModuleIdentity,
        trust_class: TrustClass,
    ) -> Result<Self, MnemopiError> {
        let store = MnemopiStore::open(path)?;
        Ok(Self {
            store,
            identity,
            trust_class,
            default_recall_options: RecallOptions::default(),
            embedding_provider: Arc::new(HashNgramEmbeddingProvider::default()),
        })
    }

    /// Open an isolated in-memory `MnemopiMemorySystem` for tests and ephemeral runs.
    pub fn open_in_memory() -> Result<Self, MnemopiError> {
        Self::open_in_memory_with_identity(
            Self::default_module_identity(),
            TrustClass::TrustedStatic,
        )
    }

    /// Open an in-memory `MnemopiMemorySystem` with custom [`ModuleIdentity`] and [`TrustClass`].
    pub fn open_in_memory_with_identity(
        identity: ModuleIdentity,
        trust_class: TrustClass,
    ) -> Result<Self, MnemopiError> {
        let store = MnemopiStore::open_in_memory()?;
        Ok(Self {
            store,
            identity,
            trust_class,
            default_recall_options: RecallOptions::default(),
            embedding_provider: Arc::new(HashNgramEmbeddingProvider::default()),
        })
    }

    /// Override default [`RecallOptions`] used by [`MemorySystem::retrieve_contributions`].
    pub fn with_default_recall_options(mut self, options: RecallOptions) -> Self {
        self.default_recall_options = options;
        self
    }

    /// Attach a pluggable dense [`EmbeddingProvider`] (e.g. [`OpenAiCompatibleEmbeddingProvider`]
    /// or [`LocalDenseEmbeddingProvider`]) used by turn hooks, scoped/hybrid recall, and
    /// [`Self::rebuild_embeddings`].
    pub fn with_embedding_provider(mut self, provider: Arc<dyn EmbeddingProvider>) -> Self {
        self.embedding_provider = provider;
        self
    }

    /// Borrow the active [`EmbeddingProvider`].
    pub fn embedding_provider(&self) -> &Arc<dyn EmbeddingProvider> {
        &self.embedding_provider
    }

    /// Insert an episode embedded with the active [`EmbeddingProvider`], persisting its vector
    /// and [`EmbeddingFingerprint`] in SQLite.
    pub async fn insert_episode_embedded(
        &self,
        mut input: NewEpisodeInput,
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
        let (vector, fingerprint) = if let Some(explicit) = input.embedding.take() {
            let normalized = normalize_vector(&explicit).ok_or_else(|| {
                MnemopiError::InvalidArgument(
                    "explicit episode embedding must be non-empty, finite, and non-zero".to_owned(),
                )
            })?;
            let fp = EmbeddingFingerprint::external(normalized.len());
            (normalized, fp)
        } else {
            let vec = self.embedding_provider.embed_one(&input.content).await?;
            let normalized =
                validate_and_normalize_embedding(&vec, self.embedding_provider.dimensions())?;
            (normalized, self.embedding_provider.fingerprint())
        };
        input.embedding = Some(vector);
        let store = self.store.clone();
        tokio::task::spawn_blocking(move || {
            store.insert_episode_with_fingerprint(input, &fingerprint)
        })
        .await
        .map_err(|error| {
            MnemopiError::Internal(format!("insert_episode_embedded task failed: {error}"))
        })?
    }

    /// Borrow the underlying [`MnemopiStore`].
    pub fn store(&self) -> &MnemopiStore {
        &self.store
    }

    /// Build the suite of agent-callable [`oms_sdk::Tool`] wrappers backed by this memory system.
    pub fn tools(
        &self,
        workspace_root: impl Into<PathBuf>,
        default_scope: ExecutionContextScope,
    ) -> Vec<Arc<dyn Tool>> {
        mnemopi_tools(self.store.clone(), workspace_root, default_scope)
    }

    /// Stage an item in `working_memory` awaiting consolidation.
    pub fn retain_working(
        &self,
        input: WorkingMemoryInput,
    ) -> Result<WorkingMemoryItem, MnemopiError> {
        let mut conn = self.store.lock()?;
        retain_working(&mut conn, input)
    }

    /// Promote working memory in `scope` into episodic memory, extracting facts/triples and beliefs.
    pub fn consolidate(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<ConsolidationReport, MnemopiError> {
        self.consolidate_scope_key(&scope_key(scope))
    }

    /// Promote working memory for a raw `scope_key`.
    pub fn consolidate_scope_key(
        &self,
        scope_key: &str,
    ) -> Result<ConsolidationReport, MnemopiError> {
        let mut conn = self.store.lock()?;
        consolidate(&mut conn, scope_key)
    }

    /// Insert an episode directly into `episodic_memory` (indexed in FTS5 and vector storage).
    pub fn insert_episode(&self, input: NewEpisodeInput) -> Result<Episode, MnemopiError> {
        self.store.insert_episode(input)
    }

    /// Fetch an episode by ID.
    pub fn get_episode(&self, episode_id: &str) -> Result<Option<Episode>, MnemopiError> {
        self.store.get_episode(episode_id)
    }

    /// Insert a structured fact linked to `episode_id`.
    pub fn insert_fact(
        &self,
        scope_key: &str,
        episode_id: &str,
        subject: &str,
        predicate: &str,
        object: &str,
        confidence: f64,
    ) -> Result<FactRecord, MnemopiError> {
        self.store.insert_fact(
            scope_key, episode_id, subject, predicate, object, confidence,
        )
    }

    /// Insert an entity triple `(subject, predicate, object)` linked to `episode_id`.
    pub fn insert_triple(
        &self,
        scope_key: &str,
        episode_id: &str,
        subject: &str,
        predicate: &str,
        object: &str,
        weight: f64,
    ) -> Result<TripleRecord, MnemopiError> {
        self.store
            .insert_triple(scope_key, episode_id, subject, predicate, object, weight)
    }

    /// Record a belief observation in `belief_ledger`.
    pub fn observe_belief(
        &self,
        observation: BeliefObservation,
    ) -> Result<BeliefObserveOutcome, MnemopiError> {
        let mut conn = self.store.lock()?;
        BeliefLedger::observe(&mut conn, observation)
    }

    /// List all beliefs for `scope_key`.
    pub fn list_beliefs(&self, scope_key: &str) -> Result<Vec<BeliefRecord>, MnemopiError> {
        let conn = self.store.lock()?;
        BeliefLedger::list_beliefs(&conn, scope_key)
    }

    /// Record a binary reward outcome (`success` / `failure`) for `episode_id`.
    pub fn record_reward(
        &self,
        scope_key: &str,
        episode_id: &str,
        success: bool,
        now_ms: Option<u64>,
    ) -> Result<RewardEntry, MnemopiError> {
        let mut conn = self.store.lock()?;
        RewardLedger::record_outcome(&mut conn, scope_key, episode_id, success, now_ms)
    }

    /// Inspect reward statistics for `episode_id`.
    pub fn get_reward(&self, episode_id: &str) -> Result<Option<RewardEntry>, MnemopiError> {
        let conn = self.store.lock()?;
        RewardLedger::get_entry(&conn, episode_id)
    }

    /// Execute 5-voice Polyphonic Recall within `scope`.
    pub fn recall(
        &self,
        scope: &ExecutionContextScope,
        query: &str,
        options: &RecallOptions,
    ) -> Result<Vec<RecallHit>, MnemopiError> {
        self.recall_scope_key(&scope_key(scope), query, options)
    }

    /// Execute 5-voice Polyphonic Recall within a raw `scope_key`.
    pub fn recall_scope_key(
        &self,
        scope_key: &str,
        query: &str,
        options: &RecallOptions,
    ) -> Result<Vec<RecallHit>, MnemopiError> {
        let mut conn = self.store.lock()?;
        polyphonic_recall(&mut conn, scope_key, query, options)
    }

    /// Synthesize a structured reflection over recalled episodes, active beliefs, and triples.
    pub fn reflect(
        &self,
        scope: &ExecutionContextScope,
        query: &str,
        options: &RecallOptions,
    ) -> Result<ReflectionSummary, MnemopiError> {
        let mut conn = self.store.lock()?;
        reflect(&mut conn, &scope_key(scope), query, options)
    }

    /// Apply an explicit memory edit (`Update | Forget | Invalidate`).
    pub fn edit_memory(&self, op: MemoryEditOp) -> Result<MemoryEditResult, MnemopiError> {
        let mut conn = self.store.lock()?;
        edit_memory(&mut conn, op)
    }

    /// Load contribution payload bytes referenced by a [`PromptContribution::content_ref`].
    pub fn load_contribution_bytes(&self, blob_ref: &BlobRef) -> Result<Vec<u8>, MnemopiError> {
        self.store.load_contribution_bytes(blob_ref)
    }

    /// Load contribution payload bytes strictly within `scope` (enforcing cross-scope isolation).
    pub fn load_contribution_bytes_scoped(
        &self,
        scope: &ExecutionContextScope,
        blob_ref: &BlobRef,
    ) -> Result<Vec<u8>, MnemopiError> {
        self.store.load_contribution_bytes_scoped(scope, blob_ref)
    }

    /// Validate that an incoming `RetentionRecord` is addressed to this memory backend
    /// (`record.module_id == self.identity.module_id`), failing closed on mismatch.
    fn validate_retention_module(&self, record: &RetentionRecord) -> Result<(), SdkError> {
        if record.module_id != self.identity.module_id {
            return Err(SdkError::InvalidArgument(format!(
                "retention record module_id `{}` does not match memory backend `{}`",
                record.module_id, self.identity.module_id
            )));
        }
        Ok(())
    }

    /// Check whether an `idempotency_key` has been retained via [`MemorySystem::retain_exchange`].
    pub fn is_retained(&self, idempotency_key: &IdempotencyKey) -> Result<bool, MnemopiError> {
        self.store.is_retained(idempotency_key)
    }

    /// Count retention log entries recorded for `session_id`.
    pub fn retention_count(&self, session_id: SessionId) -> Result<usize, MnemopiError> {
        self.store.retention_count(session_id)
    }

    /// Check whether `scope` has been hard-deleted via [`MemorySystem::delete_scope`].
    pub fn is_scope_deleted(&self, scope: &ExecutionContextScope) -> Result<bool, MnemopiError> {
        self.store.is_scope_deleted(scope)
    }

    /// Inspect table row counts for `scope`.
    pub fn scope_counts(
        &self,
        scope: &ExecutionContextScope,
    ) -> Result<ScopeTableCounts, MnemopiError> {
        self.store.scope_counts(scope)
    }

    /// Total rows currently indexed in `fts_episodes`.
    pub fn fts_total_count(&self) -> Result<usize, MnemopiError> {
        self.store.fts_total_count()
    }

    fn retrieve_contributions_sync(
        &self,
        session_id: SessionId,
        _branch_id: BranchId,
        query: &str,
        scope: &ExecutionContextScope,
        query_embedding: Option<Vec<f32>>,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let skey = scope_key(scope);
        let options = RecallOptions {
            exclude_session: Some(session_id),
            query_embedding: query_embedding
                .or_else(|| self.default_recall_options.query_embedding.clone()),
            ..self.default_recall_options.clone()
        };
        let hits = {
            let mut conn = self.store.lock()?;
            recall_with_few_exchanges(&mut conn, &skey, query, &options, MAX_RECALLED_EXCHANGES)?
        };

        let mut contributions = Vec::with_capacity(hits.len());
        for hit in hits {
            // RFC-0001 §4.4 Slot 2 invariant: NEVER emit SystemInstructions or ToolDefs!
            let placement = sanitize_memory_placement(hit.episode.placement);
            debug_assert!(matches!(
                placement,
                PromptRegion::TurnLocalRecall | PromptRegion::SessionStartMemory
            ));
            #[expect(
                clippy::cast_possible_truncation,
                reason = "score is checked finite and float-to-int `as` saturates at the i32 range"
            )]
            let priority = if hit.score.is_finite() {
                (hit.score * 10_000.0).round() as i32
            } else {
                0
            };
            contributions.push(PromptContribution {
                module_identity: self.identity.clone(),
                contribution_id: format!("mnemopi:{}", hit.episode.id),
                placement,
                trust_class: self.trust_class,
                priority,
                scope: scope.clone(),
                content_ref: hit.episode.blob_ref.clone(),
                estimated_cost: u64::try_from(hit.episode.content.len()).unwrap_or(u64::MAX),
                provenance: format!("mnemopi:{}:{}:score={:.4}", skey, hit.episode.id, hit.score),
            });
        }
        Ok(contributions)
    }
}

#[async_trait]
impl MemorySystem for MnemopiMemorySystem {
    fn module_identity(&self) -> &ModuleIdentity {
        &self.identity
    }

    async fn retrieve_contributions(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        query: &str,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let uses_default_hash_ngram = self.embedding_provider.provider_id()
            == HASH_NGRAM_PROVIDER_ID
            && self.embedding_provider.dimensions() == DEFAULT_EMBEDDING_DIM;
        let query_embedding = if self.default_recall_options.query_embedding.is_none()
            && !uses_default_hash_ngram
            && !query.trim().is_empty()
        {
            self.embedding_provider
                .embed_one(query)
                .await
                .ok()
                .and_then(|vec| {
                    validate_and_normalize_embedding(&vec, self.embedding_provider.dimensions())
                        .ok()
                })
        } else {
            None
        };
        let mem = self.clone();
        let query = query.to_owned();
        let scope = scope.clone();
        tokio::task::spawn_blocking(move || {
            mem.retrieve_contributions_sync(session_id, branch_id, &query, &scope, query_embedding)
        })
        .await
        .map_err(|error| SdkError::Internal(format!("mnemopi recall task failed: {error}")))?
    }

    /// Store the text of the exchange in `scope`, where [`Self::retrieve_contributions`] finds it
    /// in later sessions. See [`MnemopiStore::record_retention_idempotent_with_payload`] for what
    /// is kept.
    async fn retain_exchange(
        &self,
        record: RetentionRecord,
        payload: &[u8],
        scope: &ExecutionContextScope,
    ) -> Result<(), SdkError> {
        self.validate_retention_module(&record)?;
        let mem = self.clone();
        let payload = payload.to_vec();
        let scope = scope.clone();
        tokio::task::spawn_blocking(move || {
            mem.store
                .record_retention_idempotent_with_payload(&record, &payload, &scope)
                .map(|_| ())
                .map_err(SdkError::from)
        })
        .await
        .map_err(|error| SdkError::Internal(format!("mnemopi retain task failed: {error}")))?
    }

    async fn delete_scope(&self, scope: &ExecutionContextScope) -> Result<(), SdkError> {
        let mem = self.clone();
        let scope = scope.clone();
        tokio::task::spawn_blocking(move || {
            mem.store.delete_scope_hard(&scope).map_err(SdkError::from)
        })
        .await
        .map_err(|error| SdkError::Internal(format!("mnemopi delete_scope task failed: {error}")))?
    }
}
