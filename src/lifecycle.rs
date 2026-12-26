//! High-level live memory lifecycle hooks (`on_turn_completed`, `on_tool_outcome`,
//! `recall_scoped`, `hybrid_recall`) and tagged [`MemoryVisibilityScope`] isolation across
//! project-private and user-global scopes.

mod hooks;
mod scoped_recall;

use std::fmt;

use oms_contracts::{BranchId, ExecutionContextScope, SessionId, TurnId};
use serde::{Deserialize, Serialize};

use crate::{
    MnemopiMemorySystem,
    beliefs::{BeliefAuthority, BeliefObserveOutcome},
    consolidate::{ConsolidationReport, ReflectionSummary},
    db::{DEFAULT_EMBEDDING_DIM, EmbeddingFingerprint, hash_ngram_embed, scope_key},
    embeddings::{HybridRerankConfig, validate_and_normalize_embedding},
    recall::{RecallHit, RecallOptions},
    rewards::RewardEntry,
    tools::MemoryScopeFilter,
};

/// Maximum recalled episode IDs credited/penalized in a single turn or tool hook (`CS-37`).
pub const MAX_HOOK_EPISODE_IDS: usize = 64;

/// Maximum explicit belief claims accepted in a single turn hook (`CS-37`).
pub const MAX_HOOK_BELIEFS: usize = 32;

/// Visibility scope governing tagged read/write/recall isolation across project and global memory.
///
/// Project-private memories are bound to their canonical [`ExecutionContextScope`]
/// (`project:<fingerprint>`) and NEVER leak across unrelated workspaces.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryVisibilityScope {
    /// Strictly bound to the active project/workspace scope.
    #[default]
    Project,
    /// Shared durable cross-project user-global scope (`ExecutionContextScope::UserGlobal`).
    Global,
    /// Combined view over active project + user-global scopes (never sibling projects).
    Combined,
}

impl MemoryVisibilityScope {
    /// Canonical lowercase string label (`"project"`, `"global"`, or `"combined"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Project => "project",
            Self::Global => "global",
            Self::Combined => "combined",
        }
    }

    /// Resolve read/query targets into deduplicated `(tag, scope_key)` pairs.
    ///
    /// Returned tags are always [`Self::Project`] or [`Self::Global`] (never `Combined`).
    pub fn resolve_read_targets(
        self,
        project_scope: &ExecutionContextScope,
    ) -> Vec<(Self, String)> {
        let project_key = scope_key(project_scope);
        let global_key = scope_key(&ExecutionContextScope::UserGlobal);
        match self {
            Self::Project => vec![(Self::Project, project_key)],
            Self::Global => vec![(Self::Global, global_key)],
            Self::Combined => {
                if project_key == global_key {
                    vec![(Self::Global, global_key)]
                } else {
                    vec![(Self::Project, project_key), (Self::Global, global_key)]
                }
            }
        }
    }

    /// Resolve concrete [`ExecutionContextScope`] targets for multi-scope maintenance/erasure.
    pub fn resolve_context_scopes(
        self,
        project_scope: &ExecutionContextScope,
    ) -> Vec<(Self, ExecutionContextScope)> {
        let project_key = scope_key(project_scope);
        let global_scope = ExecutionContextScope::UserGlobal;
        let global_key = scope_key(&global_scope);
        match self {
            Self::Project => vec![(Self::Project, project_scope.clone())],
            Self::Global => vec![(Self::Global, global_scope)],
            Self::Combined => {
                if project_key == global_key {
                    vec![(Self::Global, global_scope)]
                } else {
                    vec![
                        (Self::Project, project_scope.clone()),
                        (Self::Global, global_scope),
                    ]
                }
            }
        }
    }

    /// Resolve the safe write target for turn/tool working memory.
    ///
    /// [`Self::Combined`] writes project-private turn data strictly to `project_scope` so
    /// workspace-local context never leaks into `UserGlobal` unintentionally.
    pub fn resolve_write_target(self, project_scope: &ExecutionContextScope) -> (Self, String) {
        match self {
            Self::Global => (Self::Global, scope_key(&ExecutionContextScope::UserGlobal)),
            Self::Project | Self::Combined => (Self::Project, scope_key(project_scope)),
        }
    }
}

impl fmt::Display for MemoryVisibilityScope {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl From<MemoryVisibilityScope> for MemoryScopeFilter {
    fn from(scope: MemoryVisibilityScope) -> Self {
        match scope {
            MemoryVisibilityScope::Project => Self::Project,
            MemoryVisibilityScope::Global => Self::Global,
            MemoryVisibilityScope::Combined => Self::Both,
        }
    }
}

impl From<MemoryScopeFilter> for MemoryVisibilityScope {
    fn from(filter: MemoryScopeFilter) -> Self {
        match filter {
            MemoryScopeFilter::Project => Self::Project,
            MemoryScopeFilter::Global => Self::Global,
            MemoryScopeFilter::Both => Self::Combined,
        }
    }
}

/// Explicit belief claim observed during a turn or tool lifecycle hook.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnBeliefClaim {
    pub claim_key: String,
    pub stance: String,
    pub authority: BeliefAuthority,
    pub is_correction: bool,
    pub visibility: MemoryVisibilityScope,
}

impl TurnBeliefClaim {
    /// Construct a project-scoped user-authority belief claim.
    pub fn new(claim_key: impl Into<String>, stance: impl Into<String>) -> Self {
        Self {
            claim_key: claim_key.into(),
            stance: stance.into(),
            authority: BeliefAuthority::User,
            is_correction: false,
            visibility: MemoryVisibilityScope::Project,
        }
    }

    /// Override the belief authority (e.g. [`BeliefAuthority::Tool`]).
    pub const fn with_authority(mut self, authority: BeliefAuthority) -> Self {
        self.authority = authority;
        self
    }

    /// Mark this claim as an explicit correction superseding conflicting prior beliefs.
    pub const fn with_correction(mut self, is_correction: bool) -> Self {
        self.is_correction = is_correction;
        self
    }

    /// Tag this belief claim for `Project` or `Global` visibility (`Combined` falls back to
    /// `Project` on write to prevent accidental leakage into `UserGlobal`).
    pub const fn with_visibility(mut self, visibility: MemoryVisibilityScope) -> Self {
        self.visibility = visibility;
        self
    }
}

/// Input to [`MnemopiMemorySystem::on_turn_completed`].
#[derive(Debug, Clone)]
pub struct TurnCompletedHookInput {
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub turn_id: TurnId,
    pub project_scope: ExecutionContextScope,
    pub visibility: MemoryVisibilityScope,
    pub user_message: String,
    pub assistant_message: String,
    pub importance: f64,
    pub recalled_episode_ids: Vec<String>,
    pub turn_succeeded: Option<bool>,
    pub explicit_beliefs: Vec<TurnBeliefClaim>,
    pub auto_consolidate: bool,
    pub synthesize_reflection: bool,
    pub now_ms: Option<u64>,
}

impl TurnCompletedHookInput {
    /// Construct a default project-scoped turn completion hook input with `auto_consolidate = true`.
    pub fn new(
        session_id: SessionId,
        branch_id: BranchId,
        turn_id: TurnId,
        project_scope: ExecutionContextScope,
        user_message: impl Into<String>,
        assistant_message: impl Into<String>,
    ) -> Self {
        Self {
            session_id,
            branch_id,
            turn_id,
            project_scope,
            visibility: MemoryVisibilityScope::Project,
            user_message: user_message.into(),
            assistant_message: assistant_message.into(),
            importance: 0.65,
            recalled_episode_ids: Vec::new(),
            turn_succeeded: None,
            explicit_beliefs: Vec::new(),
            auto_consolidate: true,
            synthesize_reflection: false,
            now_ms: None,
        }
    }
}

/// Result returned by [`MnemopiMemorySystem::on_turn_completed`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnCompletedOutcome {
    pub target_scope_key: String,
    pub visibility: MemoryVisibilityScope,
    pub staged_working_id: Option<String>,
    pub consolidation: Option<ConsolidationReport>,
    pub beliefs_observed: Vec<BeliefObserveOutcome>,
    pub rewards_recorded: Vec<RewardEntry>,
    pub skipped_reward_episode_ids: Vec<String>,
    pub reflection: Option<ReflectionSummary>,
    pub embedding_fingerprint: EmbeddingFingerprint,
}

/// Input to [`MnemopiMemorySystem::on_tool_outcome`].
#[derive(Debug, Clone)]
pub struct ToolOutcomeHookInput {
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub turn_id: TurnId,
    pub project_scope: ExecutionContextScope,
    pub visibility: MemoryVisibilityScope,
    pub tool_id: String,
    pub summary: String,
    pub succeeded: bool,
    pub recalled_episode_ids: Vec<String>,
    pub belief_observation: Option<TurnBeliefClaim>,
    pub retain_as_working: bool,
    pub auto_consolidate: bool,
    pub now_ms: Option<u64>,
}

impl ToolOutcomeHookInput {
    /// Construct a default project-scoped tool outcome hook input.
    pub fn new(
        session_id: SessionId,
        branch_id: BranchId,
        turn_id: TurnId,
        project_scope: ExecutionContextScope,
        tool_id: impl Into<String>,
        succeeded: bool,
    ) -> Self {
        Self {
            session_id,
            branch_id,
            turn_id,
            project_scope,
            visibility: MemoryVisibilityScope::Project,
            tool_id: tool_id.into(),
            summary: String::new(),
            succeeded,
            recalled_episode_ids: Vec::new(),
            belief_observation: None,
            retain_as_working: false,
            auto_consolidate: false,
            now_ms: None,
        }
    }
}

/// Result returned by [`MnemopiMemorySystem::on_tool_outcome`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolOutcomeReport {
    pub tool_id: String,
    pub succeeded: bool,
    pub rewards_recorded: Vec<RewardEntry>,
    pub skipped_episode_ids: Vec<String>,
    pub staged_working_id: Option<String>,
    pub consolidation: Option<ConsolidationReport>,
    pub belief_outcome: Option<BeliefObserveOutcome>,
}

/// Tunable options for [`MnemopiMemorySystem::recall_scoped`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ScopedRecallOptions {
    pub recall: RecallOptions,
    /// Optional dense-cosine + FTS5 BM25 hybrid reranking overlay.
    pub hybrid_rerank: Option<HybridRerankConfig>,
    /// Synthesize a scoped [`ReflectionSummary`] over the authorized visibility scopes.
    pub include_reflection: bool,
    /// Include retained exchange rows (`tier = 'exchange'`). Defaults to `false`.
    pub include_exchanges: bool,
}

/// A recall hit tagged with the concrete [`MemoryVisibilityScope`] (`Project` or `Global`)
/// it originated from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScopedRecallHit {
    pub visibility: MemoryVisibilityScope,
    pub hit: RecallHit,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dense_cosine: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_score: Option<f64>,
}

/// Result returned by [`MnemopiMemorySystem::recall_scoped`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScopedRecallResult {
    pub visibility: MemoryVisibilityScope,
    pub hits: Vec<ScopedRecallHit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reflection: Option<ReflectionSummary>,
    pub embedding_fingerprint: EmbeddingFingerprint,
    pub used_provider_embedding: bool,
}

impl MnemopiMemorySystem {
    /// Embed a single text via the configured [`crate::embeddings::EmbeddingProvider`], falling
    /// back gracefully to deterministic local hash-ngram embedding if the provider fails or
    /// returns an invalid vector so live turn/recall hooks never drop memories or break prompt
    /// assembly.
    async fn embed_text_best_effort(&self, text: &str) -> (Vec<f32>, EmbeddingFingerprint, bool) {
        if text.trim().is_empty() {
            let dim = self.embedding_provider.dimensions();
            return (
                vec![0.0_f32; dim],
                self.embedding_provider.fingerprint(),
                true,
            );
        }
        match self.embedding_provider.embed_one(text).await {
            Ok(vector) => match validate_and_normalize_embedding(
                &vector,
                self.embedding_provider.dimensions(),
            ) {
                Ok(normalized) => (normalized, self.embedding_provider.fingerprint(), true),
                Err(_) => (
                    hash_ngram_embed(text, DEFAULT_EMBEDDING_DIM),
                    EmbeddingFingerprint::hash_ngram(DEFAULT_EMBEDDING_DIM),
                    false,
                ),
            },
            Err(_) => (
                hash_ngram_embed(text, DEFAULT_EMBEDDING_DIM),
                EmbeddingFingerprint::hash_ngram(DEFAULT_EMBEDDING_DIM),
                false,
            ),
        }
    }
}
