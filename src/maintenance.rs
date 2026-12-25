//! `/memory` maintenance operations for [`MnemopiMemorySystem`]:
//! `view`, `stats`, `diagnose`, `queue_status`, `sync`, `clear` (preserving hard
//! WAL-truncated erasure), and `rebuild_embeddings`.

mod inspect;
mod sync_rebuild;

use std::collections::BTreeMap;

use oms_contracts::ExecutionContextScope;
use oms_sdk::CancelSignal;
use serde::{Deserialize, Serialize};

use crate::{
    MnemopiMemorySystem,
    beliefs::{BeliefRecord, EpisodeBeliefStatus},
    consolidate::ConsolidationReport,
    db::{EmbeddingFingerprint, MnemopiError, ScopeTableCounts, scope_key},
    embeddings::DEFAULT_EMBEDDING_BATCH_SIZE,
    lifecycle::MemoryVisibilityScope,
};

/// Default entry count shown by `/memory view`.
pub const DEFAULT_VIEW_LIMIT: usize = 20;

/// Hard upper bound on entries returned by `/memory view` (`CS-37`).
pub const MAX_VIEW_LIMIT: usize = 100;

/// Hard upper bound on active beliefs included in `/memory view` (`CS-37`).
pub const MAX_VIEW_BELIEFS: usize = 64;

/// Hard upper bound on rendered markdown bytes produced by `/memory view` (`CS-37`).
pub const MAX_MAINTENANCE_OUTPUT_BYTES: usize = 64 * 1024;

/// Hard upper bound on diagnostic issues collected in a single [`MnemopiDiagnosticsReport`] (`CS-37`).
pub const MAX_DIAGNOSE_ISSUES: usize = 1_024;

/// Hard upper bound on per-scope pending breakdown entries in [`MemoryQueueStatus`] (`CS-37`).
pub const MAX_QUEUE_SCOPES: usize = 256;

/// Single memory row summarized by `/memory view`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryViewEntry {
    pub id: String,
    pub uri: String,
    pub visibility: MemoryVisibilityScope,
    pub scope_key: String,
    pub content_preview: String,
    pub tier: String,
    pub importance: f64,
    pub created_at_ms: u64,
    pub last_accessed_ms: u64,
    pub access_count: u64,
    pub belief_status: EpisodeBeliefStatus,
    pub embedding_model: String,
    pub embedding_dim: usize,
    pub reward_successes: u64,
    pub reward_trials: u64,
}

/// Summary document returned by [`MnemopiMemorySystem::view`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryViewReport {
    pub visibility: MemoryVisibilityScope,
    pub scopes_queried: Vec<String>,
    pub entries: Vec<MemoryViewEntry>,
    pub active_beliefs: Vec<BeliefRecord>,
    pub pending_working_count: usize,
    pub rendered_markdown: String,
    pub truncated: bool,
}

/// Consistent WAL point-in-time storage, belief, reward, and embedding statistics returned
/// by [`MnemopiMemorySystem::stats`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MnemopiStatsReport {
    pub total_working_memory: u64,
    pub pending_working_memory: u64,
    pub consolidated_working_memory: u64,
    pub total_episodes: u64,
    pub active_episodes: u64,
    pub forgotten_episodes: u64,
    pub invalidated_episodes: u64,
    pub fts_indexed_episodes: u64,
    pub facts_count: u64,
    pub triples_count: u64,
    pub beliefs_total: u64,
    pub beliefs_active: u64,
    pub beliefs_contradicted: u64,
    pub beliefs_superseded: u64,
    pub reward_entries: u64,
    pub contribution_blobs: u64,
    pub contribution_blob_bytes: u64,
    pub retention_log_count: u64,
    pub deleted_scopes_count: u64,
    pub distinct_scopes: u64,
    pub active_embedding: Option<EmbeddingFingerprint>,
    pub configured_embedding: EmbeddingFingerprint,
    pub stale_embedding_episodes: u64,
    pub sqlite_page_count: u64,
    pub sqlite_freelist_count: u64,
    pub journal_mode: String,
}

/// Read-only integrity, FTS5 parity, belief invariant, and embedding consistency report
/// returned by [`MnemopiMemorySystem::diagnose`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MnemopiDiagnosticsReport {
    pub healthy: bool,
    pub integrity_ok: bool,
    pub embedding_rebuild_needed: bool,
    pub missing_schema_items: usize,
    pub duplicate_active_belief_slots: usize,
    pub corrupt_blobs: Vec<String>,
    pub orphaned_blobs: usize,
    pub missing_fts_episodes: usize,
    pub orphan_fts_episodes: usize,
    pub mismatched_embedding_episodes: usize,
    pub issues: Vec<String>,
}

impl MnemopiDiagnosticsReport {
    /// Returns `true` when all required tables and embedding metadata columns exist.
    pub const fn schema_ok(&self) -> bool {
        self.missing_schema_items == 0
    }

    /// Returns `true` when `fts_episodes` matches all active episodes with zero orphans.
    pub const fn fts_in_sync(&self) -> bool {
        self.missing_fts_episodes == 0 && self.orphan_fts_episodes == 0
    }

    /// Returns `true` when every `(scope_key, claim_key)` has at most one `Active` belief.
    pub const fn belief_invariants_ok(&self) -> bool {
        self.duplicate_active_belief_slots == 0
    }

    /// Returns `true` when persisted embedding metadata and all active vectors match the active
    /// embedding provider.
    pub const fn embedding_index_in_sync(&self) -> bool {
        !self.embedding_rebuild_needed
    }
}

/// Pending consolidation and embedding re-index queue status returned by
/// [`MnemopiMemorySystem::queue_status`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryQueueStatus {
    pub pending_working_items: usize,
    pub pending_by_scope: BTreeMap<String, usize>,
    pub oldest_pending_created_at_ms: Option<u64>,
    pub stale_embedding_episodes: usize,
    pub active_embedding_fingerprint: EmbeddingFingerprint,
    pub stored_embedding_fingerprint: Option<EmbeddingFingerprint>,
    pub rebuild_recommended: bool,
}

/// Summary returned by [`MnemopiMemorySystem::sync`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySyncReport {
    pub scopes_synced: Vec<String>,
    pub consolidation_reports: BTreeMap<String, ConsolidationReport>,
    pub total_promoted_episodes: usize,
    pub total_extracted_facts: usize,
    pub total_extracted_triples: usize,
    pub total_beliefs_recorded: usize,
    pub total_contradictions_detected: usize,
    pub episodes_reembedded: usize,
    pub fts_entries_repaired: usize,
}

/// Summary returned by [`MnemopiMemorySystem::clear`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryClearReport {
    pub visibility: MemoryVisibilityScope,
    pub cleared_scopes: Vec<String>,
    pub removed_counts: BTreeMap<String, ScopeTableCounts>,
    pub wal_truncated: bool,
}

/// Options controlling [`MnemopiMemorySystem::rebuild_embeddings_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebuildEmbeddingsOptions {
    /// Optional `(project_scope, visibility)` filter. `None` rebuilds every active episode in the database.
    pub scope_filter: Option<(ExecutionContextScope, MemoryVisibilityScope)>,
    /// When `true`, re-embeds every matching active episode even if its fingerprint already matches.
    pub force: bool,
    /// Batch size passed to [`crate::embeddings::EmbeddingProvider::embed_batch_cancellable`]
    /// (clamped to `1..=crate::embeddings::MAX_EMBEDDING_BATCH_SIZE`).
    pub batch_size: usize,
}

impl Default for RebuildEmbeddingsOptions {
    fn default() -> Self {
        Self {
            scope_filter: None,
            force: false,
            batch_size: DEFAULT_EMBEDDING_BATCH_SIZE,
        }
    }
}

/// Summary returned by [`MnemopiMemorySystem::rebuild_embeddings`] and
/// [`MnemopiMemorySystem::rebuild_embeddings_with_options`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingRebuildReport {
    pub previous_fingerprint: Option<EmbeddingFingerprint>,
    pub active_fingerprint: EmbeddingFingerprint,
    pub model_changed: bool,
    pub dimension_changed: bool,
    pub episodes_scanned: usize,
    pub episodes_reembedded: usize,
    pub episodes_skipped: usize,
    pub batches_executed: usize,
}

/// Structured `/memory` maintenance operation dispatched by [`MnemopiMemorySystem::run_maintenance`].
#[derive(Debug, Clone)]
pub enum MemoryMaintenanceOp {
    View {
        project_scope: ExecutionContextScope,
        visibility: MemoryVisibilityScope,
        limit: usize,
    },
    Stats,
    Diagnose,
    /// Inspect pending consolidation and embedding re-index queues.
    ///
    /// - `(Some(project_scope), visibility)` inspects only the scope(s) resolved for
    ///   `(project_scope, visibility)`.
    /// - `(None, MemoryVisibilityScope::Global)` inspects strictly
    ///   [`ExecutionContextScope::UserGlobal`] (`"user:global"`).
    /// - `(None, MemoryVisibilityScope::Project)` fails closed with
    ///   [`MnemopiError::InvalidArgument`].
    /// - `(None, MemoryVisibilityScope::Combined)` runs an explicit unfiltered database-wide scan.
    QueueStatus {
        project_scope: Option<ExecutionContextScope>,
        visibility: MemoryVisibilityScope,
    },
    Sync {
        project_scope: ExecutionContextScope,
        visibility: MemoryVisibilityScope,
    },
    Clear {
        project_scope: ExecutionContextScope,
        visibility: MemoryVisibilityScope,
    },
    RebuildEmbeddings {
        options: RebuildEmbeddingsOptions,
    },
}

/// Typed result union returned by [`MnemopiMemorySystem::run_maintenance`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum MemoryMaintenanceResult {
    View(MemoryViewReport),
    Stats(MnemopiStatsReport),
    Diagnose(MnemopiDiagnosticsReport),
    QueueStatus(MemoryQueueStatus),
    Sync(MemorySyncReport),
    Clear(MemoryClearReport),
    RebuildEmbeddings(EmbeddingRebuildReport),
}

impl MnemopiMemorySystem {
    /// Execute a `/memory` maintenance operation (`view`, `stats`, `diagnose`, `queue_status`,
    /// `sync`, `clear`, or `rebuild_embeddings`).
    pub async fn run_maintenance(
        &self,
        op: MemoryMaintenanceOp,
        cancel: &CancelSignal,
    ) -> Result<MemoryMaintenanceResult, MnemopiError> {
        if cancel.is_cancelled() {
            return Err(MnemopiError::Internal(
                "memory maintenance operation cancelled".to_owned(),
            ));
        }
        match op {
            MemoryMaintenanceOp::View {
                project_scope,
                visibility,
                limit,
            } => {
                let mem = self.clone();
                let report = tokio::task::spawn_blocking(move || {
                    mem.view(&project_scope, visibility, limit)
                })
                .await
                .map_err(|error| {
                    MnemopiError::Internal(format!("memory view task failed: {error}"))
                })??;
                Ok(MemoryMaintenanceResult::View(report))
            }
            MemoryMaintenanceOp::Stats => {
                let mem = self.clone();
                let report = tokio::task::spawn_blocking(move || mem.stats())
                    .await
                    .map_err(|error| {
                        MnemopiError::Internal(format!("memory stats task failed: {error}"))
                    })??;
                Ok(MemoryMaintenanceResult::Stats(report))
            }
            MemoryMaintenanceOp::Diagnose => {
                let mem = self.clone();
                let report = tokio::task::spawn_blocking(move || mem.diagnose())
                    .await
                    .map_err(|error| {
                        MnemopiError::Internal(format!("memory diagnose task failed: {error}"))
                    })??;
                Ok(MemoryMaintenanceResult::Diagnose(report))
            }
            MemoryMaintenanceOp::QueueStatus {
                project_scope,
                visibility,
            } => {
                let mem = self.clone();
                let report = tokio::task::spawn_blocking(move || {
                    mem.queue_status(project_scope.as_ref(), visibility)
                })
                .await
                .map_err(|error| {
                    MnemopiError::Internal(format!("memory queue_status task failed: {error}"))
                })??;
                Ok(MemoryMaintenanceResult::QueueStatus(report))
            }
            MemoryMaintenanceOp::Sync {
                project_scope,
                visibility,
            } => Ok(MemoryMaintenanceResult::Sync(
                self.sync_cancellable(&project_scope, visibility, cancel)
                    .await?,
            )),
            MemoryMaintenanceOp::Clear {
                project_scope,
                visibility,
            } => Ok(MemoryMaintenanceResult::Clear(
                self.clear(&project_scope, visibility).await?,
            )),
            MemoryMaintenanceOp::RebuildEmbeddings { options } => {
                Ok(MemoryMaintenanceResult::RebuildEmbeddings(
                    self.rebuild_embeddings_with_options(&options, cancel)
                        .await?,
                ))
            }
        }
    }

    /// `/memory clear`: hard-delete all rows across every table (including `fts_episodes`) for
    /// `(project_scope, visibility)` and truncate the SQLite WAL so deleted bytes do not linger.
    ///
    /// Strictly isolated: sibling project scopes are never touched.
    pub async fn clear(
        &self,
        project_scope: &ExecutionContextScope,
        visibility: MemoryVisibilityScope,
    ) -> Result<MemoryClearReport, MnemopiError> {
        let targets = visibility.resolve_context_scopes(project_scope);
        let store = self.store.clone();

        tokio::task::spawn_blocking(move || {
            let mut cleared_scopes = Vec::with_capacity(targets.len());
            let mut removed_counts = BTreeMap::new();
            for (_, scope) in targets {
                let skey = scope_key(&scope);
                let before = store.scope_counts(&scope)?;
                store.delete_scope_hard(&scope)?;
                removed_counts.insert(skey.clone(), before);
                cleared_scopes.push(skey);
            }
            Ok(MemoryClearReport {
                visibility,
                cleared_scopes,
                removed_counts,
                wal_truncated: true,
            })
        })
        .await
        .map_err(|error| MnemopiError::Internal(format!("memory clear task failed: {error}")))?
    }
}
