//! Stored records: working memory, episodes, facts and triples.

use oms_contracts::{BlobRef, ContentDigest, PromptRegion};
use serde::{Deserialize, Serialize};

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
