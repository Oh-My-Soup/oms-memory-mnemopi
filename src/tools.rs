//! Agent-callable [`oms_sdk::Tool`] wrappers over `oms-memory-mnemopi`
//! (`memory_recall`, `memory_retain`, `memory_reflect`, `memory_edit`) ready for direct
//! registration in `oms-next`.

mod edit;
mod evidence;
mod recall;
mod reflect;
mod retain;

use std::{fmt, path::PathBuf, sync::Arc};

use oms_contracts::{ConflictFootprint, ExecutionContextScope, ResourceHandleId};
use oms_sdk::{SdkError, Tool};
use serde::{Deserialize, Deserializer, Serialize};

pub use self::{
    edit::{MAX_AUDIT_TRAIL_ENTRIES, MEMORY_EDIT_TOOL_ID, MemoryAuditEntry, MemoryEditTool},
    evidence::{MAX_EVIDENCE_FILE_BYTES, MAX_EVIDENCE_PATH_BYTES, ValidatedEvidence},
    recall::{DEFAULT_RECALL_TOP_K, MAX_RECALL_TOP_K, MEMORY_RECALL_TOOL_ID, MemoryRecallTool},
    reflect::{
        DEFAULT_REFLECT_TOP_K, MAX_REFLECT_BELIEFS, MAX_REFLECT_TOP_K, MAX_REFLECT_TRIPLES,
        MEMORY_REFLECT_TOOL_ID, MemoryReflectTool,
    },
    retain::{
        DEFAULT_RETAIN_IMPORTANCE, MAX_CONTENT_BYTES, MAX_CONTEXT_BYTES, MAX_EXTRACTED_RELATIONS,
        MAX_TAG_BYTES, MAX_TAGS, MEMORY_RETAIN_TOOL_ID, MemoryRetainTool,
    },
};
use crate::db::{MnemopiError, MnemopiStore, scope_key};

/// Maximum byte length of a validated [`MemoryEntryId`].
pub const MAX_MEMORY_ENTRY_ID_LEN: usize = 256;

/// Maximum query string length in bytes accepted by memory tools and `memory://search`.
pub const MAX_MEMORY_QUERY_BYTES: usize = 2048;

/// Maximum rendered text output length in bytes returned by memory tools (64 KiB).
pub const MAX_TOOL_OUTPUT_BYTES: usize = 64 * 1024;

/// Maximum per-entry preview length in bytes inside multi-entry recall summaries.
pub const MAX_PREVIEW_BYTES: usize = 1024;

/// Default placeholder workspace root handle advertised in static tool capabilities.
pub const WORKSPACE_ROOT_HANDLE: &str = "workspace-root";

/// Logical conflict-footprint resource handle representing the Mnemopi SQLite store.
pub const MEMORY_STORE_HANDLE: &str = "mnemopi-memory";

/// Target storage scope for mutating memory operations (`project` or `global`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryScope {
    /// Scoped strictly to the active project/workspace context.
    #[default]
    Project,
    /// Shared cross-project durable user-global scope (`ExecutionContextScope::UserGlobal`).
    Global,
}

impl MemoryScope {
    /// Canonical lowercase string label (`"project"` or `"global"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Project => "project",
            Self::Global => "global",
        }
    }

    /// Resolve this logical scope into its concrete [`ExecutionContextScope`].
    pub fn resolve_context_scope(
        self,
        default_scope: &ExecutionContextScope,
    ) -> ExecutionContextScope {
        match self {
            Self::Project => default_scope.clone(),
            Self::Global => ExecutionContextScope::UserGlobal,
        }
    }

    /// Resolve this logical scope into its canonical SQLite `scope_key`.
    pub fn resolve_scope_key(self, default_scope: &ExecutionContextScope) -> String {
        match self {
            Self::Project => scope_key(default_scope),
            Self::Global => scope_key(&ExecutionContextScope::UserGlobal),
        }
    }
}

impl fmt::Display for MemoryScope {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Scope filter for read/query memory operations (`project`, `global`, or `both`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryScopeFilter {
    /// Query only the active project scope.
    Project,
    /// Query only the user-global scope.
    Global,
    /// Query both the active project scope and the user-global scope (deduplicated).
    #[default]
    Both,
}

impl MemoryScopeFilter {
    /// Canonical lowercase string label (`"project"`, `"global"`, or `"both"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Project => "project",
            Self::Global => "global",
            Self::Both => "both",
        }
    }

    /// Expand this filter into deduplicated `(MemoryScope, scope_key)` pairs.
    pub(crate) fn resolve_scope_targets(
        self,
        default_scope: &ExecutionContextScope,
    ) -> Vec<(MemoryScope, String)> {
        let project_key = scope_key(default_scope);
        let global_key = scope_key(&ExecutionContextScope::UserGlobal);
        match self {
            Self::Project => vec![(MemoryScope::Project, project_key)],
            Self::Global => vec![(MemoryScope::Global, global_key)],
            Self::Both => {
                if project_key == global_key {
                    vec![(MemoryScope::Global, global_key)]
                } else {
                    vec![
                        (MemoryScope::Project, project_key),
                        (MemoryScope::Global, global_key),
                    ]
                }
            }
        }
    }
}

impl fmt::Display for MemoryScopeFilter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Validated typed identifier for a Mnemopi memory entry (e.g. `ep_...`).
///
/// Rejects empty strings, oversized IDs (`> 256` bytes), whitespace, control characters,
/// path separators (`/`, `\`), parent traversal (`..`), and characters outside
/// `[A-Za-z0-9._:-]`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct MemoryEntryId(String);

impl MemoryEntryId {
    /// Validate and construct a typed [`MemoryEntryId`].
    pub fn new(raw: impl Into<String>) -> Result<Self, MnemopiError> {
        let id = raw.into();
        if id.is_empty() {
            return Err(MnemopiError::InvalidArgument(
                "memory entry id must not be empty".to_owned(),
            ));
        }
        if id.len() > MAX_MEMORY_ENTRY_ID_LEN {
            return Err(MnemopiError::InvalidArgument(format!(
                "memory entry id length {} exceeds maximum {MAX_MEMORY_ENTRY_ID_LEN}",
                id.len()
            )));
        }
        if id.contains("..") {
            return Err(MnemopiError::InvalidArgument(
                "memory entry id must not contain `..`".to_owned(),
            ));
        }
        if !id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b':'))
        {
            return Err(MnemopiError::InvalidArgument(
                "memory entry id must contain only ASCII [A-Za-z0-9._:-]".to_owned(),
            ));
        }
        Ok(Self(id))
    }

    /// Borrow the validated entry identifier string.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Canonical internal `memory://entry/<id>` URI for this entry.
    pub fn memory_uri(&self) -> String {
        format!("memory://entry/{}", self.0)
    }
}

impl<'de> Deserialize<'de> for MemoryEntryId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for MemoryEntryId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Build the full suite of Mnemopi agent-callable [`oms_sdk::Tool`] instances
/// (`memory_recall`, `memory_retain`, `memory_reflect`, `memory_edit`) ready for direct
/// registration in `oms-next`.
pub fn mnemopi_tools(
    store: MnemopiStore,
    workspace_root: impl Into<PathBuf>,
    default_scope: ExecutionContextScope,
) -> Vec<Arc<dyn Tool>> {
    let workspace_root = workspace_root.into();
    vec![
        Arc::new(MemoryRecallTool::new(store.clone(), default_scope.clone())),
        Arc::new(MemoryRetainTool::new(
            store.clone(),
            workspace_root,
            default_scope.clone(),
        )),
        Arc::new(MemoryReflectTool::new(store.clone(), default_scope.clone())),
        Arc::new(MemoryEditTool::new(store, default_scope)),
    ]
}

#[expect(
    clippy::expect_used,
    reason = "MEMORY_STORE_HANDLE is a constant valid resource handle identifier"
)]
pub(crate) fn memory_store_handle() -> ResourceHandleId {
    ResourceHandleId::new(MEMORY_STORE_HANDLE).expect("static memory store handle must be valid")
}

#[expect(
    clippy::expect_used,
    reason = "WORKSPACE_ROOT_HANDLE is a constant valid resource handle identifier"
)]
pub(crate) fn workspace_root_handle() -> ResourceHandleId {
    ResourceHandleId::new(WORKSPACE_ROOT_HANDLE)
        .expect("static workspace root handle must be valid")
}

pub(crate) fn memory_read_footprint() -> ConflictFootprint {
    ConflictFootprint {
        read_resources: vec![memory_store_handle()],
        ..ConflictFootprint::default()
    }
}

pub(crate) fn memory_write_footprint(reads_workspace: bool) -> ConflictFootprint {
    let read_resources = if reads_workspace {
        vec![workspace_root_handle()]
    } else {
        Vec::new()
    };
    ConflictFootprint {
        read_resources,
        write_resources: vec![memory_store_handle()],
        ..ConflictFootprint::default()
    }
}

pub(crate) fn memory_edit_footprint() -> ConflictFootprint {
    ConflictFootprint {
        read_resources: vec![memory_store_handle()],
        write_resources: vec![memory_store_handle()],
        ..ConflictFootprint::default()
    }
}

/// Normalize, validate, and deduplicate optional tag lists with strict `CS-37` bounds.
pub(crate) fn normalize_tags(raw_tags: Option<Vec<String>>) -> Result<Vec<String>, SdkError> {
    let Some(tags) = raw_tags else {
        return Ok(Vec::new());
    };
    if tags.len() > MAX_TAGS {
        return Err(SdkError::InvalidArgument(format!(
            "tags count {} exceeds maximum {MAX_TAGS}",
            tags.len()
        )));
    }
    let mut normalized = Vec::with_capacity(tags.len());
    for raw_tag in tags {
        let trimmed = raw_tag.trim();
        if trimmed.is_empty() {
            return Err(SdkError::InvalidArgument(
                "tags must not contain empty strings".to_owned(),
            ));
        }
        if trimmed.len() > MAX_TAG_BYTES {
            return Err(SdkError::InvalidArgument(format!(
                "tag length {} exceeds maximum {MAX_TAG_BYTES} bytes",
                trimmed.len()
            )));
        }
        if trimmed.chars().any(char::is_control) {
            return Err(SdkError::InvalidArgument(
                "tags must not contain control characters".to_owned(),
            ));
        }
        let lowered = trimmed.to_lowercase();
        if !normalized.contains(&lowered) {
            normalized.push(lowered);
        }
    }
    Ok(normalized)
}

/// Extract normalized lowercase tags stored in `metadata["tags"]`.
pub(crate) fn extract_episode_tags(metadata: &serde_json::Value) -> Vec<String> {
    metadata
        .get("tags")
        .and_then(serde_json::Value::as_array)
        .map_or_default(|items| {
            items
                .iter()
                .filter_map(serde_json::Value::as_str)
                .map(|tag| tag.trim().to_lowercase())
                .filter(|tag| !tag.is_empty())
                .collect()
        })
}

/// Validate a non-empty bounded search query.
pub(crate) fn validate_query(raw: &str) -> Result<String, SdkError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SdkError::InvalidArgument(
            "query must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > MAX_MEMORY_QUERY_BYTES {
        return Err(SdkError::InvalidArgument(format!(
            "query length {} exceeds maximum {MAX_MEMORY_QUERY_BYTES} bytes",
            trimmed.len()
        )));
    }
    if trimmed
        .chars()
        .any(|ch| ch.is_control() && !matches!(ch, '\t' | '\n' | '\r'))
    {
        return Err(SdkError::InvalidArgument(
            "query must not contain control characters".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Truncate UTF-8 text safely at a character boundary so the output never exceeds `max_bytes`.
pub(crate) fn truncate_utf8_bytes(text: &str, max_bytes: usize, suffix: &str) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_owned(), false);
    }
    let budget = max_bytes.saturating_sub(suffix.len());
    let cut = text.floor_char_boundary(budget);
    let head = text.get(..cut).unwrap_or_default();
    (format!("{head}{suffix}"), true)
}

/// Execute blocking SQLite/filesystem work off the async executor, honoring cancellation.
///
/// The [`oms_sdk::CancelSignal`] is passed into `work` so mutating tools check cancellation
/// *before* committing SQLite transactions and never discard an already-committed mutation.
pub(crate) async fn run_blocking_tool<T, F>(
    cancel: oms_sdk::CancelSignal,
    work: F,
) -> Result<T, SdkError>
where
    T: Send + 'static,
    F: FnOnce(&oms_sdk::CancelSignal) -> Result<T, SdkError> + Send + 'static,
{
    if cancel.is_cancelled() {
        return Err(SdkError::Cancelled(
            "memory tool cancelled before execution".to_owned(),
        ));
    }
    tokio::task::spawn_blocking(move || {
        if cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "memory tool cancelled before execution".to_owned(),
            ));
        }
        work(&cancel)
    })
    .await
    .map_err(|error| SdkError::Internal(format!("mnemopi tool task failed: {error}")))?
}

#[cfg(test)]
mod tests {
    use oms_sdk::CancelSignal;

    use super::*;

    #[tokio::test]
    async fn run_blocking_tool_preserves_result_when_cancelled_after_work_commits() {
        let (cancel_tx, cancel_signal) = CancelSignal::channel();
        let outcome = run_blocking_tool(cancel_signal, move |_cancel| {
            // Simulate a late cancel arriving after SQLite commit has already completed.
            assert!(cancel_tx.send(true).is_ok());
            Ok("committed")
        })
        .await;
        assert_eq!(
            outcome.expect("committed result must not be discarded"),
            "committed"
        );
    }
}
