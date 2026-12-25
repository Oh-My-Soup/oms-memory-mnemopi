//! Agent-callable [`oms_sdk::Tool`] wrappers over `oms-memory-mnemopi`
//! (`memory_recall`, `memory_retain`, `memory_reflect`, `memory_edit`) ready for direct
//! registration in `oms-next`.

mod edit;
mod evidence;
mod recall;
mod reflect;
mod retain;

use std::{fmt, str::FromStr, sync::Arc};

use oms_contracts::{ConflictFootprint, ExecutionContextScope, ResourceHandleId};
use oms_sdk::{SdkError, Tool};
use serde::{Deserialize, Deserializer, Serialize};

pub(crate) use self::retain::MAX_CONTENT_BYTES;
pub use self::{
    edit::{MEMORY_EDIT_TOOL_ID, MemoryAuditAction, MemoryAuditEntry, MemoryEditTool},
    recall::{MEMORY_RECALL_TOOL_ID, MemoryRecallTool},
    reflect::{MEMORY_REFLECT_TOOL_ID, MemoryReflectTool},
    retain::{MEMORY_RETAIN_TOOL_ID, MemoryRetainTool},
};
use crate::{
    db::{MnemopiError, MnemopiStore, scope_key},
    uri::MemoryUri,
};

/// Host-supplied secret redaction callback applied to model-supplied text before it is persisted
/// in SQLite (`CS-55`).
pub type MemoryRedactor = Arc<dyn Fn(&str) -> String + Send + Sync>;

/// Maximum byte length of a validated [`EpisodeId`].
pub(crate) const MAX_EPISODE_ID_LEN: usize = 256;

/// Maximum query string length in bytes accepted by memory tools and `memory://search`.
pub(crate) const MAX_MEMORY_QUERY_BYTES: usize = 2048;

/// Maximum rendered text output length in bytes returned by memory tools (64 KiB).
pub(crate) const MAX_TOOL_OUTPUT_BYTES: usize = 64 * 1024;

/// Maximum per-entry preview length in bytes inside multi-entry recall and URI summaries.
pub(crate) const MAX_PREVIEW_BYTES: usize = 1024;

/// Default placeholder workspace root handle advertised in static tool capabilities.
pub(crate) const WORKSPACE_ROOT_HANDLE: &str = "workspace-root";

/// Logical conflict-footprint resource handle representing the Mnemopi SQLite store.
pub(crate) const MEMORY_STORE_HANDLE: &str = "mnemopi-memory";

/// Attribution prefix prepended to prompt contribution blobs created via `memory_retain` or
/// updated via `memory_edit`, matching retained exchange provenance framing.
pub(crate) fn assistant_noted_text(content: &str) -> String {
    format!("The assistant noted in an earlier session:\n{content}")
}

/// Concrete project/global scope binding for Mnemopi tools and `memory://` URI readers (`CS-83`).
///
/// When `project` is `None` (for example in a session started outside a workspace such as
/// `$HOME`), project-scoped requests fail closed (`CS-34`) instead of silently falling back to
/// `UserGlobal`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryToolScopes {
    project: Option<ExecutionContextScope>,
}

impl MemoryToolScopes {
    /// Construct a scope binding from a runtime [`ExecutionContextScope`], accepting only
    /// [`ExecutionContextScope::UserGlobal`] (no active project) or
    /// [`ExecutionContextScope::Project`] (`CS-34`).
    ///
    /// Rejects [`ExecutionContextScope::Session`] and [`ExecutionContextScope::Profile`] so
    /// project-scoped tool calls never silently read or write a session- or profile-scoped key.
    pub fn from_context_scope(scope: ExecutionContextScope) -> Result<Self, MnemopiError> {
        match scope {
            ExecutionContextScope::UserGlobal => Ok(Self { project: None }),
            ExecutionContextScope::Project { .. } => Ok(Self {
                project: Some(scope),
            }),
            ExecutionContextScope::Session { .. } | ExecutionContextScope::Profile { .. } => {
                Err(MnemopiError::InvalidArgument(format!(
                    "memory tools require ExecutionContextScope::Project or UserGlobal, got `{}`",
                    scope_key(&scope)
                )))
            }
        }
    }

    /// Borrow the active project scope, if one exists.
    pub fn project_scope(&self) -> Option<&ExecutionContextScope> {
        self.project.as_ref()
    }

    /// Returns `true` when an active non-global project scope is bound.
    pub fn has_project(&self) -> bool {
        self.project.is_some()
    }

    /// Returns `true` iff `episode_scope_key` belongs to the active project scope or `UserGlobal`.
    pub(crate) fn is_accessible(&self, episode_scope_key: &str) -> bool {
        let global_key = scope_key(&ExecutionContextScope::UserGlobal);
        episode_scope_key == global_key
            || self
                .project
                .as_ref()
                .is_some_and(|project_scope| scope_key(project_scope) == episode_scope_key)
    }
}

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

    /// Resolve this logical scope into its canonical SQLite `scope_key`, failing closed if
    /// [`Self::Project`] is requested when no project scope is active (`CS-34`).
    pub fn resolve_scope_key(self, scopes: &MemoryToolScopes) -> Result<String, MnemopiError> {
        match self {
            Self::Project => scopes
                .project_scope()
                .map(scope_key)
                .ok_or_else(|| {
                    MnemopiError::InvalidArgument(
                        "scope `project` is unavailable because no project workspace is active; use `global` instead"
                            .to_owned(),
                    )
                }),
            Self::Global => Ok(scope_key(&ExecutionContextScope::UserGlobal)),
        }
    }
}

impl FromStr for MemoryScope {
    type Err = MnemopiError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "project" => Ok(Self::Project),
            "global" => Ok(Self::Global),
            other => Err(MnemopiError::InvalidArgument(format!(
                "unsupported memory scope `{other}`; expected `project` or `global`"
            ))),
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
    /// Query both the active project scope (if present) and the user-global scope.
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

    /// Expand this filter into concrete `(MemoryScope, scope_key)` targets, failing closed if
    /// [`Self::Project`] is requested when no project scope is active (`CS-34`).
    pub(crate) fn resolve_scope_targets(
        self,
        scopes: &MemoryToolScopes,
    ) -> Result<Vec<(MemoryScope, String)>, MnemopiError> {
        let global_key = scope_key(&ExecutionContextScope::UserGlobal);
        match self {
            Self::Project => {
                let project_key = MemoryScope::Project.resolve_scope_key(scopes)?;
                Ok(vec![(MemoryScope::Project, project_key)])
            }
            Self::Global => Ok(vec![(MemoryScope::Global, global_key)]),
            Self::Both => match scopes.project_scope() {
                Some(project_scope) => Ok(vec![
                    (MemoryScope::Project, scope_key(project_scope)),
                    (MemoryScope::Global, global_key),
                ]),
                None => Ok(vec![(MemoryScope::Global, global_key)]),
            },
        }
    }
}

impl FromStr for MemoryScopeFilter {
    type Err = MnemopiError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "project" => Ok(Self::Project),
            "global" => Ok(Self::Global),
            "both" => Ok(Self::Both),
            other => Err(MnemopiError::InvalidArgument(format!(
                "unsupported search scope `{other}`; expected `project`, `global`, or `both`"
            ))),
        }
    }
}

impl fmt::Display for MemoryScopeFilter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Validated typed identifier for a Mnemopi memory episode (e.g. `ep_...`).
///
/// Rejects empty strings, oversized IDs (`> 256` bytes), whitespace, control characters,
/// path separators (`/`, `\`), parent traversal (`..`), and characters outside
/// `[A-Za-z0-9._:-]`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct EpisodeId(String);

impl EpisodeId {
    /// Validate and construct a typed [`EpisodeId`].
    pub fn new(raw: impl Into<String>) -> Result<Self, MnemopiError> {
        let id = raw.into();
        if id.is_empty() {
            return Err(MnemopiError::InvalidArgument(
                "episode id must not be empty".to_owned(),
            ));
        }
        if id.len() > MAX_EPISODE_ID_LEN {
            return Err(MnemopiError::InvalidArgument(format!(
                "episode id length {} exceeds maximum {MAX_EPISODE_ID_LEN}",
                id.len()
            )));
        }
        if id.contains("..") {
            return Err(MnemopiError::InvalidArgument(
                "episode id must not contain `..`".to_owned(),
            ));
        }
        if !id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b':'))
        {
            return Err(MnemopiError::InvalidArgument(
                "episode id must contain only ASCII [A-Za-z0-9._:-]".to_owned(),
            ));
        }
        Ok(Self(id))
    }

    /// Borrow the validated episode identifier string.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Canonical internal [`MemoryUri::Entry`] address (`memory://entry/<id>`).
    pub fn memory_uri(&self) -> MemoryUri {
        MemoryUri::Entry { id: self.clone() }
    }
}

impl<'de> Deserialize<'de> for EpisodeId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for EpisodeId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Build the full suite of Mnemopi agent-callable [`oms_sdk::Tool`] instances
/// (`memory_recall`, `memory_retain`, `memory_reflect`, `memory_edit`) ready for direct
/// registration in `oms-next`.
pub fn mnemopi_tools(
    store: MnemopiStore,
    scopes: MemoryToolScopes,
    redactor: MemoryRedactor,
) -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(MemoryRecallTool::new(store.clone(), scopes.clone())),
        Arc::new(MemoryRetainTool::new(
            store.clone(),
            scopes.clone(),
            Arc::clone(&redactor),
        )),
        Arc::new(MemoryReflectTool::new(store.clone(), scopes.clone())),
        Arc::new(MemoryEditTool::new(store, scopes, redactor)),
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

/// Validate a non-empty bounded text field, rejecting disallowed control characters (`CS-85`).
pub(crate) fn validate_text_field(
    raw: &str,
    field_name: &str,
    max_bytes: usize,
) -> Result<String, MnemopiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(MnemopiError::InvalidArgument(format!(
            "{field_name} must not be empty"
        )));
    }
    if trimmed.len() > max_bytes {
        return Err(MnemopiError::InvalidArgument(format!(
            "{field_name} length {} exceeds maximum {max_bytes} bytes",
            trimmed.len()
        )));
    }
    if trimmed
        .chars()
        .any(|ch| ch.is_control() && !matches!(ch, '\t' | '\n' | '\r'))
    {
        return Err(MnemopiError::InvalidArgument(format!(
            "{field_name} must not contain control characters"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Validate a non-empty bounded search query.
pub(crate) fn validate_query(raw: &str) -> Result<String, MnemopiError> {
    validate_text_field(raw, "query", MAX_MEMORY_QUERY_BYTES)
}

/// Normalize, validate, and deduplicate optional tag lists with strict `CS-37` bounds.
pub(crate) fn normalize_tags(raw_tags: Option<Vec<String>>) -> Result<Vec<String>, SdkError> {
    let Some(tags) = raw_tags else {
        return Ok(Vec::new());
    };
    if tags.len() > retain::MAX_TAGS {
        return Err(SdkError::InvalidArgument(format!(
            "tags count {} exceeds maximum {}",
            tags.len(),
            retain::MAX_TAGS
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
        if trimmed.chars().any(char::is_control) {
            return Err(SdkError::InvalidArgument(
                "tags must not contain control characters".to_owned(),
            ));
        }
        // Some letters take more bytes in lowercase, and this is the form that is stored.
        let lowered = trimmed.to_lowercase();
        if lowered.len() > retain::MAX_TAG_BYTES {
            return Err(SdkError::InvalidArgument(format!(
                "tag length {} exceeds maximum {} bytes",
                lowered.len(),
                retain::MAX_TAG_BYTES
            )));
        }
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

/// Execute blocking SQLite work off the async executor, honoring cancellation.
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
