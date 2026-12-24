//! Internal `memory://` URI parser and bounded reader.
//!
//! Supported URI forms (strictly validated, fail-closed on malformed syntax or traversal):
//! - `memory://entry/<id>` — read a single non-forgotten memory entry with metadata header.
//! - `memory://scope/<project|global>/recent[?limit=<1..=25>]` — list recent active entries.
//! - `memory://search?q=<query>[&scope=<project|global|both>][&limit=<1..=25>]` — polyphonic search.

use oms_contracts::ExecutionContextScope;
use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::{
    db::{
        EXCHANGE_TIER, Episode, MnemopiError, MnemopiStore, get_episode_conn, map_episode_row,
        scope_key,
    },
    recall::{RecallOptions, recall_with_few_exchanges},
    tools::{
        MAX_MEMORY_QUERY_BYTES, MAX_PREVIEW_BYTES, MemoryEntryId, MemoryScope, MemoryScopeFilter,
        truncate_utf8_bytes,
    },
};

/// Required URI scheme prefix for internal memory addresses.
pub const MEMORY_URI_SCHEME: &str = "memory://";

/// Maximum accepted length in bytes of a `memory://` URI string (`CS-37`).
pub const MAX_MEMORY_URI_LEN: usize = 2048;

/// Default result count returned by `recent` and `search` URIs when `limit` is omitted.
pub const DEFAULT_URI_LIMIT: usize = 10;

/// Hard upper bound on entries returned by any `memory://` URI (`CS-37`).
pub const MAX_URI_LIMIT: usize = 25;

/// Hard upper bound on rendered markdown output bytes returned by `resolve_memory_uri` (`CS-37`).
pub const MAX_URI_OUTPUT_BYTES: usize = 64 * 1024;

/// Maximum distinct scope keys scanned by an unscoped `memory://search` query (`CS-37`).
const MAX_SCOPES_PER_UNSCOPED_SEARCH: usize = 32;

/// Parsed, strictly validated internal `memory://` URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryUri {
    /// `memory://entry/<id>`
    Entry { id: MemoryEntryId },
    /// `memory://scope/<project|global>/recent[?limit=N]`
    ScopeRecent { scope: MemoryScope, limit: usize },
    /// `memory://search?q=...[&scope=project|global|both][&limit=N]`
    Search {
        query: String,
        scope: MemoryScopeFilter,
        limit: usize,
    },
}

/// Structured entry metadata returned alongside rendered `memory://` markdown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryUriEntry {
    pub id: MemoryEntryId,
    pub uri: String,
    pub scope_key: String,
    pub content: String,
    pub tier: String,
    pub importance: f64,
    pub created_at_ms: u64,
    pub last_accessed_ms: u64,
    pub access_count: u64,
    pub invalidated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    pub metadata: serde_json::Value,
}

/// Bounded resource document returned by [`resolve_memory_uri`] and [`resolve_memory_uri_for_scope`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryUriResource {
    pub uri: String,
    pub content_type: String,
    pub text: String,
    pub entries: Vec<MemoryUriEntry>,
    pub truncated: bool,
}

/// Parse and strictly validate a `memory://` URI without performing any I/O.
pub fn parse_memory_uri(uri: &str) -> Result<MemoryUri, MnemopiError> {
    if uri.is_empty() {
        return Err(MnemopiError::InvalidArgument(
            "memory URI must not be empty".to_owned(),
        ));
    }
    if uri.len() > MAX_MEMORY_URI_LEN {
        return Err(MnemopiError::InvalidArgument(format!(
            "memory URI length {} exceeds maximum {MAX_MEMORY_URI_LEN} bytes",
            uri.len()
        )));
    }
    if uri.bytes().any(|byte| byte <= 0x1F || byte == 0x7F) {
        return Err(MnemopiError::InvalidArgument(
            "memory URI must not contain control characters".to_owned(),
        ));
    }
    if uri.contains('\\') || uri.contains('#') {
        return Err(MnemopiError::InvalidArgument(
            "memory URI must not contain backslashes or fragments".to_owned(),
        ));
    }

    let rest = uri.strip_prefix(MEMORY_URI_SCHEME).ok_or_else(|| {
        MnemopiError::InvalidArgument(format!(
            "unsupported URI scheme; expected `{MEMORY_URI_SCHEME}`"
        ))
    })?;

    let (authority_and_path, query_opt) = match rest.split_once('?') {
        Some((before, after)) => (before, Some(after)),
        None => (rest, None),
    };

    if authority_and_path.chars().any(char::is_whitespace) {
        return Err(MnemopiError::InvalidArgument(
            "memory URI path must not contain whitespace".to_owned(),
        ));
    }

    let (host, path_opt) = match authority_and_path.split_once('/') {
        Some((host_part, path_part)) => (host_part, Some(path_part)),
        None => (authority_and_path, None),
    };

    if host.is_empty() || host.contains('@') || host.contains(':') {
        return Err(MnemopiError::InvalidArgument(
            "memory URI must specify a plain host (`entry`, `scope`, or `search`)".to_owned(),
        ));
    }

    match host {
        "entry" => {
            if query_opt.is_some() {
                return Err(MnemopiError::InvalidArgument(
                    "memory://entry/<id> does not accept query parameters".to_owned(),
                ));
            }
            let raw_id = path_opt.ok_or_else(|| {
                MnemopiError::InvalidArgument(
                    "memory://entry URI requires an entry id (`memory://entry/<id>`)".to_owned(),
                )
            })?;
            if raw_id.is_empty() || raw_id.contains('/') {
                return Err(MnemopiError::InvalidArgument(
                    "memory://entry/<id> requires a single entry id segment".to_owned(),
                ));
            }
            let id = MemoryEntryId::new(raw_id)?;
            Ok(MemoryUri::Entry { id })
        }
        "scope" => {
            let path = path_opt.ok_or_else(|| {
                MnemopiError::InvalidArgument(
                    "memory://scope URI requires `<project|global>/recent`".to_owned(),
                )
            })?;
            let segments: Vec<&str> = path.split('/').collect();
            let (scope_seg, action_seg) = match segments.as_slice() {
                [first, second] => (*first, *second),
                _ => {
                    return Err(MnemopiError::InvalidArgument(
                        "memory://scope URI must have exact form `memory://scope/<project|global>/recent`"
                            .to_owned(),
                    ));
                }
            };
            let scope = parse_scope_segment(scope_seg)?;
            if action_seg != "recent" {
                return Err(MnemopiError::InvalidArgument(format!(
                    "unsupported memory://scope view `{action_seg}`; expected `recent`"
                )));
            }
            let limit = parse_recent_query(query_opt)?;
            Ok(MemoryUri::ScopeRecent { scope, limit })
        }
        "search" => {
            if let Some(path) = path_opt {
                if !path.is_empty() {
                    return Err(MnemopiError::InvalidArgument(
                        "memory://search does not accept extra path segments".to_owned(),
                    ));
                }
            }
            let raw_query = query_opt.ok_or_else(|| {
                MnemopiError::InvalidArgument(
                    "memory://search requires a `?q=...` query parameter".to_owned(),
                )
            })?;
            let (query, scope, limit) = parse_search_query(raw_query)?;
            Ok(MemoryUri::Search {
                query,
                scope,
                limit,
            })
        }
        other => Err(MnemopiError::InvalidArgument(format!(
            "unsupported memory:// route `{other}`; expected `entry`, `scope`, or `search`"
        ))),
    }
}

fn parse_scope_segment(raw: &str) -> Result<MemoryScope, MnemopiError> {
    match raw {
        "project" => Ok(MemoryScope::Project),
        "global" => Ok(MemoryScope::Global),
        other => Err(MnemopiError::InvalidArgument(format!(
            "unsupported memory scope `{other}`; expected `project` or `global`"
        ))),
    }
}

fn parse_scope_filter(raw: &str) -> Result<MemoryScopeFilter, MnemopiError> {
    match raw {
        "project" => Ok(MemoryScopeFilter::Project),
        "global" => Ok(MemoryScopeFilter::Global),
        "both" => Ok(MemoryScopeFilter::Both),
        other => Err(MnemopiError::InvalidArgument(format!(
            "unsupported search scope `{other}`; expected `project`, `global`, or `both`"
        ))),
    }
}

fn parse_limit(raw: &str) -> Result<usize, MnemopiError> {
    let parsed: usize = raw.parse().map_err(|_| {
        MnemopiError::InvalidArgument(format!(
            "invalid limit `{raw}`; expected integer 1..={MAX_URI_LIMIT}"
        ))
    })?;
    if parsed == 0 || parsed > MAX_URI_LIMIT {
        return Err(MnemopiError::InvalidArgument(format!(
            "limit {parsed} out of bounds; expected 1..={MAX_URI_LIMIT}"
        )));
    }
    Ok(parsed)
}

fn parse_recent_query(query_opt: Option<&str>) -> Result<usize, MnemopiError> {
    let Some(raw_query) = query_opt else {
        return Ok(DEFAULT_URI_LIMIT);
    };
    if raw_query.is_empty() {
        return Err(MnemopiError::InvalidArgument(
            "empty query string is not permitted".to_owned(),
        ));
    }
    let mut limit: Option<usize> = None;
    for pair in raw_query.split('&') {
        let (key, value) = pair.split_once('=').ok_or_else(|| {
            MnemopiError::InvalidArgument(format!("malformed query parameter `{pair}`"))
        })?;
        if key != "limit" {
            return Err(MnemopiError::InvalidArgument(format!(
                "unsupported query parameter `{key}` on memory://scope/.../recent"
            )));
        }
        if limit.is_some() {
            return Err(MnemopiError::InvalidArgument(
                "duplicate `limit` query parameter".to_owned(),
            ));
        }
        limit = Some(parse_limit(value)?);
    }
    Ok(limit.unwrap_or(DEFAULT_URI_LIMIT))
}

fn parse_search_query(raw_query: &str) -> Result<(String, MemoryScopeFilter, usize), MnemopiError> {
    if raw_query.is_empty() {
        return Err(MnemopiError::InvalidArgument(
            "memory://search requires a non-empty `q` parameter".to_owned(),
        ));
    }
    let mut query_text: Option<String> = None;
    let mut scope: Option<MemoryScopeFilter> = None;
    let mut limit: Option<usize> = None;

    for pair in raw_query.split('&') {
        let (key, value) = pair.split_once('=').ok_or_else(|| {
            MnemopiError::InvalidArgument(format!("malformed query parameter `{pair}`"))
        })?;
        match key {
            "q" => {
                if query_text.is_some() {
                    return Err(MnemopiError::InvalidArgument(
                        "duplicate `q` query parameter".to_owned(),
                    ));
                }
                let decoded = percent_decode_query_value(value)?;
                let trimmed = decoded.trim();
                if trimmed.is_empty() {
                    return Err(MnemopiError::InvalidArgument(
                        "search parameter `q` must not be empty".to_owned(),
                    ));
                }
                if trimmed.len() > MAX_MEMORY_QUERY_BYTES {
                    return Err(MnemopiError::InvalidArgument(format!(
                        "search query length {} exceeds maximum {MAX_MEMORY_QUERY_BYTES} bytes",
                        trimmed.len()
                    )));
                }
                if trimmed
                    .chars()
                    .any(|ch| ch.is_control() && !matches!(ch, '\t' | '\n' | '\r'))
                {
                    return Err(MnemopiError::InvalidArgument(
                        "search query must not contain control characters".to_owned(),
                    ));
                }
                query_text = Some(trimmed.to_owned());
            }
            "scope" => {
                if scope.is_some() {
                    return Err(MnemopiError::InvalidArgument(
                        "duplicate `scope` query parameter".to_owned(),
                    ));
                }
                scope = Some(parse_scope_filter(value)?);
            }
            "limit" => {
                if limit.is_some() {
                    return Err(MnemopiError::InvalidArgument(
                        "duplicate `limit` query parameter".to_owned(),
                    ));
                }
                limit = Some(parse_limit(value)?);
            }
            other => {
                return Err(MnemopiError::InvalidArgument(format!(
                    "unsupported query parameter `{other}` on memory://search"
                )));
            }
        }
    }

    let query = query_text.ok_or_else(|| {
        MnemopiError::InvalidArgument("memory://search requires a `q` query parameter".to_owned())
    })?;
    Ok((
        query,
        scope.unwrap_or(MemoryScopeFilter::Both),
        limit.unwrap_or(DEFAULT_URI_LIMIT),
    ))
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_query_value(raw: &str) -> Result<String, MnemopiError> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut idx = 0_usize;
    while let Some(&byte) = bytes.get(idx) {
        match byte {
            b'+' => {
                out.push(b' ');
                idx = idx.saturating_add(1);
            }
            b'%' => {
                let hi_byte = bytes.get(idx.saturating_add(1)).copied().ok_or_else(|| {
                    MnemopiError::InvalidArgument("incomplete percent-encoding in query".to_owned())
                })?;
                let lo_byte = bytes.get(idx.saturating_add(2)).copied().ok_or_else(|| {
                    MnemopiError::InvalidArgument("incomplete percent-encoding in query".to_owned())
                })?;
                let hi = hex_nibble(hi_byte).ok_or_else(|| {
                    MnemopiError::InvalidArgument("invalid hex in percent-encoding".to_owned())
                })?;
                let lo = hex_nibble(lo_byte).ok_or_else(|| {
                    MnemopiError::InvalidArgument("invalid hex in percent-encoding".to_owned())
                })?;
                let decoded_byte = (hi << 4) | lo;
                if decoded_byte == 0 {
                    return Err(MnemopiError::InvalidArgument(
                        "percent-encoded NUL byte is forbidden".to_owned(),
                    ));
                }
                out.push(decoded_byte);
                idx = idx.saturating_add(3);
            }
            other => {
                out.push(other);
                idx = idx.saturating_add(1);
            }
        }
    }
    String::from_utf8(out).map_err(|_| {
        MnemopiError::InvalidArgument("percent-decoded query is not valid UTF-8".to_owned())
    })
}

fn episode_to_uri_entry(
    episode: Episode,
    score: Option<f64>,
) -> Result<MemoryUriEntry, MnemopiError> {
    let id = MemoryEntryId::new(episode.id)?;
    let uri = id.memory_uri();
    Ok(MemoryUriEntry {
        id,
        uri,
        scope_key: episode.scope_key,
        content: episode.content,
        tier: episode.tier,
        importance: episode.importance,
        created_at_ms: episode.created_at_ms,
        last_accessed_ms: episode.last_accessed_ms,
        access_count: episode.access_count,
        invalidated: episode.invalidated,
        score,
        metadata: episode.metadata,
    })
}

/// Resolve an internal `memory://` URI against `store` with strict validation and bounded output.
///
/// Supported routes:
/// - `memory://entry/<id>`
/// - `memory://scope/<project|global>/recent[?limit=<1..=25>]`
/// - `memory://search?q=<query>[&scope=<project|global|both>][&limit=<1..=25>]`
///
/// For strict single-project isolation inside a multi-project store, use
/// [`resolve_memory_uri_for_scope`].
pub fn resolve_memory_uri(
    store: &MnemopiStore,
    uri: &str,
) -> Result<MemoryUriResource, MnemopiError> {
    resolve_memory_uri_inner(store, None, uri)
}

/// Resolve an internal `memory://` URI strictly bound to `project_scope` (plus `UserGlobal`).
///
/// Entries belonging to any sibling project scope are inaccessible and fail closed with
/// [`MnemopiError::NotFound`].
pub fn resolve_memory_uri_for_scope(
    store: &MnemopiStore,
    project_scope: &ExecutionContextScope,
    uri: &str,
) -> Result<MemoryUriResource, MnemopiError> {
    resolve_memory_uri_inner(store, Some(project_scope), uri)
}

fn resolve_memory_uri_inner(
    store: &MnemopiStore,
    project_scope: Option<&ExecutionContextScope>,
    uri: &str,
) -> Result<MemoryUriResource, MnemopiError> {
    let parsed = parse_memory_uri(uri)?;
    let global_key = scope_key(&ExecutionContextScope::UserGlobal);

    match parsed {
        MemoryUri::Entry { id } => {
            let episode = {
                let conn = store.lock()?;
                get_episode_conn(&conn, id.as_str())?
            }
            .filter(|ep| !ep.forgotten && ep.tier != EXCHANGE_TIER)
            .filter(|ep| match project_scope {
                Some(scope) => ep.scope_key == scope_key(scope) || ep.scope_key == global_key,
                None => true,
            })
            .ok_or_else(|| MnemopiError::NotFound(format!("memory entry `{id}` not found")))?;

            let entry = episode_to_uri_entry(episode, None)?;
            let metadata_line = serde_json::to_string(&entry.metadata)?;
            let rendered = format!(
                "---\nid: {}\nuri: {}\nscope_key: {}\ntier: {}\nimportance: {:.4}\ncreated_at_ms: {}\ninvalidated: {}\nmetadata: {}\n---\n\n{}",
                entry.id,
                entry.uri,
                entry.scope_key,
                entry.tier,
                entry.importance,
                entry.created_at_ms,
                entry.invalidated,
                metadata_line,
                entry.content,
            );
            let (bounded_text, truncated) =
                truncate_utf8_bytes(&rendered, MAX_URI_OUTPUT_BYTES, "\n… [truncated]");
            Ok(MemoryUriResource {
                uri: uri.to_owned(),
                content_type: "text/markdown".to_owned(),
                text: bounded_text,
                entries: vec![entry],
                truncated,
            })
        }
        MemoryUri::ScopeRecent { scope, limit } => {
            let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
            let episodes: Vec<Episode> = {
                let conn = store.lock()?;
                match (scope, project_scope) {
                    (MemoryScope::Global, _) => {
                        let mut stmt = conn.prepare(
                            "SELECT id, scope_key, content, tier, importance, created_at_ms,
                                    last_accessed_ms, access_count, embedding_blob, binary_vec,
                                    forgotten, invalidated, placement, content_digest, blob_ref,
                                    metadata_json
                             FROM episodic_memory
                             WHERE scope_key = ?1
                               AND tier != ?2
                               AND forgotten = 0 AND invalidated = 0
                             ORDER BY created_at_ms DESC, id ASC
                             LIMIT ?3",
                        )?;
                        let rows = stmt.query_map(
                            params![global_key, EXCHANGE_TIER, limit_i64],
                            map_episode_row,
                        )?;
                        rows.collect::<Result<Vec<_>, _>>()?
                    }
                    (MemoryScope::Project, Some(ps)) => {
                        let proj_key = scope_key(ps);
                        let mut stmt = conn.prepare(
                            "SELECT id, scope_key, content, tier, importance, created_at_ms,
                                    last_accessed_ms, access_count, embedding_blob, binary_vec,
                                    forgotten, invalidated, placement, content_digest, blob_ref,
                                    metadata_json
                             FROM episodic_memory
                             WHERE scope_key = ?1
                               AND tier != ?2
                               AND forgotten = 0 AND invalidated = 0
                             ORDER BY created_at_ms DESC, id ASC
                             LIMIT ?3",
                        )?;
                        let rows = stmt.query_map(
                            params![proj_key, EXCHANGE_TIER, limit_i64],
                            map_episode_row,
                        )?;
                        rows.collect::<Result<Vec<_>, _>>()?
                    }
                    (MemoryScope::Project, None) => {
                        let mut stmt = conn.prepare(
                            "SELECT id, scope_key, content, tier, importance, created_at_ms,
                                    last_accessed_ms, access_count, embedding_blob, binary_vec,
                                    forgotten, invalidated, placement, content_digest, blob_ref,
                                    metadata_json
                             FROM episodic_memory
                             WHERE (scope_key = 'project' OR scope_key LIKE 'project:%')
                               AND tier != ?1
                               AND forgotten = 0 AND invalidated = 0
                             ORDER BY created_at_ms DESC, id ASC
                             LIMIT ?2",
                        )?;
                        let rows =
                            stmt.query_map(params![EXCHANGE_TIER, limit_i64], map_episode_row)?;
                        rows.collect::<Result<Vec<_>, _>>()?
                    }
                }
            };

            let mut entries = Vec::with_capacity(episodes.len());
            let mut lines = vec![format!(
                "Recent {} memories ({} shown, limit={limit}):",
                scope,
                episodes.len()
            )];
            for episode in episodes {
                let entry = episode_to_uri_entry(episode, None)?;
                let (preview, _) = truncate_utf8_bytes(&entry.content, MAX_PREVIEW_BYTES, "…");
                lines.push(format!(
                    "- {} ({}) salience={:.2} created_at_ms={}\n  {preview}",
                    entry.id, entry.uri, entry.importance, entry.created_at_ms
                ));
                entries.push(entry);
            }
            let (bounded_text, truncated) =
                truncate_utf8_bytes(&lines.join("\n"), MAX_URI_OUTPUT_BYTES, "\n… [truncated]");
            Ok(MemoryUriResource {
                uri: uri.to_owned(),
                content_type: "text/markdown".to_owned(),
                text: bounded_text,
                entries,
                truncated,
            })
        }
        MemoryUri::Search {
            query,
            scope,
            limit,
        } => {
            let options = RecallOptions {
                top_k: limit,
                ..RecallOptions::default()
            };
            let mut conn = store.lock()?;
            let scope_keys: Vec<String> = match (scope, project_scope) {
                (_, Some(ps)) => scope
                    .resolve_scope_targets(ps)
                    .into_iter()
                    .map(|(_, skey)| skey)
                    .collect(),
                (MemoryScopeFilter::Global, None) => vec![global_key],
                (MemoryScopeFilter::Project, None) => {
                    let cap = i64::try_from(MAX_SCOPES_PER_UNSCOPED_SEARCH).unwrap_or(32);
                    let mut stmt = conn.prepare(
                        "SELECT DISTINCT scope_key
                         FROM episodic_memory
                         WHERE (scope_key = 'project' OR scope_key LIKE 'project:%')
                           AND tier != ?1
                           AND forgotten = 0 AND invalidated = 0
                         ORDER BY scope_key ASC
                         LIMIT ?2",
                    )?;
                    let rows =
                        stmt.query_map(params![EXCHANGE_TIER, cap], |row| row.get::<_, String>(0))?;
                    rows.collect::<Result<Vec<_>, _>>()?
                }
                (MemoryScopeFilter::Both, None) => {
                    let project_cap =
                        i64::try_from(MAX_SCOPES_PER_UNSCOPED_SEARCH.saturating_sub(1))
                            .unwrap_or(31);
                    let mut stmt = conn.prepare(
                        "SELECT DISTINCT scope_key
                         FROM episodic_memory
                         WHERE (scope_key = 'project' OR scope_key LIKE 'project:%')
                           AND tier != ?1
                           AND forgotten = 0 AND invalidated = 0
                         ORDER BY scope_key ASC
                         LIMIT ?2",
                    )?;
                    let mut keys = Vec::with_capacity(MAX_SCOPES_PER_UNSCOPED_SEARCH);
                    keys.push(global_key);
                    let rows = stmt.query_map(params![EXCHANGE_TIER, project_cap], |row| {
                        row.get::<_, String>(0)
                    })?;
                    for row in rows {
                        keys.push(row?);
                    }
                    keys
                }
            };

            let mut all_hits = Vec::new();
            for skey in scope_keys {
                let hits = recall_with_few_exchanges(&mut conn, &skey, &query, &options, 0)?;
                all_hits.extend(hits);
            }
            drop(conn);

            all_hits.sort_by(|lhs, rhs| {
                rhs.score
                    .total_cmp(&lhs.score)
                    .then_with(|| rhs.episode.created_at_ms.cmp(&lhs.episode.created_at_ms))
                    .then_with(|| lhs.episode.id.cmp(&rhs.episode.id))
            });
            all_hits.truncate(limit);

            let mut entries = Vec::with_capacity(all_hits.len());
            let mut lines = vec![format!(
                "Search results for `{query}` (scope={scope}, {} matches, limit={limit}):",
                all_hits.len()
            )];
            for hit in all_hits {
                let entry = episode_to_uri_entry(hit.episode, Some(hit.score))?;
                let (preview, _) = truncate_utf8_bytes(&entry.content, MAX_PREVIEW_BYTES, "…");
                lines.push(format!(
                    "- {} ({}) score={:.4} salience={:.2}\n  {preview}",
                    entry.id, entry.uri, hit.score, entry.importance
                ));
                entries.push(entry);
            }
            let (bounded_text, truncated) =
                truncate_utf8_bytes(&lines.join("\n"), MAX_URI_OUTPUT_BYTES, "\n… [truncated]");
            Ok(MemoryUriResource {
                uri: uri.to_owned(),
                content_type: "text/markdown".to_owned(),
                text: bounded_text,
                entries,
                truncated,
            })
        }
    }
}
