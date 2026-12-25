//! Internal `memory://` URI parser and strictly scoped bounded reader (`CS-34`, `CS-37`).
//!
//! Supported URI forms (strictly validated, fail-closed on malformed syntax or traversal):
//! - `memory://entry/<id>` — read a single non-forgotten memory entry with metadata header.
//! - `memory://scope/<project|global>/recent[?limit=<1..=25>]` — list recent active entries.
//! - `memory://search?q=<query>[&scope=<project|global|both>][&limit=<1..=25>]` — polyphonic search.

use std::{fmt, str::FromStr};

use rusqlite::params;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{
    db::{EXCHANGE_TIER, Episode, MnemopiError, MnemopiStore, get_episode_conn, map_episode_row},
    recall::{Exchanges, RecallFilter, RecallOptions, recall_with_exchanges_filtered},
    tools::{
        EpisodeId, MAX_PREVIEW_BYTES, MemoryScope, MemoryScopeFilter, MemoryToolScopes,
        truncate_utf8_bytes, validate_query,
    },
};

/// Required URI scheme prefix for internal memory addresses.
pub const MEMORY_URI_SCHEME: &str = "memory://";

/// Maximum accepted length in bytes of a `memory://` URI string (`CS-37`).
pub(crate) const MAX_MEMORY_URI_LEN: usize = 2048;

/// Default result count returned by `recent` and `search` URIs when `limit` is omitted.
pub(crate) const DEFAULT_URI_LIMIT: usize = 10;

/// Hard upper bound on entries returned by any `memory://` URI (`CS-37`).
pub(crate) const MAX_URI_LIMIT: usize = 25;

/// Hard upper bound on rendered markdown output bytes returned by [`resolve_memory_uri`] (`CS-37`).
pub(crate) const MAX_URI_OUTPUT_BYTES: usize = 64 * 1024;

/// Parsed, strictly validated internal `memory://` URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryUri {
    /// `memory://entry/<id>`
    Entry { id: EpisodeId },
    /// `memory://scope/<project|global>/recent[?limit=N]`
    ScopeRecent { scope: MemoryScope, limit: usize },
    /// `memory://search?q=...[&scope=project|global|both][&limit=N]`
    Search {
        query: String,
        scope: MemoryScopeFilter,
        limit: usize,
    },
}

impl fmt::Display for MemoryUri {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Entry { id } => write!(formatter, "{MEMORY_URI_SCHEME}entry/{id}"),
            Self::ScopeRecent { scope, limit } => {
                if *limit == DEFAULT_URI_LIMIT {
                    write!(formatter, "{MEMORY_URI_SCHEME}scope/{scope}/recent")
                } else {
                    write!(
                        formatter,
                        "{MEMORY_URI_SCHEME}scope/{scope}/recent?limit={limit}"
                    )
                }
            }
            Self::Search {
                query,
                scope,
                limit,
            } => {
                let encoded = percent_encode_query_value(query);
                write!(formatter, "{MEMORY_URI_SCHEME}search?q={encoded}")?;
                if *scope != MemoryScopeFilter::Both {
                    write!(formatter, "&scope={scope}")?;
                }
                if *limit != DEFAULT_URI_LIMIT {
                    write!(formatter, "&limit={limit}")?;
                }
                Ok(())
            }
        }
    }
}

impl FromStr for MemoryUri {
    type Err = MnemopiError;

    fn from_str(uri: &str) -> Result<Self, Self::Err> {
        parse_memory_uri(uri)
    }
}

impl Serialize for MemoryUri {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for MemoryUri {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::from_str(&raw).map_err(serde::de::Error::custom)
    }
}

/// Structured entry metadata returned alongside rendered `memory://` markdown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryUriEntry {
    pub id: EpisodeId,
    pub uri: MemoryUri,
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

/// Bounded resource document returned by [`resolve_memory_uri`].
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
            let id = EpisodeId::new(raw_id)?;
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
            let scope = MemoryScope::from_str(scope_seg)?;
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
                let validated = validate_query(&decoded)?;
                query_text = Some(validated);
            }
            "scope" => {
                if scope.is_some() {
                    return Err(MnemopiError::InvalidArgument(
                        "duplicate `scope` query parameter".to_owned(),
                    ));
                }
                scope = Some(MemoryScopeFilter::from_str(value)?);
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

fn upper_hex_char(nibble: u8) -> char {
    match nibble {
        0..=9 => char::from(b'0' + nibble),
        _ => char::from(b'A' + nibble.saturating_sub(10)),
    }
}

fn percent_encode_query_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push('%');
            out.push(upper_hex_char(byte >> 4));
            out.push(upper_hex_char(byte & 0x0F));
        }
    }
    out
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
    preview_limit: Option<usize>,
) -> Result<(MemoryUriEntry, bool), MnemopiError> {
    let id = EpisodeId::new(episode.id)?;
    let uri = id.memory_uri();
    let (content, clipped) = match preview_limit {
        Some(limit) => truncate_utf8_bytes(&episode.content, limit, "…"),
        None => (episode.content, false),
    };
    let mut metadata = episode.metadata;
    // Omit potentially large edit audit trails from multi-entry list payloads so
    // `entries` stays compact alongside the bounded `text` preview.
    if preview_limit.is_some() {
        if let serde_json::Value::Object(ref mut map) = metadata {
            map.remove("audit_trail");
        }
    }
    Ok((
        MemoryUriEntry {
            id,
            uri,
            scope_key: episode.scope_key,
            content,
            tier: episode.tier,
            importance: episode.importance,
            created_at_ms: episode.created_at_ms,
            last_accessed_ms: episode.last_accessed_ms,
            access_count: episode.access_count,
            invalidated: episode.invalidated,
            score,
            metadata,
        },
        clipped,
    ))
}

/// Resolve an internal `memory://` URI strictly bound to `scopes` (the active project scope, if
/// any, plus `UserGlobal`).
///
/// Entries belonging to any sibling project, profile, or session scope fail closed with
/// [`MnemopiError::NotFound`] (`CS-34`).
///
/// Supported routes:
/// - `memory://entry/<id>`
/// - `memory://scope/<project|global>/recent[?limit=<1..=25>]`
/// - `memory://search?q=<query>[&scope=<project|global|both>][&limit=<1..=25>]`
pub fn resolve_memory_uri(
    store: &MnemopiStore,
    scopes: &MemoryToolScopes,
    uri: &str,
) -> Result<MemoryUriResource, MnemopiError> {
    let parsed = parse_memory_uri(uri)?;

    match parsed {
        MemoryUri::Entry { id } => {
            let episode = {
                let conn = store.lock()?;
                get_episode_conn(&conn, id.as_str())?
            }
            .filter(|ep| {
                !ep.forgotten && ep.tier != EXCHANGE_TIER && scopes.is_accessible(&ep.scope_key)
            })
            .ok_or_else(|| MnemopiError::NotFound(format!("memory entry `{id}` not found")))?;

            let (entry, _) = episode_to_uri_entry(episode, None, None)?;
            let metadata_line = serde_json::to_string(&entry.metadata)?;
            // Place content before metadata so a long audit trail cannot crowd out the memory
            // text before the 64 KiB output cap.
            let rendered = format!(
                "---\nid: {}\nuri: {}\nscope_key: {}\ntier: {}\nimportance: {:.4}\ncreated_at_ms: {}\ninvalidated: {}\n---\n\n{}\n\nmetadata: {}",
                entry.id,
                entry.uri,
                entry.scope_key,
                entry.tier,
                entry.importance,
                entry.created_at_ms,
                entry.invalidated,
                entry.content,
                metadata_line,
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
            let target_key = scope.resolve_scope_key(scopes)?;
            let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
            let episodes: Vec<Episode> = {
                let conn = store.lock()?;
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
                    params![target_key, EXCHANGE_TIER, limit_i64],
                    map_episode_row,
                )?;
                rows.collect::<Result<Vec<_>, _>>()?
            };

            let mut entries = Vec::with_capacity(episodes.len());
            let mut any_preview_clipped = false;
            let mut lines = vec![format!(
                "Recent {} memories ({} shown, limit={limit}):",
                scope,
                episodes.len()
            )];
            for episode in episodes {
                let (entry, clipped) =
                    episode_to_uri_entry(episode, None, Some(MAX_PREVIEW_BYTES))?;
                any_preview_clipped |= clipped;
                lines.push(format!(
                    "- {} ({}) importance={:.2} created_at_ms={}\n  {}",
                    entry.id, entry.uri, entry.importance, entry.created_at_ms, entry.content
                ));
                entries.push(entry);
            }
            let (bounded_text, text_truncated) =
                truncate_utf8_bytes(&lines.join("\n"), MAX_URI_OUTPUT_BYTES, "\n… [truncated]");
            Ok(MemoryUriResource {
                uri: uri.to_owned(),
                content_type: "text/markdown".to_owned(),
                text: bounded_text,
                entries,
                truncated: text_truncated || any_preview_clipped,
            })
        }
        MemoryUri::Search {
            query,
            scope,
            limit,
        } => {
            let targets = scope.resolve_scope_targets(scopes)?;
            let options = RecallOptions {
                top_k: limit,
                ..RecallOptions::default()
            };
            let filter = RecallFilter {
                require_grounded_voice: true,
                ..RecallFilter::default()
            };

            let mut all_hits = Vec::new();
            {
                let mut conn = store.lock()?;
                for (_, skey) in targets {
                    let hits = recall_with_exchanges_filtered(
                        &mut conn,
                        &skey,
                        &query,
                        &options,
                        Exchanges::None,
                        &filter,
                    )?;
                    all_hits.extend(hits);
                }
            }

            all_hits.sort_by(|lhs, rhs| {
                rhs.score
                    .total_cmp(&lhs.score)
                    .then_with(|| rhs.episode.created_at_ms.cmp(&lhs.episode.created_at_ms))
                    .then_with(|| lhs.episode.id.cmp(&rhs.episode.id))
            });
            all_hits.truncate(limit);

            let mut entries = Vec::with_capacity(all_hits.len());
            let mut any_preview_clipped = false;
            let mut lines = vec![format!(
                "Search results for `{query}` (scope={scope}, {} matches, limit={limit}):",
                all_hits.len()
            )];
            for hit in all_hits {
                let (entry, clipped) =
                    episode_to_uri_entry(hit.episode, Some(hit.score), Some(MAX_PREVIEW_BYTES))?;
                any_preview_clipped |= clipped;
                lines.push(format!(
                    "- {} ({}) score={:.4} importance={:.2}\n  {}",
                    entry.id, entry.uri, hit.score, entry.importance, entry.content
                ));
                entries.push(entry);
            }
            let (bounded_text, text_truncated) =
                truncate_utf8_bytes(&lines.join("\n"), MAX_URI_OUTPUT_BYTES, "\n… [truncated]");
            Ok(MemoryUriResource {
                uri: uri.to_owned(),
                content_type: "text/markdown".to_owned(),
                text: bounded_text,
                entries,
                truncated: text_truncated || any_preview_clipped,
            })
        }
    }
}
