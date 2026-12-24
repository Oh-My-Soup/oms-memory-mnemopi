//! Workspace-confined `evidence_path` validation and SHA-256 hashing for `memory_retain`.
//!
//! Enforces lexical confinement (`RelativeResourcePath`, `check_path_text`,
//! `validate_relative_path`, `is_portable_name`), reserved VCS/OMS metadata rejection,
//! Unicode/HFS+-normalized sensitive-filename filtering (`name_key`), symlink escape
//! rejection (`WorkspaceBoundary` with sanitized error hygiene), race-resistant no-follow
//! opening (`ConfinedRoot`), UTF-8 text and private-key checks, and a strict 1 MiB byte
//! bound (`CS-37`).

use std::path::Path;

use oms_contracts::{ContentDigest, RelativeResourcePath};
use oms_platform_fs_safe::{
    ConfinedRoot, FsSafeError, WorkspaceBoundary, WorkspacePathError, check_path_text,
    is_reserved_metadata_component,
    names::{is_portable_name, name_key},
    slash_text, validate_relative_path,
};
use serde::{Deserialize, Serialize};

use crate::db::MnemopiError;

/// Maximum byte length allowed for an `evidence_path` string.
pub const MAX_EVIDENCE_PATH_BYTES: usize = 1024;

/// Maximum regular file size hashed as evidence (1 MiB).
pub const MAX_EVIDENCE_FILE_BYTES: usize = 1024 * 1024;

/// Validated workspace-confined evidence file metadata and SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedEvidence {
    /// Normalized workspace-relative slash-separated path.
    pub relative_path: RelativeResourcePath,
    /// Cryptographic SHA-256 digest of the regular file contents at retain time.
    pub digest: ContentDigest,
    /// Regular file size in bytes (`<= MAX_EVIDENCE_FILE_BYTES`).
    pub byte_size: u64,
}

/// Sensitive exact filenames or extensions that must never be hashed or referenced as evidence.
const SENSITIVE_EXACT_NAMES: &[&str] = &[
    ".env",
    ".npmrc",
    ".netrc",
    ".pypirc",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
];

/// Sensitive dot-separated extensions that typically store private keys or credential bundles.
const SENSITIVE_EXTENSIONS: &[&str] = &["pem", "key", "p12", "pfx", "jks", "keystore", "kdbx"];

/// Sensitive whole-word tokens inside a path segment.
const SENSITIVE_TOKENS: &[&str] = &[
    "secret",
    "secrets",
    "credential",
    "credentials",
    "password",
    "passwords",
    "client_secret",
    "service_account",
];

fn is_sensitive_segment(segment: &str) -> bool {
    let key = name_key(segment);
    if key == ".env" || key.starts_with(".env.") {
        return true;
    }
    if SENSITIVE_EXACT_NAMES.contains(&key.as_str()) {
        return true;
    }
    if let Some((_, ext)) = key.rsplit_once('.') {
        if SENSITIVE_EXTENSIONS.contains(&ext) {
            return true;
        }
    }
    if key.contains("client_secret")
        || key.contains("client-secret")
        || key.contains("service_account")
        || key.contains("service-account")
    {
        return true;
    }
    key.split(['.', '_', '-'])
        .any(|token| SENSITIVE_TOKENS.contains(&token))
}

fn contains_private_key_material(text: &str) -> bool {
    text.contains("PRIVATE KEY-----")
        || text.contains("PRIVATE KEY BLOCK-----")
        || text.contains("PuTTY-User-Key-File-")
        || text.contains("AGE-SECRET-KEY-1")
}

/// Convert [`WorkspacePathError`] into a safe model-facing [`MnemopiError`] without ever
/// exposing host-absolute paths or canonical out-of-workspace symlink target paths.
fn sanitize_workspace_path_error(error: &WorkspacePathError) -> MnemopiError {
    let message = match error {
        WorkspacePathError::RootNotAbsolute { .. } => {
            "workspace root is not a valid absolute directory"
        }
        WorkspacePathError::Empty => "evidence_path must not be empty",
        WorkspacePathError::ForbiddenCharacter => "evidence_path contains forbidden characters",
        WorkspacePathError::HomeDirectory => {
            "evidence_path must not reference home-directory paths"
        }
        WorkspacePathError::ParentTraversal => {
            "evidence_path must not contain parent directory traversal"
        }
        WorkspacePathError::UnsupportedPrefix { .. } => {
            "evidence_path must be a workspace-relative path"
        }
        WorkspacePathError::ForbiddenName { .. } => {
            "evidence_path contains non-portable filename segment"
        }
        WorkspacePathError::OutsideRoot { .. } => "evidence_path resolves outside workspace root",
        WorkspacePathError::SymlinkEscape { .. } => {
            "evidence_path violates workspace confinement: symlink escapes workspace root"
        }
        WorkspacePathError::Unresolvable {
            is_symlink: true, ..
        } => "evidence_path violates workspace confinement: dangling or unresolvable symlink",
        WorkspacePathError::Unresolvable {
            is_symlink: false, ..
        } => "evidence_path could not be resolved inside workspace root",
        WorkspacePathError::Inspection { .. } => {
            "evidence_path metadata could not be inspected inside workspace root"
        }
    };
    MnemopiError::InvalidArgument(message.to_owned())
}

/// Convert [`FsSafeError`] from [`ConfinedRoot::read_file_bounded`] into a safe model-facing
/// [`MnemopiError`] without exposing host-absolute filesystem paths.
fn sanitize_confined_read_error(error: &FsSafeError) -> MnemopiError {
    let message = match error {
        FsSafeError::SymlinkBlocked { .. } => {
            "evidence_path must not reference or traverse a symlink"
        }
        FsSafeError::PathEscape { .. } => "evidence_path escapes confined workspace root",
        FsSafeError::NotARegularFile { .. } => {
            "evidence_path must name a regular file inside the workspace"
        }
        FsSafeError::NotFound { .. } => "evidence_path file not found inside the workspace",
        FsSafeError::PermissionDenied { .. } => {
            "evidence_path could not be read due to filesystem permissions"
        }
        _ => "evidence_path must name an existing, non-symlink workspace text file <= 1 MiB",
    };
    MnemopiError::InvalidArgument(message.to_owned())
}

/// Lexically validate an `evidence_path` without performing any filesystem I/O.
///
/// Rejects empty paths, oversized paths, control characters, backslashes, home paths (`~`),
/// absolute paths, drive prefixes, `..` traversal, `.` segments, excessive path depth (`> 64`),
/// Windows reserved device names (`CON`, `CONIN$`, `CONOUT$`, `COM1`..`COM9`, `COM¹`..`COM³`,
/// etc.), non-portable segments, reserved VCS/OMS metadata components (`.git`, `.oms`, `.oms-*`),
/// and sensitive filenames across case/Unicode/HFS+ spellings.
pub(crate) fn validate_evidence_path_lexical(
    raw: &str,
) -> Result<RelativeResourcePath, MnemopiError> {
    let trimmed = check_path_text(raw).map_err(|error| sanitize_workspace_path_error(&error))?;
    if trimmed.len() > MAX_EVIDENCE_PATH_BYTES {
        return Err(MnemopiError::InvalidArgument(format!(
            "evidence_path length {} exceeds maximum {MAX_EVIDENCE_PATH_BYTES} bytes",
            trimmed.len()
        )));
    }
    if trimmed.contains('\\')
        || trimmed
            .chars()
            .any(|ch| ch.is_control() || matches!(ch, '*' | '?' | '"' | '<' | '>' | '|'))
    {
        return Err(MnemopiError::InvalidArgument(
            "evidence_path contains forbidden characters".to_owned(),
        ));
    }
    let normalized_input = trimmed.strip_prefix("./").unwrap_or(trimmed);
    let rel_path = RelativeResourcePath::parse(normalized_input).map_err(|error| {
        MnemopiError::InvalidArgument(format!(
            "evidence_path must be a workspace-relative path without `..` or absolute prefix: {error}"
        ))
    })?;
    if rel_path.is_root() {
        return Err(MnemopiError::InvalidArgument(
            "evidence_path must name a file inside the workspace".to_owned(),
        ));
    }
    let segments = validate_relative_path(rel_path.as_str()).map_err(|error| {
        MnemopiError::InvalidArgument(format!("invalid evidence_path: {error}"))
    })?;
    for segment in &segments {
        if !is_portable_name(segment) {
            return Err(MnemopiError::InvalidArgument(
                "evidence_path contains non-portable filename segment".to_owned(),
            ));
        }
        if is_reserved_metadata_component(segment) {
            return Err(MnemopiError::InvalidArgument(
                "evidence_path must not reference reserved VCS or OMS metadata paths".to_owned(),
            ));
        }
        if is_sensitive_segment(segment) {
            return Err(MnemopiError::InvalidArgument(
                "evidence_path must not reference sensitive credential or secret files".to_owned(),
            ));
        }
    }
    Ok(rel_path)
}

/// Validate that `raw_path` stays strictly inside `workspace_root` (rejecting `..`, absolute
/// escape paths, symlinks escaping or inside the workspace, directories, oversized files, and
/// non-UTF-8/binary/private-key files) and return its SHA-256 [`ValidatedEvidence`].
pub(crate) fn validate_and_hash_evidence_path(
    workspace_root: &Path,
    raw_path: &str,
) -> Result<ValidatedEvidence, MnemopiError> {
    let rel_path = validate_evidence_path_lexical(raw_path)?;

    let boundary = WorkspaceBoundary::new(workspace_root)
        .map_err(|error| sanitize_workspace_path_error(&error))?;
    let contained = boundary
        .resolve(Path::new(rel_path.as_str()))
        .map_err(|error| sanitize_workspace_path_error(&error))?;
    let resolved_rel = slash_text(&contained.relative).ok_or_else(|| {
        MnemopiError::InvalidArgument("evidence_path is not valid UTF-8".to_owned())
    })?;
    let canonical_rel = RelativeResourcePath::parse(&resolved_rel).map_err(|error| {
        MnemopiError::InvalidArgument(format!("evidence_path containment check failed: {error}"))
    })?;

    let canonical_root = boundary.canonical_root().ok_or_else(|| {
        MnemopiError::InvalidArgument("workspace root directory does not exist".to_owned())
    })?;
    let confined = ConfinedRoot::open(&canonical_root).map_err(|_| {
        MnemopiError::InvalidArgument(
            "failed opening confined workspace root for evidence_path".to_owned(),
        )
    })?;
    let bounded_read = confined
        .read_file_bounded(canonical_rel.as_str(), MAX_EVIDENCE_FILE_BYTES)
        .map_err(|error| sanitize_confined_read_error(&error))?;
    if bounded_read.truncated {
        return Err(MnemopiError::InvalidArgument(format!(
            "evidence_path file size {} exceeds maximum {MAX_EVIDENCE_FILE_BYTES} bytes",
            bounded_read.total_size_bytes
        )));
    }

    let text = std::str::from_utf8(&bounded_read.bytes).map_err(|_| {
        MnemopiError::InvalidArgument(
            "evidence_path must be valid UTF-8 text (binary files are not permitted)".to_owned(),
        )
    })?;
    if text
        .chars()
        .any(|ch| ch.is_control() && !matches!(ch, '\t' | '\n' | '\r'))
    {
        return Err(MnemopiError::InvalidArgument(
            "evidence_path must be plain UTF-8 text without control bytes".to_owned(),
        ));
    }
    if contains_private_key_material(text) {
        return Err(MnemopiError::InvalidArgument(
            "evidence_path must not contain private key material".to_owned(),
        ));
    }

    let digest = ContentDigest::sha256_of(&bounded_read.bytes);
    Ok(ValidatedEvidence {
        relative_path: canonical_rel,
        digest,
        byte_size: bounded_read.total_size_bytes,
    })
}
