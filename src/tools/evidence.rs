//! Brokered `evidence_path` validation and SHA-256 hashing for `memory_retain` (`CS-19`).
//!
//! All workspace file reads go strictly through [`oms_sdk::HostCapProxy::fs_read`] using the
//! invocation's granted [`oms_contracts::CapabilitySpec::FsRead`] root handle and fencing epochs
//! (`lease_epoch`, `policy_epoch`, `capability_epoch`). After reading bounded bytes (`<= 1 MiB`),
//! enforces plain UTF-8 text and rejects PEM/private-key material before computing SHA-256.

use std::sync::Arc;

use oms_contracts::{
    CapabilityEpoch, CapabilitySpec, ContentDigest, LeaseEpoch, PolicyEpoch, RelativeResourcePath,
    ResourceHandleId, ToolInvocation,
};
use oms_sdk::{
    CancelSignal, HostCapProxy, HostFsReadRequest, SdkError, fs_grant::authorize_fs_read,
};
use serde::{Deserialize, Serialize};

use crate::db::MnemopiError;

/// Maximum byte length allowed for an `evidence_path` string (`CS-37`).
pub(crate) const MAX_EVIDENCE_PATH_BYTES: usize = 1024;

/// Maximum regular file size hashed as evidence (1 MiB, `CS-37`).
pub(crate) const MAX_EVIDENCE_FILE_BYTES: usize = 1024 * 1024;

/// Maximum chunk size requested per brokered `fs_read` call (512 KiB, safely under wire frame cap).
const MAX_READ_CHUNK_BYTES: usize = 512 * 1024;

/// Validated brokered evidence file metadata and SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ValidatedEvidence {
    /// Normalized workspace-relative slash-separated path.
    pub(crate) relative_path: RelativeResourcePath,
    /// Cryptographic SHA-256 digest of the regular file contents at retain time.
    pub(crate) digest: ContentDigest,
    /// Regular file size in bytes (`<= MAX_EVIDENCE_FILE_BYTES`).
    pub(crate) byte_size: u64,
}

fn is_reserved_metadata_segment(segment: &str) -> bool {
    let lower = segment.to_ascii_lowercase();
    lower == ".git" || lower == ".oms" || lower.starts_with(".oms-")
}

fn contains_private_key_material(text: &str) -> bool {
    text.contains("PRIVATE KEY-----")
        || text.contains("PRIVATE KEY BLOCK-----")
        || text.contains("PuTTY-User-Key-File-")
        || text.contains("AGE-SECRET-KEY-1")
}

/// Lexically validate an `evidence_path` without performing any filesystem I/O.
///
/// Rejects empty paths, oversized paths, control characters, backslashes, wildcards, home paths
/// (`~`), absolute paths, drive prefixes, `..` traversal, root `.`, and reserved VCS/OMS metadata
/// components (`.git`, `.oms`, `.oms-*`).
pub(crate) fn validate_evidence_path_lexical(
    raw: &str,
) -> Result<RelativeResourcePath, MnemopiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(MnemopiError::InvalidArgument(
            "evidence_path must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > MAX_EVIDENCE_PATH_BYTES {
        return Err(MnemopiError::InvalidArgument(format!(
            "evidence_path length {} exceeds maximum {MAX_EVIDENCE_PATH_BYTES} bytes",
            trimmed.len()
        )));
    }
    if trimmed.starts_with('~') {
        return Err(MnemopiError::InvalidArgument(
            "evidence_path must not reference home-directory paths".to_owned(),
        ));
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
    for segment in rel_path.as_str().split('/') {
        if is_reserved_metadata_segment(segment) {
            return Err(MnemopiError::InvalidArgument(
                "evidence_path must not reference reserved VCS or OMS metadata paths".to_owned(),
            ));
        }
    }
    Ok(rel_path)
}

fn select_granted_fs_read(
    granted_capabilities: &[CapabilitySpec],
    rel_path: &RelativeResourcePath,
) -> Result<(ResourceHandleId, usize), SdkError> {
    for cap in granted_capabilities {
        let CapabilitySpec::FsRead {
            root_handle,
            constraints,
            ..
        } = cap
        else {
            continue;
        };
        if !authorize_fs_read(granted_capabilities, root_handle, rel_path, 1) {
            continue;
        }
        let max_bytes = constraints
            .max_read_bytes
            .map_or(MAX_EVIDENCE_FILE_BYTES, |limit| {
                usize::try_from(limit)
                    .unwrap_or(MAX_EVIDENCE_FILE_BYTES)
                    .min(MAX_EVIDENCE_FILE_BYTES)
            });
        if max_bytes == 0 {
            continue;
        }
        return Ok((root_handle.clone(), max_bytes));
    }
    Err(SdkError::CapabilityDenied(
        "memory_retain requires a granted FsRead capability covering evidence_path".to_owned(),
    ))
}

fn extract_fencing_epochs(
    invocation: &ToolInvocation,
) -> (LeaseEpoch, PolicyEpoch, CapabilityEpoch) {
    match &invocation.binding {
        Some(binding) => (
            binding.lease_epoch,
            binding.policy_epoch,
            binding.capability_epoch,
        ),
        None => (
            LeaseEpoch::initial(),
            PolicyEpoch::initial(),
            CapabilityEpoch::initial(),
        ),
    }
}

/// Read `rel_path` strictly through `host_caps.fs_read` using the invocation's granted `FsRead`
/// root handle and fencing epochs, validate UTF-8 text and absence of private key material, and
/// return its SHA-256 [`ValidatedEvidence`].
pub(crate) async fn read_and_hash_evidence_via_broker(
    host_caps: &Arc<dyn HostCapProxy>,
    invocation: &ToolInvocation,
    cancel: &CancelSignal,
    rel_path: &RelativeResourcePath,
) -> Result<ValidatedEvidence, SdkError> {
    let (root_handle, effective_max_bytes) =
        select_granted_fs_read(&invocation.granted_capabilities, rel_path)?;
    let (lease_epoch, policy_epoch, capability_epoch) = extract_fencing_epochs(invocation);

    let max_bytes_u64 = u64::try_from(effective_max_bytes).unwrap_or(u64::MAX);
    let mut bytes = Vec::new();
    let mut offset = 0_u64;

    loop {
        if cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "memory_retain cancelled while reading evidence_path".to_owned(),
            ));
        }
        let remaining = effective_max_bytes.saturating_sub(bytes.len());
        let chunk_limit = remaining.min(MAX_READ_CHUNK_BYTES);
        let max_bytes_u32 = u32::try_from(chunk_limit).unwrap_or(u32::MAX);
        if max_bytes_u32 == 0 {
            return Err(SdkError::InvalidArgument(format!(
                "evidence_path file exceeds maximum {effective_max_bytes} bytes"
            )));
        }

        let response = host_caps
            .fs_read(HostFsReadRequest {
                root_handle: root_handle.clone(),
                relative_path: rel_path.clone(),
                offset,
                max_bytes: max_bytes_u32,
                lease_epoch,
                policy_epoch,
                capability_epoch,
            })
            .await?;

        if response.total_size > max_bytes_u64 {
            return Err(SdkError::InvalidArgument(format!(
                "evidence_path file size {} exceeds maximum {effective_max_bytes} bytes",
                response.total_size
            )));
        }
        if response.content.len() > remaining {
            return Err(SdkError::InvalidArgument(format!(
                "evidence_path read exceeded maximum {effective_max_bytes} bytes"
            )));
        }
        if !response.eof && response.content.is_empty() {
            return Err(SdkError::Internal(
                "host_caps.fs_read returned empty chunk before EOF".to_owned(),
            ));
        }
        let chunk_len_u64 = u64::try_from(response.content.len()).unwrap_or(u64::MAX);
        bytes.extend_from_slice(&response.content);
        offset = offset
            .checked_add(chunk_len_u64)
            .ok_or_else(|| SdkError::Internal("evidence_path read offset overflow".to_owned()))?;
        if response.eof {
            break;
        }
    }

    let text = std::str::from_utf8(&bytes).map_err(|_| {
        SdkError::InvalidArgument(
            "evidence_path must be valid UTF-8 text (binary files are not permitted)".to_owned(),
        )
    })?;
    if text
        .chars()
        .any(|ch| ch.is_control() && !matches!(ch, '\t' | '\n' | '\r'))
    {
        return Err(SdkError::InvalidArgument(
            "evidence_path must be plain UTF-8 text without control bytes".to_owned(),
        ));
    }
    if contains_private_key_material(text) {
        return Err(SdkError::InvalidArgument(
            "evidence_path must not contain private key material".to_owned(),
        ));
    }

    let byte_size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    let digest = ContentDigest::sha256_of(&bytes);
    Ok(ValidatedEvidence {
        relative_path: rel_path.clone(),
        digest,
        byte_size,
    })
}
