//! Error type of the crate.

use oms_contracts::ContractError;
use oms_sdk::SdkError;
use thiserror::Error;

/// Error type for `oms-memory-mnemopi` operations.
#[derive(Debug, Error)]
pub enum MnemopiError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("contract error: {0}")]
    Contract(#[from] ContractError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("memory was deleted: {0}")]
    MemoryDeleted(String),
    #[error("internal error: {0}")]
    Internal(String),
}

impl From<MnemopiError> for SdkError {
    fn from(err: MnemopiError) -> Self {
        match err {
            MnemopiError::InvalidArgument(msg) => Self::InvalidArgument(msg),
            MnemopiError::NotFound(msg) => Self::NotFound(msg),
            MnemopiError::MemoryDeleted(msg) => Self::MemoryDeleted(msg),
            MnemopiError::Contract(contract) => Self::Contract(contract),
            other => Self::Internal(other.to_string()),
        }
    }
}
