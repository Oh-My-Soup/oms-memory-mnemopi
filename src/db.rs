//! SQLite WAL + FTS5 storage layer, vector encoding, deterministic local hash-ngram
//! embedder, and hard scope deletion for `oms-memory-mnemopi`.

mod embedding;
mod error;
mod records;
mod retention;
mod rows;
mod schema;
mod scope;
mod store;
mod text;

pub(crate) use embedding::deterministic_unit_vector;
pub use embedding::{
    DEFAULT_EMBEDDING_DIM, EmbeddingFingerprint, HASH_NGRAM_PROVIDER_ID, binary_hamming_similarity,
    cosine_similarity, decode_f32_blob, encode_binary_sign_vector, encode_f32_blob,
    hash_ngram_embed, normalize_vector,
};
pub use error::MnemopiError;
pub use records::{
    Episode, FactRecord, NewEpisodeInput, ScopeTableCounts, TripleRecord, WorkingMemoryItem,
};
pub(crate) use retention::EXCHANGE_TIER;
pub use retention::extract_retention_payload_text;
pub use rows::now_unix_ms;
pub(crate) use rows::{
    get_episode_conn, i64_to_u64, insert_episode_tx, insert_episode_tx_with_fingerprint,
    insert_fact_conn, insert_triple_conn, map_episode_row, read_active_embedding_fingerprint,
    sanitize_finite_f64, u64_to_i64, update_episode_embedding_tx,
    write_active_embedding_fingerprint_tx,
};
pub(crate) use schema::{merge_fts_index_tx, truncate_wal};
pub(crate) use scope::{region_from_db, region_to_db};
pub use scope::{sanitize_memory_placement, scope_key};
pub use store::MnemopiStore;
pub use text::{canonical_text, tokenize_words};
