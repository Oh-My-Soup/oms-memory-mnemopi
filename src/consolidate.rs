//! Lifecycle operations: working memory retention, working -> episodic consolidation
//! (with deterministic fact/triple extraction and belief contradiction resolution),
//! structured reflection synthesis, and memory editing (`Update | Forget | Invalidate`).

use std::slice;

use oms_contracts::{BlobRef, ContentDigest, PromptRegion};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    beliefs::{BeliefAuthority, BeliefLedger, BeliefObservation, BeliefRecord},
    db::{
        DEFAULT_EMBEDDING_DIM, Episode, MnemopiError, NewEpisodeInput, TripleRecord,
        WorkingMemoryItem, canonical_text, decode_f32_blob, encode_binary_sign_vector,
        encode_f32_blob, get_episode_conn, hash_ngram_embed, insert_episode_tx, insert_fact_conn,
        insert_triple_conn, normalize_vector, now_unix_ms, region_from_db, region_to_db,
        sanitize_finite_f64, sanitize_memory_placement, u64_to_i64,
    },
    recall::{RecallHit, RecallOptions, polyphonic_recall},
};

/// Input for staging a working-memory item awaiting consolidation.
#[derive(Debug, Clone)]
pub struct WorkingMemoryInput {
    pub scope_key: String,
    pub session_id: String,
    pub content: String,
    pub importance: f64,
    pub created_at_ms: Option<u64>,
    pub embedding: Option<Vec<f32>>,
    pub placement: PromptRegion,
    pub metadata: serde_json::Value,
}

impl WorkingMemoryInput {
    /// Construct a default working-memory item for `scope_key`, `session_id`, and `content`.
    pub fn new(
        scope_key: impl Into<String>,
        session_id: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            scope_key: scope_key.into(),
            session_id: session_id.into(),
            content: content.into(),
            importance: 0.6,
            created_at_ms: None,
            embedding: None,
            placement: PromptRegion::TurnLocalRecall,
            metadata: serde_json::Value::Object(serde_json::Map::new()),
        }
    }
}

/// Extracted `(subject, predicate, object)` relation produced during consolidation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedRelation {
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub is_correction: bool,
}

/// Summary returned by [`consolidate`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsolidationReport {
    pub promoted_episode_ids: Vec<String>,
    pub extracted_facts: usize,
    pub extracted_triples: usize,
    pub beliefs_recorded: usize,
    pub contradictions_detected: usize,
}

/// Supported memory edit mutations (`Update | Forget | Invalidate`).
#[derive(Debug, Clone, PartialEq)]
pub enum MemoryEditOp {
    /// Update an episode's content (recomputing embedding, binary sign vector, digest, blob, and FTS5).
    Update {
        episode_id: String,
        new_content: String,
        new_embedding: Option<Vec<f32>>,
    },
    /// Permanently hide an episode (`forgotten = 1`) and purge its FTS5, fact, and triple entries.
    Forget { episode_id: String },
    /// Mark an episode as invalidated (`invalidated = 1`), recording `reason`, removing FTS5,
    /// and superseding any active beliefs derived from it.
    Invalidate { episode_id: String, reason: String },
}

/// Result returned by [`edit_memory`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryEditResult {
    pub episode_id: String,
    pub action: String,
    pub episode: Option<Episode>,
}

/// Structured reflection synthesized over recalled episodes, active beliefs, and triples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReflectionSummary {
    pub scope_key: String,
    pub query: String,
    pub episodes: Vec<RecallHit>,
    pub active_beliefs: Vec<BeliefRecord>,
    pub triples: Vec<TripleRecord>,
    pub summary_text: String,
}

/// Deterministic rule-based extractor for structured triples/facts from prose sentences.
///
/// Recognizes clean relational templates such as:
/// - `"Alice mentors Bob"` / `"ServiceA depends on Redis"`
/// - `"deploy_target is eu-west-1"` / `"correction: deploy_target is ap-south-1"`
/// - `"A -> B"` (with predicate `"links_to"`)
pub fn extract_relations_from_text(content: &str) -> Vec<ExtractedRelation> {
    const PREDICATES: &[(&str, &str)] = &[
        (" depends on ", "depends_on"),
        (" connects to ", "connects_to"),
        (" delegates to ", "delegates_to"),
        (" maintains ", "maintains"),
        (" mentors ", "mentors"),
        (" owns ", "owns"),
        (" uses ", "uses"),
        (" prefers ", "prefers"),
        (" targets ", "targets"),
        (" requires ", "requires"),
        (" contains ", "contains"),
        (" -> ", "links_to"),
        (" is ", "is"),
        (" = ", "equals"),
    ];

    let mut out = Vec::new();
    for raw_sentence in content.split(['.', ';', '\n']) {
        let mut sentence = raw_sentence.trim();
        if sentence.is_empty() {
            continue;
        }
        let mut is_correction = false;
        for prefix in ["correction:", "actually:", "update:", "fix:"] {
            if let Some((_, rest)) = sentence
                .split_at_checked(prefix.len())
                .filter(|(head, _)| head.eq_ignore_ascii_case(prefix))
            {
                is_correction = true;
                sentence = rest.trim();
                break;
            }
        }
        // Use ASCII-only lowercasing so UTF-8 byte offsets stay strictly identical to `sentence`
        // (Unicode `to_lowercase()` expands chars like `İ` from 2 bytes to 3 bytes).
        let lower = sentence.to_ascii_lowercase();
        for &(needle, canonical_pred) in PREDICATES {
            if let Some((before, after)) = lower.find(needle).and_then(|pos| {
                let end = pos.checked_add(needle.len())?;
                Some((sentence.get(..pos)?, sentence.get(end..)?))
            }) {
                let subj = trim_relation_endpoint(before);
                let obj = trim_relation_endpoint(after);
                if !subj.is_empty()
                    && !obj.is_empty()
                    && !canonical_text(subj).is_empty()
                    && !canonical_text(obj).is_empty()
                    && subj.split_whitespace().count() <= 5
                    && obj.split_whitespace().count() <= 6
                {
                    out.push(ExtractedRelation {
                        subject: subj.to_owned(),
                        predicate: canonical_pred.to_owned(),
                        object: obj.to_owned(),
                        is_correction,
                    });
                    break;
                }
            }
        }
    }
    out
}

fn trim_relation_endpoint(raw: &str) -> &str {
    raw.trim_matches(|ch: char| ch.is_whitespace() || ch == '"' || ch == '\'')
}

/// Insert a recent item into `working_memory` awaiting consolidation.
pub fn retain_working(
    conn: &mut Connection,
    input: WorkingMemoryInput,
) -> Result<WorkingMemoryItem, MnemopiError> {
    if input.scope_key.trim().is_empty() {
        return Err(MnemopiError::InvalidArgument(
            "scope_key must not be empty".to_owned(),
        ));
    }
    if input.content.trim().is_empty() {
        return Err(MnemopiError::InvalidArgument(
            "working memory content must not be empty".to_owned(),
        ));
    }
    let id = format!("wm_{}", uuid::Uuid::new_v4().simple());
    let created_at_ms = input.created_at_ms.unwrap_or_else(now_unix_ms);
    let created_i64 = u64_to_i64(created_at_ms, "created_at_ms")?;
    let importance = sanitize_finite_f64(input.importance, 0.6, 0.0, 1.0);
    let placement = sanitize_memory_placement(input.placement);

    let embedding = match input.embedding {
        Some(vector) => normalize_vector(&vector)
            .unwrap_or_else(|| hash_ngram_embed(&input.content, DEFAULT_EMBEDDING_DIM)),
        None => hash_ngram_embed(&input.content, DEFAULT_EMBEDDING_DIM),
    };
    let emb_blob = encode_f32_blob(&embedding);
    let bin_vec = encode_binary_sign_vector(&embedding);
    let metadata_json = serde_json::to_string(&input.metadata)?;

    conn.execute(
        "INSERT INTO working_memory
            (id, scope_key, session_id, content, importance, created_at_ms, consolidated,
             placement, metadata_json, embedding_blob, binary_vec)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0, ?7, ?8, ?9, ?10)",
        params![
            id,
            input.scope_key,
            input.session_id,
            input.content,
            importance,
            created_i64,
            region_to_db(placement),
            metadata_json,
            emb_blob,
            bin_vec,
        ],
    )?;

    Ok(WorkingMemoryItem {
        id,
        scope_key: input.scope_key,
        session_id: input.session_id,
        content: input.content,
        importance,
        created_at_ms,
        consolidated: false,
        placement,
        metadata: input.metadata,
        embedding,
    })
}

/// Promote all unconsolidated `working_memory` items in `scope_key` into `episodic_memory`,
/// index them in `fts_episodes`, extract facts/triples, and resolve belief contradictions.
///
/// Each item is promoted completely or not at all. An item that another process promoted or
/// deleted in the meantime is left out.
pub fn consolidate(
    conn: &mut Connection,
    scope_key: &str,
) -> Result<ConsolidationReport, MnemopiError> {
    let pending: Vec<WorkingMemoryItem> = {
        let mut stmt = conn.prepare(
            "SELECT id, scope_key, session_id, content, importance, created_at_ms, consolidated,
                    placement, metadata_json, embedding_blob
             FROM working_memory
             WHERE scope_key = ?1 AND consolidated = 0
             ORDER BY created_at_ms ASC, id ASC",
        )?;
        let rows = stmt.query_map(params![scope_key], |row| {
            let placement_str: String = row.get(7)?;
            let meta_str: String = row.get(8)?;
            let emb_blob: Vec<u8> = row.get(9)?;
            Ok(WorkingMemoryItem {
                id: row.get(0)?,
                scope_key: row.get(1)?,
                session_id: row.get(2)?,
                content: row.get(3)?,
                importance: row.get(4)?,
                created_at_ms: u64::try_from(row.get::<_, i64>(5)?).unwrap_or(0),
                consolidated: row.get::<_, i64>(6)? != 0,
                placement: region_from_db(&placement_str),
                metadata: serde_json::from_str(&meta_str).unwrap_or_else(|_| serde_json::json!({})),
                embedding: decode_f32_blob(&emb_blob),
            })
        })?;
        let mut items = Vec::new();
        for row in rows {
            items.push(row?);
        }
        items
    };

    let mut report = ConsolidationReport::default();

    for item in pending {
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let claimed = tx.execute(
            "UPDATE working_memory SET consolidated = 1 WHERE id = ?1 AND consolidated = 0",
            params![item.id],
        )?;
        if claimed == 0 {
            continue;
        }
        let ep_input = NewEpisodeInput {
            id: None,
            scope_key: item.scope_key.clone(),
            content: item.content.clone(),
            tier: "episodic".to_owned(),
            importance: item.importance,
            created_at_ms: Some(item.created_at_ms),
            embedding: if item.embedding.is_empty() {
                None
            } else {
                Some(item.embedding.clone())
            },
            placement: item.placement,
            metadata: item.metadata.clone(),
        };
        let episode = insert_episode_tx(&tx, ep_input, None)?;
        report.promoted_episode_ids.push(episode.id.clone());

        // Extract deterministic facts, triples, and belief claims.
        let relations = extract_relations_from_text(&episode.content);
        for rel in relations {
            insert_fact_conn(
                &tx,
                &episode.scope_key,
                &episode.id,
                &rel.subject,
                &rel.predicate,
                &rel.object,
                0.85,
                episode.created_at_ms,
            )?;
            report.extracted_facts += 1;

            insert_triple_conn(
                &tx,
                &episode.scope_key,
                &episode.id,
                &rel.subject,
                &rel.predicate,
                &rel.object,
                1.0,
                episode.created_at_ms,
            )?;
            report.extracted_triples += 1;

            // Record functional claims (`is`, `uses`, `targets`, `prefers`, `equals`) into belief_ledger
            // so contradictions during consolidation are automatically detected and resolved!
            if matches!(
                rel.predicate.as_str(),
                "is" | "uses" | "targets" | "prefers" | "equals"
            ) {
                let subject_key = canonical_text(&rel.subject);
                let stance_key = canonical_text(&rel.object);
                if !episode.scope_key.trim().is_empty()
                    && !subject_key.is_empty()
                    && !stance_key.is_empty()
                {
                    let claim_key = format!("{subject_key}:{}", rel.predicate);
                    let digest = hex::encode(Sha256::digest(episode.content.as_bytes()));
                    let outcome = BeliefLedger::observe_tx(
                        &tx,
                        BeliefObservation {
                            scope_key: episode.scope_key.clone(),
                            claim_key,
                            stance: rel.object.clone(),
                            evidence_digest: digest,
                            episode_id: episode.id.clone(),
                            authority: BeliefAuthority::User,
                            is_correction: rel.is_correction,
                            created_at_ms: Some(episode.created_at_ms),
                        },
                    )?;
                    report.beliefs_recorded = report.beliefs_recorded.saturating_add(1);
                    if !outcome.contradicted_belief_ids.is_empty()
                        || !outcome.superseded_belief_ids.is_empty()
                    {
                        report.contradictions_detected =
                            report.contradictions_detected.saturating_add(1);
                    }
                }
            }
        }

        tx.commit()?;
    }

    Ok(report)
}

/// Apply an explicit memory edit mutation (`Update`, `Forget`, or `Invalidate`).
pub fn edit_memory(
    conn: &mut Connection,
    op: MemoryEditOp,
) -> Result<MemoryEditResult, MnemopiError> {
    match op {
        MemoryEditOp::Update {
            episode_id,
            new_content,
            new_embedding,
        } => {
            if new_content.trim().is_empty() {
                return Err(MnemopiError::InvalidArgument(
                    "updated episode content must not be empty".to_owned(),
                ));
            }
            let emb = match new_embedding {
                Some(vector) => normalize_vector(&vector)
                    .unwrap_or_else(|| hash_ngram_embed(&new_content, DEFAULT_EMBEDDING_DIM)),
                None => hash_ngram_embed(&new_content, DEFAULT_EMBEDDING_DIM),
            };
            let emb_blob = encode_f32_blob(&emb);
            let bin_vec = encode_binary_sign_vector(&emb);
            let new_digest = ContentDigest::sha256_of(new_content.as_bytes());
            let new_blob_ref = BlobRef::new(format!("blob:sha256:{}", new_digest.as_hex()))?;
            let now_i64 = u64_to_i64(now_unix_ms(), "last_accessed_ms")?;

            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let existing = get_episode_conn(&tx, &episode_id)?.ok_or_else(|| {
                MnemopiError::NotFound(format!("episode `{episode_id}` not found"))
            })?;
            tx.execute(
                "INSERT OR IGNORE INTO contribution_blobs (scope_key, blob_ref, sha256_hex, bytes)
                 VALUES (?1, ?2, ?3, ?4)",
                params![
                    existing.scope_key,
                    new_blob_ref.as_str(),
                    new_digest.as_hex(),
                    new_content.as_bytes(),
                ],
            )?;
            tx.execute(
                "UPDATE episodic_memory
                 SET content = ?1, embedding_blob = ?2, binary_vec = ?3,
                     content_digest = ?4, blob_ref = ?5, last_accessed_ms = ?6
                 WHERE id = ?7",
                params![
                    new_content,
                    emb_blob,
                    bin_vec,
                    new_digest.as_hex(),
                    new_blob_ref.as_str(),
                    now_i64,
                    episode_id,
                ],
            )?;
            // No deletion would find the old text later, because nothing refers to it any more.
            tx.execute(
                "DELETE FROM contribution_blobs
                 WHERE scope_key = ?1 AND blob_ref = ?2
                   AND blob_ref NOT IN (SELECT blob_ref FROM episodic_memory WHERE scope_key = ?1)",
                params![existing.scope_key, existing.blob_ref.as_str()],
            )?;
            tx.execute(
                "DELETE FROM fts_episodes WHERE episode_id = ?1",
                params![episode_id],
            )?;
            if !existing.forgotten && !existing.invalidated {
                tx.execute(
                    "INSERT INTO fts_episodes (episode_id, content) VALUES (?1, ?2)",
                    params![episode_id, new_content],
                )?;
            }
            tx.commit()?;

            let updated = get_episode_conn(conn, &episode_id)?;
            Ok(MemoryEditResult {
                episode_id,
                action: "update".to_owned(),
                episode: updated,
            })
        }
        MemoryEditOp::Forget { episode_id } => {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let scope_key: String = tx
                .query_row(
                    "UPDATE episodic_memory SET forgotten = 1 WHERE id = ?1 RETURNING scope_key",
                    params![episode_id],
                    |row| row.get(0),
                )
                .optional()?
                .ok_or_else(|| {
                    MnemopiError::NotFound(format!("episode `{episode_id}` not found"))
                })?;
            tx.execute(
                "DELETE FROM fts_episodes WHERE episode_id = ?1",
                params![episode_id],
            )?;
            tx.execute(
                "DELETE FROM facts WHERE episode_id = ?1",
                params![episode_id],
            )?;
            tx.execute(
                "DELETE FROM triples WHERE episode_id = ?1",
                params![episode_id],
            )?;
            BeliefLedger::remove_episodes_tx(&tx, Some(&scope_key), slice::from_ref(&episode_id))?;
            tx.commit()?;

            let updated = get_episode_conn(conn, &episode_id)?;
            Ok(MemoryEditResult {
                episode_id,
                action: "forget".to_owned(),
                episode: updated,
            })
        }
        MemoryEditOp::Invalidate { episode_id, reason } => {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let existing = get_episode_conn(&tx, &episode_id)?.ok_or_else(|| {
                MnemopiError::NotFound(format!("episode `{episode_id}` not found"))
            })?;
            let mut meta = match existing.metadata {
                serde_json::Value::Object(map) => map,
                _ => serde_json::Map::new(),
            };
            meta.insert(
                "invalidation_reason".to_owned(),
                serde_json::Value::String(reason),
            );
            let meta_json = serde_json::to_string(&serde_json::Value::Object(meta))?;

            tx.execute(
                "UPDATE episodic_memory SET invalidated = 1, metadata_json = ?1 WHERE id = ?2",
                params![meta_json, episode_id],
            )?;
            tx.execute(
                "DELETE FROM fts_episodes WHERE episode_id = ?1",
                params![episode_id],
            )?;
            BeliefLedger::invalidate_episode_tx(&tx, &existing.scope_key, &episode_id)?;
            tx.commit()?;

            let updated = get_episode_conn(conn, &episode_id)?;
            Ok(MemoryEditResult {
                episode_id,
                action: "invalidate".to_owned(),
                episode: updated,
            })
        }
    }
}

/// Synthesize a structured reflection over recalled episodes, active beliefs, and triples.
pub fn reflect(
    conn: &mut Connection,
    scope_key: &str,
    query: &str,
    options: &RecallOptions,
) -> Result<ReflectionSummary, MnemopiError> {
    let episodes = polyphonic_recall(conn, scope_key, query, options)?;
    let active_beliefs = BeliefLedger::list_active_beliefs(conn, scope_key)?;

    let ep_ids: std::collections::BTreeSet<&str> =
        episodes.iter().map(|hit| hit.episode.id.as_str()).collect();
    let mut triples = Vec::new();
    {
        let mut stmt = conn.prepare(
            "SELECT id, scope_key, episode_id, subject, predicate, object, weight, created_at_ms
             FROM triples WHERE scope_key = ?1 ORDER BY id ASC",
        )?;
        let rows = stmt.query_map(params![scope_key], |row| {
            Ok(TripleRecord {
                id: row.get(0)?,
                scope_key: row.get(1)?,
                episode_id: row.get(2)?,
                subject: row.get(3)?,
                predicate: row.get(4)?,
                object: row.get(5)?,
                weight: row.get(6)?,
                created_at_ms: u64::try_from(row.get::<_, i64>(7)?).unwrap_or(0),
            })
        })?;
        for row in rows {
            let triple = row?;
            if ep_ids.is_empty() || ep_ids.contains(triple.episode_id.as_str()) {
                triples.push(triple);
            }
        }
    }

    let mut lines = Vec::new();
    lines.push(format!(
        "Reflection for query `{query}` ({} episodes, {} active beliefs, {} triples):",
        episodes.len(),
        active_beliefs.len(),
        triples.len()
    ));
    for hit in &episodes {
        lines.push(format!(
            "- [episode {} score={:.4}] {}",
            hit.episode.id, hit.score, hit.episode.content
        ));
    }
    for belief in &active_beliefs {
        lines.push(format!(
            "- [belief {} conf={:.2}] {} = {}",
            belief.belief_id, belief.confidence, belief.claim_key, belief.stance
        ));
    }
    for triple in &triples {
        lines.push(format!(
            "- [triple] {} {} {}",
            triple.subject, triple.predicate, triple.object
        ));
    }

    Ok(ReflectionSummary {
        scope_key: scope_key.to_owned(),
        query: query.to_owned(),
        episodes,
        active_beliefs,
        triples,
        summary_text: lines.join("\n"),
    })
}
