//! Lifecycle operations: working memory retention, working -> episodic consolidation
//! (with deterministic fact/triple extraction and belief contradiction resolution),
//! structured reflection synthesis, and memory editing (`Update | Forget | Invalidate`).

mod edit;

use std::collections::{BTreeMap, BTreeSet};

use oms_contracts::PromptRegion;
use rusqlite::{Connection, Transaction, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub(crate) use self::edit::{
    EpisodeContentUpdate, EpisodeUpdate, ExplicitBeliefSpec, forget_episode_tx,
    index_episode_relations_and_belief_tx, invalidate_episode_tx,
    replace_episode_explicit_belief_tx, strip_stale_content_metadata, update_episode_tx,
};
use crate::{
    beliefs::{BeliefAuthority, BeliefLedger, BeliefObservation, BeliefRecord},
    db::{
        DEFAULT_EMBEDDING_DIM, EXCHANGE_TIER, EmbeddingFingerprint, Episode, MnemopiError,
        NewEpisodeInput, TripleRecord, WorkingMemoryItem, canonical_text, decode_f32_blob,
        encode_binary_sign_vector, encode_f32_blob, get_episode_conn, hash_ngram_embed,
        insert_episode_tx_with_fingerprint, insert_fact_conn, insert_triple_conn, normalize_vector,
        now_unix_ms, region_from_db, region_to_db, sanitize_finite_f64, sanitize_memory_placement,
        truncate_wal, u64_to_i64,
    },
    recall::{Exchanges, RecallFilter, RecallHit, RecallOptions, recall_with_exchanges_filtered},
};

/// Maximum number of extracted relations persisted per episode (`CS-37`).
pub(crate) const MAX_EXTRACTED_RELATIONS: usize = 32;

/// Context for recording functional beliefs derived from extracted text relations.
pub(crate) struct BeliefRecordCtx<'a> {
    pub(crate) scope_key: &'a str,
    pub(crate) episode_id: &'a str,
    pub(crate) content: &'a str,
    pub(crate) authority: BeliefAuthority,
    pub(crate) timestamp_ms: u64,
}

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
    /// Remove an episode's text, vectors, rewards and everything derived from it. An empty entry
    /// (`forgotten = 1`) stays, so that the episode does not come back.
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
    retain_working_with_fingerprint(conn, input, None)
}

/// Insert a recent item into `working_memory`, persisting the exact [`EmbeddingFingerprint`]
/// of its staged vector so consolidation preserves true per-row embedding provenance.
pub(crate) fn retain_working_with_fingerprint(
    conn: &mut Connection,
    input: WorkingMemoryInput,
    fingerprint: Option<&EmbeddingFingerprint>,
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

    let (embedding, resolved_fp) = match input.embedding {
        Some(vector) => match normalize_vector(&vector) {
            Some(normalized) => {
                let fp = match fingerprint {
                    Some(explicit) if explicit.dimensions == normalized.len() => explicit.clone(),
                    _ => EmbeddingFingerprint::external(normalized.len()),
                };
                (normalized, fp)
            }
            None => (
                hash_ngram_embed(&input.content, DEFAULT_EMBEDDING_DIM),
                EmbeddingFingerprint::hash_ngram(DEFAULT_EMBEDDING_DIM),
            ),
        },
        None => (
            hash_ngram_embed(&input.content, DEFAULT_EMBEDDING_DIM),
            EmbeddingFingerprint::hash_ngram(DEFAULT_EMBEDDING_DIM),
        ),
    };
    let emb_blob = encode_f32_blob(&embedding);
    let bin_vec = encode_binary_sign_vector(&embedding);
    let emb_dim_i64 = i64::try_from(resolved_fp.dimensions).unwrap_or(0);
    let metadata_json = serde_json::to_string(&input.metadata)?;

    conn.execute(
        "INSERT INTO working_memory
            (id, scope_key, session_id, content, importance, created_at_ms, consolidated,
             placement, metadata_json, embedding_blob, binary_vec,
             embedding_provider, embedding_model, embedding_dim, embedding_fingerprint)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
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
            resolved_fp.provider_id,
            resolved_fp.model_id,
            emb_dim_i64,
            resolved_fp.fingerprint_sha256,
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
    consolidate_with_promoted_map(conn, scope_key).map(|(report, _)| report)
}

/// Promote unconsolidated `working_memory` items in `scope_key`, preserving each row's persisted
/// [`EmbeddingFingerprint`] and returning a `working_id -> episode_id` map for exact belief anchoring.
pub(crate) fn consolidate_with_promoted_map(
    conn: &mut Connection,
    scope_key: &str,
) -> Result<(ConsolidationReport, BTreeMap<String, String>), MnemopiError> {
    let pending: Vec<(WorkingMemoryItem, Option<EmbeddingFingerprint>)> = {
        let mut stmt = conn.prepare(
            "SELECT id, scope_key, session_id, content, importance, created_at_ms, consolidated,
                    placement, metadata_json, embedding_blob,
                    embedding_provider, embedding_model, embedding_dim, embedding_fingerprint
             FROM working_memory
             WHERE scope_key = ?1 AND consolidated = 0
             ORDER BY created_at_ms ASC, id ASC",
        )?;
        let rows = stmt.query_map(params![scope_key], |row| {
            let placement_str: String = row.get(7)?;
            let meta_str: String = row.get(8)?;
            let emb_blob: Vec<u8> = row.get(9)?;
            let emb_provider: String = row.get(10)?;
            let emb_model: String = row.get(11)?;
            let emb_dim_i64: i64 = row.get(12)?;
            let emb_fp_sha: String = row.get(13)?;
            let embedding = decode_f32_blob(&emb_blob);
            let row_fp = if !emb_provider.is_empty()
                && !emb_model.is_empty()
                && !emb_fp_sha.is_empty()
                && usize::try_from(emb_dim_i64).ok() == Some(embedding.len())
            {
                Some(EmbeddingFingerprint {
                    provider_id: emb_provider,
                    model_id: emb_model,
                    dimensions: embedding.len(),
                    fingerprint_sha256: emb_fp_sha,
                })
            } else {
                None
            };
            let item = WorkingMemoryItem {
                id: row.get(0)?,
                scope_key: row.get(1)?,
                session_id: row.get(2)?,
                content: row.get(3)?,
                importance: row.get(4)?,
                created_at_ms: u64::try_from(row.get::<_, i64>(5)?).unwrap_or(0),
                consolidated: row.get::<_, i64>(6)? != 0,
                placement: region_from_db(&placement_str),
                metadata: serde_json::from_str(&meta_str).unwrap_or_else(|_| serde_json::json!({})),
                embedding,
            };
            Ok((item, row_fp))
        })?;
        let mut items = Vec::new();
        for row in rows {
            items.push(row?);
        }
        items
    };

    let mut report = ConsolidationReport::default();
    let mut promoted_by_working_id = BTreeMap::new();

    for (item, row_fp) in pending {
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
        let episode = insert_episode_tx_with_fingerprint(&tx, ep_input, None, row_fp.as_ref())?;
        promoted_by_working_id.insert(item.id.clone(), episode.id.clone());
        report.promoted_episode_ids.push(episode.id.clone());

        // Extract deterministic facts, triples, and belief claims.
        let relations = extract_relations_from_text(&episode.content);
        for rel in &relations {
            insert_relation_fact_and_triple_tx(
                &tx,
                &episode.scope_key,
                &episode.id,
                rel,
                episode.created_at_ms,
            )?;
            report.extracted_facts += 1;
            report.extracted_triples += 1;
        }
        let belief_ctx = BeliefRecordCtx {
            scope_key: &episode.scope_key,
            episode_id: &episode.id,
            content: &episode.content,
            authority: BeliefAuthority::User,
            timestamp_ms: episode.created_at_ms,
        };
        let (recorded, contradictions) = record_extracted_beliefs_tx(&tx, &belief_ctx, &relations)?;
        report.beliefs_recorded = report.beliefs_recorded.saturating_add(recorded);
        report.contradictions_detected = report
            .contradictions_detected
            .saturating_add(contradictions);

        tx.commit()?;
    }

    Ok((report, promoted_by_working_id))
}

/// Returns `true` for predicates whose extracted `(subject, predicate, object)` relations map to
/// single-valued functional belief slots in `belief_ledger`.
pub(crate) fn is_functional_belief_predicate(predicate: &str) -> bool {
    matches!(predicate, "is" | "uses" | "targets" | "prefers" | "equals")
}

/// Insert one extracted relation into both `facts` and `triples` inside an active transaction.
pub(crate) fn insert_relation_fact_and_triple_tx(
    tx: &Transaction<'_>,
    scope_key: &str,
    episode_id: &str,
    rel: &ExtractedRelation,
    timestamp_ms: u64,
) -> Result<(), MnemopiError> {
    insert_fact_conn(
        tx,
        scope_key,
        episode_id,
        &rel.subject,
        &rel.predicate,
        &rel.object,
        0.85,
        timestamp_ms,
    )?;
    insert_triple_conn(
        tx,
        scope_key,
        episode_id,
        &rel.subject,
        &rel.predicate,
        &rel.object,
        1.0,
        timestamp_ms,
    )?;
    Ok(())
}

/// Record functional belief claims extracted from `relations` into `belief_ledger`.
/// Returns `(beliefs_recorded, contradictions_or_supersessions)`.
pub(crate) fn record_extracted_beliefs_tx(
    tx: &Transaction<'_>,
    ctx: &BeliefRecordCtx<'_>,
    relations: &[ExtractedRelation],
) -> Result<(usize, usize), MnemopiError> {
    let mut recorded = 0_usize;
    let mut contradictions = 0_usize;
    let evidence_digest = if ctx.authority == BeliefAuthority::Inferred {
        String::new()
    } else {
        hex::encode(Sha256::digest(ctx.content.as_bytes()))
    };
    for rel in relations {
        if !is_functional_belief_predicate(&rel.predicate) {
            continue;
        }
        let subject_key = canonical_text(&rel.subject);
        let stance_key = canonical_text(&rel.object);
        if ctx.scope_key.trim().is_empty() || subject_key.is_empty() || stance_key.is_empty() {
            continue;
        }
        let claim_key = format!("{subject_key}:{}", rel.predicate);
        let outcome = BeliefLedger::observe_tx(
            tx,
            BeliefObservation {
                scope_key: ctx.scope_key.to_owned(),
                claim_key,
                stance: rel.object.clone(),
                evidence_digest: evidence_digest.clone(),
                episode_id: ctx.episode_id.to_owned(),
                authority: ctx.authority,
                is_correction: rel.is_correction,
                created_at_ms: Some(ctx.timestamp_ms),
            },
        )?;
        recorded = recorded.saturating_add(1);
        if !outcome.contradicted_belief_ids.is_empty() || !outcome.superseded_belief_ids.is_empty()
        {
            contradictions = contradictions.saturating_add(1);
        }
    }
    Ok((recorded, contradictions))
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
            let now_ms = now_unix_ms();
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let existing = get_episode_conn(&tx, &episode_id)?.ok_or_else(|| {
                MnemopiError::NotFound(format!("episode `{episode_id}` not found"))
            })?;
            let content_changed = new_content != existing.content;
            let mut new_metadata = existing.metadata.clone();
            if content_changed {
                if let serde_json::Value::Object(ref mut map) = new_metadata {
                    strip_stale_content_metadata(map);
                }
            }
            let content_update = if content_changed || new_embedding.is_some() {
                Some(EpisodeContentUpdate {
                    new_content: &new_content,
                    new_embedding: new_embedding.as_deref(),
                    recalled_text: None,
                    belief_authority: BeliefAuthority::User,
                    explicit_belief: None,
                })
            } else {
                None
            };
            let update = EpisodeUpdate {
                content: content_update,
                new_importance: existing.importance,
                new_metadata: &new_metadata,
                now_ms,
            };
            update_episode_tx(&tx, &existing, &update)?;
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
            let existing = get_episode_conn(&tx, &episode_id)?.ok_or_else(|| {
                MnemopiError::NotFound(format!("episode `{episode_id}` not found"))
            })?;
            forget_episode_tx(&tx, &existing, &existing.metadata)?;
            tx.commit()?;
            truncate_wal(conn)?;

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
            let mut meta = match existing.metadata.clone() {
                serde_json::Value::Object(map) => map,
                _ => serde_json::Map::new(),
            };
            meta.insert(
                "invalidation_reason".to_owned(),
                serde_json::Value::String(reason),
            );
            let new_metadata = serde_json::Value::Object(meta);
            invalidate_episode_tx(&tx, &existing, &new_metadata)?;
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
    reflect_with_exchanges(
        conn,
        scope_key,
        query,
        options,
        Exchanges::All,
        &RecallFilter::default(),
    )
}

/// Synthesize a structured reflection parameterized by exchange allowance and [`RecallFilter`].
pub(crate) fn reflect_with_exchanges(
    conn: &mut Connection,
    scope_key: &str,
    query: &str,
    options: &RecallOptions,
    exchanges: Exchanges,
    filter: &RecallFilter,
) -> Result<ReflectionSummary, MnemopiError> {
    let include_exchanges = exchanges.include_exchanges();
    let episodes =
        recall_with_exchanges_filtered(conn, scope_key, query, options, exchanges, filter)?;

    let ep_id_list: Vec<&str> = episodes.iter().map(|hit| hit.episode.id.as_str()).collect();
    let ep_ids: BTreeSet<&str> = ep_id_list.iter().copied().collect();
    let active_beliefs =
        BeliefLedger::list_active_beliefs_for_episodes(conn, scope_key, &ep_id_list)?;

    let mut triples = Vec::new();
    if !ep_ids.is_empty() {
        let mut stmt = conn.prepare(
            "SELECT t.id, t.scope_key, t.episode_id, t.subject, t.predicate, t.object,
                    t.weight, t.created_at_ms
             FROM triples t
             JOIN episodic_memory e ON e.id = t.episode_id
             WHERE t.scope_key = ?1
               AND e.scope_key = ?1
               AND e.forgotten = 0
               AND e.invalidated = 0
               AND (?2 OR e.tier != ?3)
             ORDER BY t.id ASC",
        )?;
        let rows = stmt.query_map(
            params![scope_key, include_exchanges, EXCHANGE_TIER],
            |row| {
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
            },
        )?;
        for row in rows {
            let triple = row?;
            if ep_ids.contains(triple.episode_id.as_str()) {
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
