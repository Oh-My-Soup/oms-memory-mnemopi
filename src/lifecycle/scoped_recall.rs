//! Tagged scoped recall (`recall_scoped`) and direct dense+lexical hybrid recall (`hybrid_recall`).

use std::collections::{BTreeMap, BTreeSet};

use oms_contracts::ExecutionContextScope;
use rusqlite::params;

use super::{MemoryVisibilityScope, ScopedRecallHit, ScopedRecallOptions, ScopedRecallResult};
use crate::{
    MnemopiMemorySystem,
    beliefs::{BeliefLedger, BeliefRecord},
    consolidate::ReflectionSummary,
    db::{
        EXCHANGE_TIER, EmbeddingFingerprint, MnemopiError, TripleRecord, cosine_similarity,
        scope_key,
    },
    embeddings::{HybridRecallHit, HybridRerankConfig, hybrid_dense_lexical_recall},
    recall::{RecallHit, recall_with_few_exchanges},
};

/// Maximum triples collected during a scoped reflection synthesis (`CS-37`).
const MAX_SCOPED_REFLECT_TRIPLES: usize = 64;

impl MnemopiMemorySystem {
    /// Execute tagged scoped recall across [`MemoryVisibilityScope::Project`],
    /// [`MemoryVisibilityScope::Global`], or [`MemoryVisibilityScope::Combined`] using the
    /// active [`crate::embeddings::EmbeddingProvider`] and optional hybrid dense+BM25 reranking.
    ///
    /// Strictly enforces workspace isolation: sibling project scopes are never queried.
    pub async fn recall_scoped(
        &self,
        project_scope: &ExecutionContextScope,
        visibility: MemoryVisibilityScope,
        query: &str,
        options: &ScopedRecallOptions,
    ) -> Result<ScopedRecallResult, MnemopiError> {
        let (query_embedding, fingerprint, used_provider_embedding) =
            if let Some(ref explicit) = options.recall.query_embedding {
                (
                    explicit.clone(),
                    EmbeddingFingerprint::external(explicit.len()),
                    false,
                )
            } else {
                self.embed_text_best_effort(query).await
            };

        let store = self.store.clone();
        let targets = visibility.resolve_read_targets(project_scope);
        let query_owned = query.to_owned();
        let opts = options.clone();
        let max_exchanges = if opts.include_exchanges {
            usize::MAX
        } else {
            0
        };

        tokio::task::spawn_blocking(move || {
            let mut conn = store.lock()?;
            let mut recall_opts = opts.recall.clone();
            recall_opts.query_embedding = Some(query_embedding.clone());

            let mut scoped_hits: Vec<ScopedRecallHit> = Vec::new();
            let mut all_active_beliefs: Vec<BeliefRecord> = Vec::new();
            let mut all_triples: Vec<TripleRecord> = Vec::new();

            for (scope_tag, skey) in &targets {
                let mut hybrid_by_id: BTreeMap<String, HybridRecallHit> = BTreeMap::new();
                if let Some(ref hybrid_cfg) = opts.hybrid_rerank {
                    let mut cfg = hybrid_cfg.clone();
                    cfg.include_exchanges = opts.include_exchanges;
                    let hybrid_hits = hybrid_dense_lexical_recall(
                        &conn,
                        skey,
                        &query_owned,
                        &query_embedding,
                        recall_opts.top_k.max(16),
                        &cfg,
                    )?;
                    for hhit in hybrid_hits {
                        hybrid_by_id.insert(hhit.episode.id.clone(), hhit);
                    }
                }

                let poly_hits = recall_with_few_exchanges(
                    &mut conn,
                    skey,
                    &query_owned,
                    &recall_opts,
                    max_exchanges,
                )?;
                let mut seen_ids = BTreeSet::new();

                for mut hit in poly_hits {
                    seen_ids.insert(hit.episode.id.clone());
                    let dense_cosine = cosine_similarity(&query_embedding, &hit.episode.embedding);
                    let hybrid_score = if let Some(hhit) = hybrid_by_id.remove(&hit.episode.id) {
                        hit.score = f64::midpoint(hit.score, hhit.score);
                        Some(hhit.hybrid_score)
                    } else {
                        None
                    };
                    scoped_hits.push(ScopedRecallHit {
                        visibility: *scope_tag,
                        hit,
                        dense_cosine,
                        hybrid_score,
                    });
                }

                // Surface strong hybrid dense/lexical hits that weren't already in polyphonic top-K.
                for (ep_id, hhit) in hybrid_by_id {
                    if !seen_ids.insert(ep_id) {
                        continue;
                    }
                    let dense_cosine = hhit.dense_cosine;
                    let hscore = hhit.hybrid_score;
                    let synthesized_hit = RecallHit {
                        episode: hhit.episode,
                        score: hhit.score,
                        rrf_score: hhit.hybrid_score,
                        voice_scores: BTreeMap::new(),
                        belief_status: hhit.belief_status,
                        wilson_lower_bound: hhit.wilson_lower_bound,
                        reward_multiplier: hhit.reward_multiplier,
                    };
                    scoped_hits.push(ScopedRecallHit {
                        visibility: *scope_tag,
                        hit: synthesized_hit,
                        dense_cosine,
                        hybrid_score: Some(hscore),
                    });
                }

                if opts.include_reflection {
                    let beliefs = BeliefLedger::list_active_beliefs(&conn, skey)?;
                    all_active_beliefs.extend(beliefs);

                    let mut stmt = conn.prepare(
                        "SELECT t.id, t.scope_key, t.episode_id, t.subject, t.predicate, t.object,
                                t.weight, t.created_at_ms
                         FROM triples t
                         JOIN episodic_memory e ON e.id = t.episode_id
                         WHERE t.scope_key = ?1
                           AND e.forgotten = 0
                           AND e.invalidated = 0
                           AND (?2 OR e.tier != ?3)
                         ORDER BY t.id ASC
                         LIMIT ?4",
                    )?;
                    let cap = i64::try_from(MAX_SCOPED_REFLECT_TRIPLES).unwrap_or(64);
                    let rows = stmt.query_map(
                        params![skey, opts.include_exchanges, EXCHANGE_TIER, cap],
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
                        if all_triples.len() < MAX_SCOPED_REFLECT_TRIPLES {
                            all_triples.push(row?);
                        }
                    }
                }
            }

            scoped_hits.sort_by(|lhs, rhs| {
                rhs.hit
                    .score
                    .total_cmp(&lhs.hit.score)
                    .then_with(|| {
                        rhs.hit
                            .episode
                            .created_at_ms
                            .cmp(&lhs.hit.episode.created_at_ms)
                    })
                    .then_with(|| lhs.hit.episode.id.cmp(&rhs.hit.episode.id))
            });
            scoped_hits.truncate(recall_opts.top_k);

            let reflection = if opts.include_reflection {
                let mut lines = vec![format!(
                    "Scoped reflection ({visibility}) for `{query_owned}`:"
                )];
                for item in &scoped_hits {
                    lines.push(format!(
                        "- [episode/{} {} score={:.4}] {}",
                        item.visibility,
                        item.hit.episode.id,
                        item.hit.score,
                        item.hit.episode.content
                    ));
                }
                for belief in &all_active_beliefs {
                    lines.push(format!(
                        "- [belief {} conf={:.2}] {} = {}",
                        belief.belief_id, belief.confidence, belief.claim_key, belief.stance
                    ));
                }
                for triple in &all_triples {
                    lines.push(format!(
                        "- [triple] {} {} {}",
                        triple.subject, triple.predicate, triple.object
                    ));
                }
                let episodes: Vec<RecallHit> =
                    scoped_hits.iter().map(|item| item.hit.clone()).collect();
                let scope_label = targets
                    .iter()
                    .map(|(_, skey)| skey.as_str())
                    .collect::<Vec<_>>()
                    .join("+");
                Some(ReflectionSummary {
                    scope_key: scope_label,
                    query: query_owned,
                    episodes,
                    active_beliefs: all_active_beliefs,
                    triples: all_triples,
                    summary_text: lines.join("\n"),
                })
            } else {
                None
            };

            Ok(ScopedRecallResult {
                visibility,
                hits: scoped_hits,
                reflection,
                embedding_fingerprint: fingerprint,
                used_provider_embedding,
            })
        })
        .await
        .map_err(|error| MnemopiError::Internal(format!("recall_scoped task failed: {error}")))?
    }

    /// Execute direct dense-cosine + FTS5 BM25 hybrid recall using the configured
    /// [`crate::embeddings::EmbeddingProvider`].
    pub async fn hybrid_recall(
        &self,
        scope: &ExecutionContextScope,
        query: &str,
        top_k: usize,
        config: &HybridRerankConfig,
    ) -> Result<Vec<HybridRecallHit>, MnemopiError> {
        let (query_vec, _, _) = self.embed_text_best_effort(query).await;
        let store = self.store.clone();
        let skey = scope_key(scope);
        let query_owned = query.to_owned();
        let cfg = config.clone();

        tokio::task::spawn_blocking(move || {
            let conn = store.lock()?;
            hybrid_dense_lexical_recall(&conn, &skey, &query_owned, &query_vec, top_k, &cfg)
        })
        .await
        .map_err(|error| MnemopiError::Internal(format!("hybrid_recall task failed: {error}")))?
    }
}
