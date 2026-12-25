//! Tagged scoped recall (`recall_scoped`) and direct dense+lexical hybrid recall (`hybrid_recall`).

use std::collections::{BTreeMap, BTreeSet};

use oms_contracts::ExecutionContextScope;
use oms_mnemopi_kernel::NUM_POLYPHONIC_VOICES;
use rusqlite::params;

use super::{MemoryVisibilityScope, ScopedRecallHit, ScopedRecallOptions, ScopedRecallResult};
use crate::{
    MnemopiMemorySystem,
    beliefs::{BeliefLedger, BeliefRecord},
    consolidate::ReflectionSummary,
    db::{
        EXCHANGE_TIER, EmbeddingFingerprint, MnemopiError, TripleRecord, cosine_similarity,
        now_unix_ms, scope_key, tokenize_words, u64_to_i64,
    },
    embeddings::{HybridRecallHit, HybridRerankConfig, hybrid_dense_lexical_recall},
    recall::{
        Exchanges, POLYPHONIC_RRF_K, RecallFilter, RecallHit, mmr_rerank,
        polyphonic_recall_candidates, record_access,
    },
};

/// Maximum triples collected during a scoped reflection synthesis (`CS-37`).
const MAX_SCOPED_REFLECT_TRIPLES: usize = 64;

/// Maximum hybrid candidates fetched per scope before fusion and MMR selection (`CS-37`).
const MAX_SCOPED_HYBRID_CANDIDATES: usize = 256;

/// Relative weight for scale-normalized polyphonic RRF scores during hybrid fusion.
const POLY_FUSION_WEIGHT: f64 = 0.5;

/// Relative weight for hybrid dense+BM25 scores during hybrid fusion.
const HYBRID_FUSION_WEIGHT: f64 = 0.5;

fn content_word_set(text: &str) -> BTreeSet<String> {
    tokenize_words(text)
        .into_iter()
        .filter(|word| word.len() >= 2)
        .collect()
}

#[expect(
    clippy::cast_precision_loss,
    reason = "word counts of in-memory episodes stay far below 2^53"
)]
fn word_set_jaccard(lhs: &BTreeSet<String>, rhs: &BTreeSet<String>) -> f64 {
    if lhs.is_empty() || rhs.is_empty() {
        return 0.0;
    }
    let intersection = lhs.intersection(rhs).count();
    let union = lhs.len() + rhs.len() - intersection;
    if union == 0 {
        0.0
    } else {
        (intersection as f64) / (union as f64)
    }
}

/// Theoretical 5-voice RRF ceiling (`NUM_POLYPHONIC_VOICES / (rrf_k + 1)`) used to map
/// polyphonic scores onto the same `[0.0, 1.0] * belief_factor * reward_multiplier` scale as
/// hybrid dense+BM25 scores so joint and single-source hits fuse monotonically.
#[expect(
    clippy::cast_precision_loss,
    reason = "NUM_POLYPHONIC_VOICES is 5 and safe_rrf_k feeds a smooth normalization denominator"
)]
fn polyphonic_rrf_ceiling(rrf_k: f64) -> f64 {
    let safe_k = if rrf_k.is_finite() && rrf_k >= 0.0 {
        rrf_k.round().min(1.0e12)
    } else {
        POLYPHONIC_RRF_K
    };
    let ceiling = (NUM_POLYPHONIC_VOICES as f64) / (safe_k + 1.0);
    if ceiling.is_finite() && ceiling > 0.0 {
        ceiling
    } else {
        (NUM_POLYPHONIC_VOICES as f64) / (POLYPHONIC_RRF_K + 1.0)
    }
}

fn sanitize_positive_score(score: f64) -> f64 {
    if score.is_finite() && score > 0.0 {
        score
    } else {
        0.0
    }
}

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
        let exchanges = if opts.include_exchanges {
            Exchanges::All
        } else {
            Exchanges::None
        };

        tokio::task::spawn_blocking(move || {
            let mut conn = store.lock()?;
            let mut recall_opts = opts.recall.clone();
            recall_opts.query_embedding = Some(query_embedding.clone());
            recall_opts.exclude_session = recall_opts.exclude_session.or_else(|| {
                opts.hybrid_rerank
                    .as_ref()
                    .and_then(|cfg| cfg.exclude_session)
            });

            let poly_rrf_ceiling = polyphonic_rrf_ceiling(recall_opts.rrf_k);
            let mut scoped_hits: Vec<ScopedRecallHit> = Vec::new();
            let mut all_active_beliefs: Vec<BeliefRecord> = Vec::new();
            let mut all_triples: Vec<TripleRecord> = Vec::new();

            for (scope_tag, skey) in &targets {
                if recall_opts.top_k > 0 {
                    let poly_hits = polyphonic_recall_candidates(
                        &conn,
                        skey,
                        &query_owned,
                        &recall_opts,
                        exchanges,
                        &RecallFilter::default(),
                    )?;

                    if let Some(ref hybrid_cfg) = opts.hybrid_rerank {
                        let mut cfg = hybrid_cfg.clone();
                        cfg.include_exchanges = opts.include_exchanges;
                        cfg.exclude_session = recall_opts.exclude_session.or(cfg.exclude_session);
                        let hybrid_limit = recall_opts
                            .top_k
                            .saturating_mul(4)
                            .clamp(32, MAX_SCOPED_HYBRID_CANDIDATES);
                        let hybrid_hits = hybrid_dense_lexical_recall(
                            &conn,
                            skey,
                            &query_owned,
                            &query_embedding,
                            hybrid_limit,
                            &cfg,
                        )?;
                        let mut hybrid_by_id: BTreeMap<String, HybridRecallHit> = BTreeMap::new();
                        for hhit in hybrid_hits {
                            hybrid_by_id.insert(hhit.episode.id.clone(), hhit);
                        }

                        let mut seen_ids = BTreeSet::new();
                        for mut hit in poly_hits {
                            seen_ids.insert(hit.episode.id.clone());
                            let dense_cosine =
                                cosine_similarity(&query_embedding, &hit.episode.embedding);
                            let poly_norm = sanitize_positive_score(hit.score / poly_rrf_ceiling);
                            let (fused_score, hybrid_score) =
                                if let Some(hhit) = hybrid_by_id.remove(&hit.episode.id) {
                                    let hybrid_final = sanitize_positive_score(hhit.score);
                                    (
                                        POLY_FUSION_WEIGHT * poly_norm
                                            + HYBRID_FUSION_WEIGHT * hybrid_final,
                                        Some(hhit.hybrid_score),
                                    )
                                } else {
                                    (POLY_FUSION_WEIGHT * poly_norm, None)
                                };
                            hit.score = fused_score;
                            scoped_hits.push(ScopedRecallHit {
                                visibility: *scope_tag,
                                hit,
                                dense_cosine,
                                hybrid_score,
                            });
                        }

                        // Surface hybrid-only candidates on the same monotonic scale so weaker
                        // hybrid-only hits cannot outrank joint hits, and defer MMR until after fusion.
                        for (ep_id, hhit) in hybrid_by_id {
                            if !seen_ids.insert(ep_id) {
                                continue;
                            }
                            let dense_cosine = hhit.dense_cosine;
                            let hscore = hhit.hybrid_score;
                            let hybrid_final = sanitize_positive_score(hhit.score);
                            let synthesized_hit = RecallHit {
                                episode: hhit.episode,
                                score: HYBRID_FUSION_WEIGHT * hybrid_final,
                                rrf_score: 0.0,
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
                    } else {
                        for hit in poly_hits {
                            let dense_cosine =
                                cosine_similarity(&query_embedding, &hit.episode.embedding);
                            scoped_hits.push(ScopedRecallHit {
                                visibility: *scope_tag,
                                hit,
                                dense_cosine,
                                hybrid_score: None,
                            });
                        }
                    }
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

            // Apply a single unified MMR + near-duplicate pass AFTER score fusion so hybrid-only
            // near-duplicates cannot bypass MMR diversity filtering.
            let with_words: Vec<(ScopedRecallHit, BTreeSet<String>)> = scoped_hits
                .into_iter()
                .map(|item| {
                    let words = content_word_set(&item.hit.episode.content);
                    (item, words)
                })
                .collect();
            let scoped_hits: Vec<ScopedRecallHit> = mmr_rerank(
                with_words,
                recall_opts.top_k,
                recall_opts.mmr_lambda,
                recall_opts.near_duplicate_jaccard,
                |(item, _)| item.hit.score,
                |(_, lhs), (_, rhs)| word_set_jaccard(lhs, rhs),
            )
            .into_iter()
            .map(|(item, _)| item)
            .collect();

            if !scoped_hits.is_empty() {
                let now_ms = recall_opts.now_ms.unwrap_or_else(now_unix_ms);
                let now_i64 = u64_to_i64(now_ms, "last_accessed_ms")?;
                let accessed: Vec<RecallHit> =
                    scoped_hits.iter().map(|item| item.hit.clone()).collect();
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "access statistics are best-effort and must not fail a completed recall"
                )]
                let _ = record_access(&mut conn, &accessed, now_i64);
            }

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
