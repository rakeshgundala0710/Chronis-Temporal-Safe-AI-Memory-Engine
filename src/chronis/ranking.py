from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from chronis.models import RetrievalHit, parse_utc_datetime


def compute_rrf_score(
    ranks: Sequence[Tuple[Optional[int], float]],
    k: int = 60,
) -> float:
    """Compute weighted Reciprocal Rank Fusion score.

    Formula:
        RRF_score(d) = sum_{i} (weight_i / (k + rank_i(d)))

    where rank_i(d) is 1-based rank in ranking list i (omitted if absent).
    """
    if k <= 0:
        raise ValueError("RRF smoothing constant k must be positive.")
    score = 0.0
    for rank, weight in ranks:
        if rank is not None and rank >= 1 and weight > 0.0:
            score += weight / float(k + rank)
    return score


def fuse_rankings(
    bm25_ranked: Sequence[Tuple[str, float]],
    semantic_ranked: Sequence[Tuple[str, float]],
    hit_lookup: Dict[str, RetrievalHit],
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    semantic_weight: float = 1.0,
    top_k: int = 5,
) -> List[RetrievalHit]:
    """Fuse BM25 and semantic rankings via RRF with deterministic tie-breaking.

    Tie-break order (descending score / recency, ascending id):
    1. Higher RRF score.
    2. Higher maximum normalized component score (bm25 vs semantic).
    3. More recent event timestamp.
    4. Lexicographically smaller document ID (fully deterministic).
    """
    bm25_ranks: Dict[str, int] = {}
    bm25_scores: Dict[str, float] = {}
    seen_bm25 = set()
    rank = 1
    for doc_id, score in bm25_ranked:
        if doc_id in seen_bm25 or doc_id not in hit_lookup:
            continue
        seen_bm25.add(doc_id)
        bm25_ranks[doc_id] = rank
        bm25_scores[doc_id] = float(score)
        rank += 1

    sem_ranks: Dict[str, int] = {}
    sem_scores: Dict[str, float] = {}
    seen_sem = set()
    rank = 1
    for doc_id, score in semantic_ranked:
        if doc_id in seen_sem or doc_id not in hit_lookup:
            continue
        seen_sem.add(doc_id)
        sem_ranks[doc_id] = rank
        sem_scores[doc_id] = float(score)
        rank += 1

    candidate_ids = sorted(set(bm25_ranks.keys()) | set(sem_ranks.keys()))
    max_bm25 = max(bm25_scores.values()) if bm25_scores else 1.0
    if max_bm25 <= 0.0:
        max_bm25 = 1.0

    fused: List[Tuple[Tuple[float, float, float, str], RetrievalHit]] = []
    for doc_id in candidate_ids:
        base = hit_lookup[doc_id]
        b_rank = bm25_ranks.get(doc_id)
        s_rank = sem_ranks.get(doc_id)
        b_score = bm25_scores.get(doc_id, 0.0)
        s_score = sem_scores.get(doc_id, 0.0)
        rrf = compute_rrf_score(
            [(b_rank, bm25_weight), (s_rank, semantic_weight)],
            k=rrf_k,
        )
        norm_component = max(b_score / max_bm25, max(0.0, s_score))
        ts_epoch = parse_utc_datetime(base.timestamp).timestamp()
        hit = base.model_copy(
            update={
                "bm25_score": round(b_score, 6),
                "semantic_score": round(s_score, 6),
                "rrf_score": round(rrf, 8),
                "bm25_rank": b_rank,
                "semantic_rank": s_rank,
                "retrieval_method": "hybrid_rrf",
            }
        )
        sort_key = (-rrf, -norm_component, -ts_epoch, doc_id)
        fused.append((sort_key, hit))

    fused.sort(key=lambda item: item[0])
    results: List[RetrievalHit] = []
    for idx, (_, hit) in enumerate(fused[:top_k], start=1):
        results.append(hit.model_copy(update={"final_rank": idx}))
    return results
