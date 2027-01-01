from __future__ import annotations

from chronis.answering import MemoryEngine
from chronis.models import RetrievalHit
from chronis.ranking import compute_rrf_score, fuse_rankings


def test_rrf_formula_and_deterministic_tie_breaking() -> None:
    assert abs(compute_rrf_score([(1, 1.0), (1, 1.0)], k=60) - (2.0 / 61.0)) < 1e-12
    assert abs(compute_rrf_score([(1, 1.0), (None, 1.0)], k=60) - (1.0 / 61.0)) < 1e-12

    h1 = RetrievalHit(
        id="M010", timestamp="2026-02-01T00:00:00Z", recorded_at="2026-02-01T00:00:00Z",
        speaker="user", subject="user", text="alpha", session_id="S1",
    )
    h2 = RetrievalHit(
        id="M002", timestamp="2026-02-01T00:00:00Z", recorded_at="2026-02-01T00:00:00Z",
        speaker="user", subject="user", text="beta", session_id="S1",
    )

    fused = fuse_rankings(
        bm25_ranked=[("M010", 2.0), ("M002", 1.0)],
        semantic_ranked=[("M002", 1.0), ("M010", 0.5)],
        hit_lookup={"M010": h1, "M002": h2},
        rrf_k=60,
        top_k=5,
    )
    assert [h.id for h in fused] == ["M002", "M010"]


def test_exact_keyword_and_hybrid_deduplication(engine: MemoryEngine) -> None:
    hits = engine.retrieve("What caused incident ticket CHRONIS-409?", method="hybrid", top_k=5)
    assert hits[0].id == "M044"

    ids = [h.id for h in hits]
    assert len(ids) == len(set(ids))

    assert hits[0].embedding_backend == "tfidf_svd_fallback"


def test_speaker_vs_subject_preservation(engine: MemoryEngine) -> None:
    resp, hits, _ = engine.answer("What drink does Meera prefer in the morning?", method="hybrid")
    assert resp.status.value == "supported"
    assert "M002" in resp.evidence_ids
    assert "matcha tea" in resp.answer.lower()
    assert "ravi" in resp.answer.lower()
    assert "meera" in resp.answer.lower()
    assert all(h.subject == "meera" for h in hits)

    ravi_hits = engine.retrieve("morning drink", method="hybrid", subject="ravi")
    assert not any(h.id == "M002" for h in ravi_hits)


def test_semantic_baseline_executes(engine: MemoryEngine) -> None:
    hits = engine.retrieve("morning beverage coffee tea", method="semantic_only", top_k=5)
    assert len(hits) >= 1
    assert hits[0].retrieval_method == "semantic_only"
