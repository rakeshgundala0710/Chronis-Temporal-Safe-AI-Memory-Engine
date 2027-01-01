from __future__ import annotations

from pathlib import Path

import pytest

from chronis.answering import MemoryEngine
from chronis.validation import validate_answer_payload


def test_deleted_and_off_record_never_enter_active_indexes(engine: MemoryEngine) -> None:
    protected_ids = {"M008", "M020", "M028", "M030", "M045", "M047"}
    active_ids = engine.store.get_active_id_set()
    assert not (protected_ids & active_ids)
    assert not (protected_ids & engine.retriever.bm25_index.doc_ids)
    assert not (protected_ids & engine.retriever.vector_index.doc_ids)


def test_delete_propagates_across_all_paths_and_restarts(
    tmp_path: Path, dataset_path: Path
) -> None:
    db_path = tmp_path / "restart_test.db"
    eng = MemoryEngine(db_path=db_path, embedding_mode="tfidf_svd_fallback")
    try:
        eng.ingest(dataset_path, reset_store=True)

        assert any(h.id == "M048" for h in eng.retrieve("MikroTik-RB5009 backup router", method="bm25_only"))
        assert any(h.id == "M048" for h in eng.retrieve("MikroTik-RB5009 backup router", method="semantic_only"))
        assert any(h.id == "M048" for h in eng.retrieve("MikroTik-RB5009 backup router", method="hybrid"))
        eng.store.set_cached_summary("router_sum", "Router is MikroTik-RB5009.", ["M048"])
        assert eng.store.get_cached_summary("router_sum") is not None

        result = eng.delete("M048", reason="privacy_request")
        assert result.success is True
        assert result.existed_in_active is True
        assert result.removed_from_bm25 is True
        assert result.removed_from_vector is True
        assert result.invalidated_cache_entries == 1

        assert not any(h.id == "M048" for h in eng.retrieve("MikroTik-RB5009 backup router", method="bm25_only"))
        assert not any(h.id == "M048" for h in eng.retrieve("MikroTik-RB5009 backup router", method="semantic_only"))
        assert not any(h.id == "M048" for h in eng.retrieve("MikroTik-RB5009 backup router", method="hybrid"))

        assert eng.store.get_cached_summary("router_sum") is None

        fake_payload = {
            "answer": "Backup router is MikroTik-RB5009.",
            "status": "supported",
            "evidence_ids": ["M048"],
            "claim_type": "time_scoped_fact",
            "confidence": 0.9,
        }
        validated, violations = validate_answer_payload(fake_payload, [], eng.store)
        assert validated.status.value == "insufficient_evidence"
        assert any("deleted" in v.lower() for v in violations)

        audit_text = str(eng.store.get_deletion_audit_log())
        assert "MikroTik-RB5009" not in audit_text
        assert "WireGuard" not in audit_text

        eng.rebuild_indexes()
        assert "M048" not in eng.retriever.bm25_index.doc_ids
        assert "M048" not in eng.retriever.vector_index.doc_ids
        eng.ingest(dataset_path, reset_store=False)
        assert "M048" not in eng.store.get_active_id_set()
        assert not any(h.id == "M048" for h in eng.retrieve("MikroTik-RB5009", method="hybrid"))
    finally:
        eng.close()

    eng_restarted = MemoryEngine(db_path=db_path, embedding_mode="tfidf_svd_fallback")
    try:
        assert "M048" not in eng_restarted.store.get_active_id_set()
        assert not any(h.id == "M048" for h in eng_restarted.retrieve("MikroTik-RB5009", method="hybrid"))
        assert not any(h.id == "M048" for h in eng_restarted.retrieve("MikroTik-RB5009", method="semantic_only"))
        assert not any(h.id == "M048" for h in eng_restarted.retrieve("MikroTik-RB5009", method="bm25_only"))
    finally:
        eng_restarted.close()


def test_partial_deletion_failure_fails_closed(engine: MemoryEngine, monkeypatch) -> None:
    engine.store.set_cached_summary("all_sum", "Contains M044 rollback info.", ["M044"])

    def boom(_memory_id: str):
        raise RuntimeError("Simulated vector index outage")

    monkeypatch.setattr(engine.retriever, "remove_from_indexes", boom)
    res = engine.delete("M044", reason="test_fail_closed")
    assert res.success is False
    assert res.fail_closed is True

    assert engine.store.is_tombstoned("M044") is True
    assert not any(h.id == "M044" for h in engine.retrieve("CHRONIS-409", method="hybrid"))
    assert engine.store.get_cached_summary("all_sum") is None
