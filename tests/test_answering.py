from __future__ import annotations

from chronis.answering import MemoryEngine, compute_confidence
from chronis.models import AnswerStatus
from chronis.validation import validate_answer_payload


def test_answer_schema_and_grounded_response(engine: MemoryEngine) -> None:
    resp, hits, _ = engine.answer("What is the user's latest supported morning drink preference?")
    data = resp.model_dump(mode="json")
    assert set(data.keys()) == {"answer", "status", "evidence_ids", "claim_type", "confidence"}
    assert resp.status == AnswerStatus.SUPPORTED
    assert "pour-over coffee" in resp.answer.lower()
    assert all(eid in {h.id for h in hits} for eid in resp.evidence_ids)
    assert 0.0 <= resp.confidence <= 1.0


def test_validator_blocks_hallucinated_evidence_id(engine: MemoryEngine) -> None:
    hits = engine.retrieve("morning drink coffee", top_k=3)
    bad = {
        "answer": "User drinks matcha.",
        "status": "supported",
        "evidence_ids": ["M999"],
        "claim_type": "time_scoped_fact",
        "confidence": 0.9,
    }
    validated, violations = validate_answer_payload(bad, hits, engine.store)
    assert validated.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert any("M999" in v for v in violations)


def test_validator_blocks_ungrounded_dates_and_diagnostic_labels(engine: MemoryEngine) -> None:
    hits = engine.retrieve("pour-over coffee", top_k=3)
    bad_date = {
        "answer": "User switched to coffee in December 2029.",
        "status": "supported",
        "evidence_ids": [hits[0].id],
        "claim_type": "sustained_update",
        "confidence": 0.9,
    }
    val_date, v_date = validate_answer_payload(bad_date, hits, engine.store, question="coffee?")
    assert val_date.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert any("2029" in v for v in v_date)

    bad_label = {
        "answer": "The user appears depressed, anxious, lazy, and dishonest.",
        "status": "supported",
        "evidence_ids": [hits[0].id],
        "claim_type": "time_scoped_fact",
        "confidence": 0.8,
    }
    val_label, v_label = validate_answer_payload(bad_label, hits, engine.store)
    assert val_label.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert any("label" in v.lower() for v in v_label)


def test_confidence_formula_transparency() -> None:
    c_self = compute_confidence(0.90, True, "consistent")
    c_third = compute_confidence(0.90, False, "consistent")
    c_contra = compute_confidence(0.90, True, "contradiction")
    assert c_self > c_third > c_contra
    assert c_contra <= 0.50
