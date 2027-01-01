from __future__ import annotations

from chronis.answering import MemoryEngine
from chronis.models import ClaimRelationshipType, MemoryRecord
from chronis.temporal import (
    detect_unresolved_contradictions,
    extract_temporal_claims,
    find_claim_change_point,
    resolve_claims_as_of,
)


def test_all_four_relationship_types_present(engine: MemoryEngine) -> None:
    claims = engine.store.get_claims()
    rel_types = {c.relationship_type for c in claims}
    assert ClaimRelationshipType.SUSTAINED_UPDATE in rel_types
    assert ClaimRelationshipType.TEMPORARY_EXCEPTION in rel_types
    assert ClaimRelationshipType.UNRESOLVED_CONTRADICTION in rel_types
    assert ClaimRelationshipType.TIME_SCOPED_FACT in rel_types


def test_historical_as_of_query_blocks_future_update(engine: MemoryEngine) -> None:
    claims = engine.store.get_claims(subject="user", predicate="morning_drink")
    march_claims = resolve_claims_as_of(
        claims,
        subject="user",
        predicate="morning_drink",
        as_of_valid_time="2026-03-31T23:59:59Z",
        as_of_recorded_time="2026-03-31T23:59:59Z",
        include_third_party=False,
    )
    assert len(march_claims) >= 1
    assert march_claims[-1].value == "black tea"

    june_claims = resolve_claims_as_of(
        claims,
        subject="user",
        predicate="morning_drink",
        as_of_valid_time="2026-06-30T23:59:59Z",
        as_of_recorded_time="2026-06-30T23:59:59Z",
        include_third_party=False,
    )
    assert june_claims[-1].value == "pour-over coffee"

    cp = find_claim_change_point(claims, "user", "morning_drink")
    assert cp is not None
    assert cp["new_value"] == "pour-over coffee"
    assert cp["changed_at"].startswith("2026-04-12")


def test_late_arriving_record_respects_transaction_time() -> None:

    records = [
        MemoryRecord(
            id="L001",
            timestamp="2026-01-10T10:00:00Z",
            recorded_at="2026-01-10T10:00:00Z",
            speaker="user",
            subject="user",
            text="I currently live in Austin and work remotely as a backend engineer.",
            is_deleted=False,
            off_record=False,
            session_id="S1",
        ),
        MemoryRecord(
            id="L002",
            timestamp="2026-02-15T10:00:00Z",
            recorded_at="2026-05-01T10:00:00Z",
            speaker="user",
            subject="user",
            text="I permanently relocated from Austin to Seattle last weekend.",
            is_deleted=False,
            off_record=False,
            session_id="S2",
        ),
    ]
    claims = extract_temporal_claims(records)

    known_march = resolve_claims_as_of(
        claims,
        subject="user",
        predicate="residence_city",
        as_of_valid_time="2026-03-01T00:00:00Z",
        as_of_recorded_time="2026-03-01T00:00:00Z",
    )
    assert [c.value for c in known_march] == ["Austin"]

    true_march_known_may = resolve_claims_as_of(
        claims,
        subject="user",
        predicate="residence_city",
        as_of_valid_time="2026-03-01T00:00:00Z",
        as_of_recorded_time="2026-05-10T00:00:00Z",
    )
    assert [c.value for c in true_march_known_may] == ["Seattle"]


def test_unresolved_contradictions_preserved(engine: MemoryEngine) -> None:
    laptop_contras = detect_unresolved_contradictions(
        engine.store.get_claims(), subject="user", predicate="primary_laptop"
    )
    vals = {c.value for c in laptop_contras}
    assert "ThinkPad X1 Carbon" in vals
    assert "MacBook Pro 14-inch" in vals
