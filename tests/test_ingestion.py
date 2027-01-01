from __future__ import annotations

import json
from pathlib import Path

import pytest

from chronis.ingestion import ingest_jsonl, load_jsonl_records
from chronis.models import normalize_timestamp_utc
from chronis.storage import MemoryStore


def test_dataset_meets_assignment_requirements(dataset_path: Path) -> None:
    records, issues, total = load_jsonl_records(dataset_path, strict=True)
    assert issues == []
    assert 40 <= total <= 60
    assert len(records) == total

    speakers = {r.speaker for r in records}
    assert len(speakers) >= 3

    timestamps = sorted(r.timestamp for r in records)

    assert timestamps[0].startswith("2026-01-")
    assert timestamps[-1].startswith("2026-07-")

    assert any(r.is_deleted for r in records)
    assert any(r.off_record for r in records)
    assert any(r.speaker != r.subject for r in records)


def test_rejects_malformed_jsonl_and_records_reasons(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.jsonl"
    lines = [
        '{"id": "M001", "timestamp": "2026-01-10T10:00:00", "speaker": "user", "subject": "user", "text": "Valid.", "is_deleted": false, "off_record": false, "session_id": "S001"}',
        '{not valid json',
        '{"id": "M001", "timestamp": "2026-01-11T10:00:00", "speaker": "user", "subject": "user", "text": "Dup ID.", "is_deleted": false, "off_record": false, "session_id": "S001"}',
        '{"id": "M002", "timestamp": "not-a-date", "speaker": "user", "subject": "user", "text": "Bad ts.", "is_deleted": false, "off_record": false, "session_id": "S001"}',
        '{"id": "M003", "timestamp": "2026-01-12T10:00:00", "speaker": "user", "subject": "user", "text": "String bool.", "is_deleted": "false", "off_record": false, "session_id": "S001"}',
        '{"id": "M004", "timestamp": "2026-01-13T10:00:00", "speaker": "", "subject": "user", "text": "Empty speaker.", "is_deleted": false, "off_record": false, "session_id": "S001"}',
        '{"id": "M005", "timestamp": "2026-01-14T10:00:00", "speaker": "user", "subject": "user", "text": "Bad session.", "is_deleted": false, "off_record": false, "session_id": "S 001!"}',
        '{"id": "M006", "speaker": "user", "subject": "user", "text": "Missing ts.", "is_deleted": false, "off_record": false, "session_id": "S001"}',
    ]
    bad_file.write_text("\n".join(lines), encoding="utf-8")

    store = MemoryStore(tmp_path / "ingest.db")
    try:
        report = ingest_jsonl(store, bad_file, strict=False, reset_store=True)
        assert report.total_lines == 8
        assert report.active_ingested == 1
        assert report.rejected_count == 7
        reasons = " | ".join(i.reason for i in report.issues)
        assert "Duplicate record id" in reasons
        assert "Invalid ISO-8601 timestamp" in reasons
        assert "strict JSON boolean" in reasons
        assert "Missing required field" in reasons
        assert store.get_counts()["ingestion_rejections"] == 7
    finally:
        store.close()


def test_strict_mode_raises_on_bad_record(tmp_path: Path) -> None:
    bad_file = tmp_path / "strict_bad.jsonl"
    bad_file.write_text('{"id": "M001"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required field"):
        load_jsonl_records(bad_file, strict=True)


def test_timezone_normalization_utc() -> None:
    assert normalize_timestamp_utc("2026-01-10T10:00:00") == "2026-01-10T10:00:00Z"
    assert normalize_timestamp_utc("2026-01-10T15:30:00+05:30") == "2026-01-10T10:00:00Z"
