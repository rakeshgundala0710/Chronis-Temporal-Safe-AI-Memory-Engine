from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Set, Tuple

from pydantic import ValidationError

from chronis.models import IngestionReport, MemoryRecord, ValidationIssue
from chronis.privacy import is_eligible_for_retrieval
from chronis.storage import MemoryStore

REQUIRED_FIELDS = {
    "id",
    "timestamp",
    "speaker",
    "subject",
    "text",
    "is_deleted",
    "off_record",
    "session_id",
}

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def validate_record_dict(raw: object, seen_ids: Set[str]) -> Tuple[MemoryRecord, None]:
    """Validate a single decoded JSON object into a MemoryRecord.

    Raises ValueError with an explicit reason on any schema or constraint failure.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object, got {type(raw).__name__}.")

    missing = sorted(REQUIRED_FIELDS - set(raw.keys()))
    if missing:
        raise ValueError(f"Missing required field(s): {', '.join(missing)}.")

    raw_id = raw.get("id")
    if not isinstance(raw_id, str) or not _RECORD_ID_RE.match(raw_id.strip()):
        raise ValueError(f"Invalid record id format: {raw_id!r}.")
    clean_id = raw_id.strip()
    if clean_id in seen_ids:
        raise ValueError(f"Duplicate record id: {clean_id}.")

    raw_session = raw.get("session_id")
    if not isinstance(raw_session, str) or not _SESSION_ID_RE.match(raw_session.strip()):
        raise ValueError(f"Invalid session_id format: {raw_session!r}.")

    for flag in ("is_deleted", "off_record"):
        if type(raw.get(flag)) is not bool:
            raise ValueError(
                f"Field {flag!r} must be a strict JSON boolean, got {type(raw.get(flag)).__name__}."
            )

    try:
        record = MemoryRecord(**raw)
    except ValidationError as exc:
        first_msg = exc.errors()[0]["msg"] if exc.errors() else str(exc)
        raise ValueError(f"Schema validation failed: {first_msg}") from exc

    return record, None


def load_jsonl_records(
    jsonl_path: Path,
    strict: bool = False,
) -> Tuple[List[MemoryRecord], List[ValidationIssue], int]:
    """Parse and validate a JSONL transcript file.

    Returns (valid_records, issues, total_lines).
    When ``strict=True``, raises ValueError on the first malformed record.
    """
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    valid_records: List[MemoryRecord] = []
    issues: List[ValidationIssue] = []
    seen_ids: Set[str] = set()
    total_lines = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            total_lines += 1
            raw_id = None
            try:
                raw_obj = json.loads(stripped)
                if isinstance(raw_obj, dict) and isinstance(raw_obj.get("id"), str):
                    raw_id = raw_obj["id"].strip()
                record, _ = validate_record_dict(raw_obj, seen_ids)
                seen_ids.add(record.id)
                valid_records.append(record)
            except (json.JSONDecodeError, ValueError) as exc:
                issue = ValidationIssue(
                    line_number=line_number,
                    record_id=raw_id,
                    reason=str(exc),
                )
                issues.append(issue)
                if strict:
                    raise ValueError(f"Line {line_number}: {exc}") from exc

    return valid_records, issues, total_lines


def ingest_jsonl(
    store: MemoryStore,
    jsonl_path: Path,
    strict: bool = False,
    reset_store: bool = False,
) -> IngestionReport:
    """Validate and ingest records into strictly separated storage layers.

    Deleted and off-record records are routed directly to ``protected_memories``
    and NEVER enter ``active_memories``.
    """
    if reset_store:
        store.reset_all()

    valid_records, issues, total_lines = load_jsonl_records(jsonl_path, strict=strict)
    active_count = 0
    protected_count = 0

    for issue in issues:
        store.log_ingestion_issue(issue)

    for record in valid_records:
        if store.is_tombstoned(record.id):
            store.quarantine_protected_record(record, reason="previously_tombstoned")
            protected_count += 1
        elif is_eligible_for_retrieval(record):
            store.upsert_active_record(record)
            active_count += 1
        else:
            if record.is_deleted and record.off_record:
                reason = "deleted_and_off_record"
            elif record.is_deleted:
                reason = "is_deleted"
            else:
                reason = "off_record"
            store.quarantine_protected_record(record, reason=reason)
            protected_count += 1

    return IngestionReport(
        total_lines=total_lines,
        active_ingested=active_count,
        protected_quarantined=protected_count,
        rejected_count=len(issues),
        issues=issues,
    )
