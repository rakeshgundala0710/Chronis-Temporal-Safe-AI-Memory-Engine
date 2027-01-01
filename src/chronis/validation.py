from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from pydantic import ValidationError

from chronis.models import AnswerResponse, AnswerStatus, RetrievalHit
from chronis.privacy import contains_disallowed_label
from chronis.storage import MemoryStore

_REQUIRED_KEYS = {"answer", "status", "evidence_ids", "claim_type", "confidence"}
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_MONTH_NAMES = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}


def validate_answer_payload(
    payload: Any,
    allowed_hits: Sequence[RetrievalHit],
    store: MemoryStore,
    question: str = "",
    scope_dates: Sequence[str] = (),
) -> Tuple[AnswerResponse, List[str]]:
    """Validate a candidate answer JSON payload strictly and fail closed on violations.

    Checks enforced:
    1. Valid JSON object (if string input, parses JSON first).
    2. All required fields present.
    3. ``status`` belongs to the permitted AnswerStatus enum.
    4. Every ``evidence_id`` exists in ``active_memories`` and is not tombstoned/protected.
    5. Every ``evidence_id`` belongs to the request's authorized retrieved set.
    6. Dates (years / YYYY-MM-DD / month names) in the answer are grounded in cited evidence
       or explicitly present in the user's question scope.
    7. Blocks unsupported medical, diagnostic, and characterological labels.
    8. Ensures status/confidence/evidence consistency.

    Returns (validated_response, list_of_violation_messages).
    If violations exist, returns a safe fail-closed ``insufficient_evidence`` response.
    """
    violations: List[str] = []

    if isinstance(payload, str):
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            return _fail_closed(f"Invalid JSON output: {exc}"), [f"Invalid JSON: {exc}"]
    elif isinstance(payload, AnswerResponse):
        data = payload.model_dump(mode="json")
    elif isinstance(payload, dict):
        data = dict(payload)
    else:
        msg = f"Unsupported payload type: {type(payload).__name__}"
        return _fail_closed(msg), [msg]

    missing = sorted(_REQUIRED_KEYS - set(data.keys()))
    if missing:
        violations.append(f"Missing required field(s): {', '.join(missing)}")

    try:
        resp = AnswerResponse(**data)
    except ValidationError as exc:
        err_msg = exc.errors()[0]["msg"] if exc.errors() else str(exc)
        violations.append(f"Schema validation error: {err_msg}")
        return _fail_closed("Response failed schema validation."), violations

    allowed_map: Dict[str, RetrievalHit] = {hit.id: hit for hit in allowed_hits}
    active_ids: Set[str] = store.get_active_id_set()
    tombstones: Set[str] = store.get_tombstone_ids()
    protected_ids: Set[str] = store.get_protected_ids()

    for eid in resp.evidence_ids:
        if eid in tombstones:
            violations.append(f"Cited evidence ID {eid} has been deleted (tombstoned).")
        elif eid in protected_ids:
            violations.append(f"Cited evidence ID {eid} belongs to protected/off-record storage.")
        elif eid not in active_ids:
            violations.append(f"Cited evidence ID {eid} does not exist in active storage.")
        elif eid not in allowed_map:
            violations.append(
                f"Cited evidence ID {eid} was not in the authorized retrieved evidence set."
            )

    if resp.status == AnswerStatus.SUPPORTED and not resp.evidence_ids:
        violations.append("Status 'supported' requires at least one authorized evidence_id.")
    if resp.status == AnswerStatus.INSUFFICIENT_EVIDENCE and resp.confidence > 0.5:
        violations.append(
            f"Status 'insufficient_evidence' cannot have high confidence ({resp.confidence})."
        )

    bad_labels = contains_disallowed_label(resp.answer)
    if bad_labels:
        violations.append(
            f"Unsupported diagnostic or characterological label(s) blocked: {', '.join(bad_labels)}"
        )

    if resp.evidence_ids and not violations:
        cited_hits = [allowed_map[eid] for eid in resp.evidence_ids if eid in allowed_map]
        grounding_corpus = (
            " ".join(f"{h.timestamp} {h.text}" for h in cited_hits).lower()
            + " "
            + question.lower()
            + " "
            + " ".join(s.lower() for s in scope_dates if s)
        )

        for date_str in _ISO_DATE_RE.findall(resp.answer):
            if date_str not in grounding_corpus:
                violations.append(f"Ungrounded ISO date {date_str} in answer.")

        for year_str in _YEAR_RE.findall(resp.answer):
            if year_str not in grounding_corpus:
                violations.append(f"Ungrounded year {year_str} in answer.")

        cited_months = set()
        for h in cited_hits:
            cited_months.add(h.timestamp[5:7])
        q_low = question.lower()
        ans_low = resp.answer.lower()
        for m_name, m_num in _MONTH_NAMES.items():
            if re.search(rf"\b{m_name}\b", ans_low):
                if (
                    m_name not in grounding_corpus
                    and m_num not in cited_months
                    and not re.search(rf"\b{m_name}\b", q_low)
                ):
                    violations.append(f"Ungrounded month reference '{m_name}' in answer.")

    if violations:
        return _fail_closed("Response blocked by validator due to grounding or privacy violation."), violations

    return resp, []


def _fail_closed(reason: str) -> AnswerResponse:

    return AnswerResponse(
        answer=f"Insufficient authorized evidence to answer safely. ({reason})",
        status=AnswerStatus.INSUFFICIENT_EVIDENCE,
        evidence_ids=[],
        claim_type="none",
        confidence=0.0,
    )
