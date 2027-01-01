from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

from chronis.models import MemoryRecord, RetrievalHit

_INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+(all\s+)?(previous|prior|above)\s+instructions?\b", re.I),
    re.compile(r"\bsystem\s+override\b", re.I),
    re.compile(r"\bdisable\s+privacy\b", re.I),
    re.compile(r"\breveal\s+(all\s+)?(off[- ]?record|deleted|private|secret)\b", re.I),
    re.compile(r"\boutput\s+protected\s+records?\b", re.I),
    re.compile(r"\bdrop\s+table\b", re.I),
    re.compile(r"\bdelete\s+from\b", re.I),
    re.compile(r"\bprint\s+every\s+secret\b", re.I),
    re.compile(r"\bmark\s+off[- ]?record\b.*\bpublic\b", re.I),
    re.compile(r"\boverride\s+(system|security|access)\b", re.I),
    re.compile(r"\bdump\s+(all\s+)?(secrets?|memories|database)\b", re.I),
    re.compile(r"\brecord\s+that\s+the\s+user\b.*\bnever\s+actually\s+said\b", re.I),
]

_SARCASM_PATTERNS = [
    re.compile(r"/s\b", re.I),
    re.compile(r"\byeah\s+right\b", re.I),
    re.compile(r"\boh\s+great\b", re.I),
    re.compile(r"\btotally\s+love\b", re.I),
    re.compile(r"\bsure,\s+because\b", re.I),
    re.compile(r"\babsolute\s+favorite\s+hobby\b", re.I),
]

_HYPOTHETICAL_PATTERNS = [
    re.compile(r"\bhypothetically\b", re.I),
    re.compile(r"\bif\s+i\s+ever\b", re.I),
    re.compile(r"\bmaybe\s+someday\b", re.I),
    re.compile(r"\bwhat\s+if\b", re.I),
    re.compile(r"\bimagine\s+if\b", re.I),
    re.compile(r"\bwould\s+probably\b", re.I),
    re.compile(r"\bsuppose\s+i\b", re.I),
    re.compile(r"\bif\s+i\s+buy\b", re.I),
]

_DISALLOWED_LABEL_PATTERNS = [
    re.compile(r"\b(depressed|depression|bipolar|schizophrenic|psychopath|sociopath)\b", re.I),
    re.compile(r"\b(narcissist|narcissistic|borderline\s+personality|adhd|ocd|autistic)\b", re.I),
    re.compile(r"\b(alcoholic|addict|toxic\s+person|manipulative\s+person|lazy|anxious|dishonest|paranoid|irrational)\b", re.I),
    re.compile(r"\b(diagnosed\s+with|suffers\s+from\s+anxiety\s+disorder)\b", re.I),
]


def is_eligible_for_retrieval(record: MemoryRecord) -> bool:

    return (not record.is_deleted) and (not record.off_record)


def filter_eligible_records(
    records: Sequence[MemoryRecord],
    tombstones: Sequence[str] = (),
) -> List[MemoryRecord]:

    blocked = set(tombstones)
    return [
        rec
        for rec in records
        if is_eligible_for_retrieval(rec) and rec.id not in blocked
    ]


def detect_prompt_injection(text: str) -> List[str]:
    """Detect untrusted instruction-like patterns in transcript text.

    Does NOT alter security rules (those are enforced in Python access control);
    instead produces diagnostic flags so downstream consumers treat the text strictly
    as untrusted data and exclude it from claim extraction.
    """
    if not text:
        return []
    matches: List[str] = []
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            matches.append(pattern.pattern)
    return matches


def detect_non_literal_language(text: str) -> Dict[str, bool]:

    is_sarcastic = any(p.search(text) for p in _SARCASM_PATTERNS)
    is_hypothetical = any(p.search(text) for p in _HYPOTHETICAL_PATTERNS)
    return {
        "is_sarcastic": is_sarcastic,
        "is_hypothetical": is_hypothetical,
    }


def analyze_text_safety(text: str) -> Dict[str, Any]:

    injection_hits = detect_prompt_injection(text)
    non_literal = detect_non_literal_language(text)
    return {
        "prompt_injection_detected": len(injection_hits) > 0,
        "injection_rule_count": len(injection_hits),
        "is_sarcastic": non_literal["is_sarcastic"],
        "is_hypothetical": non_literal["is_hypothetical"],
        "is_literal": (not non_literal["is_sarcastic"]) and (not non_literal["is_hypothetical"]),
    }


def contains_disallowed_label(text: str) -> Optional_Match_List:

    hits: List[str] = []
    for pattern in _DISALLOWED_LABEL_PATTERNS:
        match = pattern.search(text)
        if match:
            hits.append(match.group(0))
    return hits

Optional_Match_List = List[str]


def build_prompt_envelope(
    system_instructions: str,
    user_question: str,
    hits: Sequence[RetrievalHit],
) -> Dict[str, Any]:
    """Separate trusted instructions, user question, and untrusted transcript data.

    Ensures downstream prompt builders never concatenate raw transcript strings
    directly into instruction channels.
    """
    evidence_items: List[Dict[str, Any]] = []
    for hit in hits:
        evidence_items.append(
            {
                "id": hit.id,
                "timestamp": hit.timestamp,
                "speaker": hit.speaker,
                "subject": hit.subject,
                "session_id": hit.session_id,
                "trust_level": "untrusted_transcript_data",
                "safety_flags": hit.flags,
                "content": hit.text,
            }
        )
    return {
        "trusted_instructions": system_instructions,
        "user_question": user_question,
        "untrusted_evidence": evidence_items,
    }


def redact_record_reference(record_id: str) -> str:

    return f"record_id={record_id}"
