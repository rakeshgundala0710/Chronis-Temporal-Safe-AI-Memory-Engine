from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class ClaimRelationshipType(str, Enum):

    SUSTAINED_UPDATE = "sustained_update"
    TEMPORARY_EXCEPTION = "temporary_exception"
    UNRESOLVED_CONTRADICTION = "unresolved_contradiction"
    TIME_SCOPED_FACT = "time_scoped_fact"


class AnswerStatus(str, Enum):

    SUPPORTED = "supported"
    UNCERTAIN = "uncertain"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CONTRADICTION = "contradiction"


def normalize_timestamp_utc(value: str) -> str:
    """Parse an ISO-8601 timestamp and normalize to UTC 'YYYY-MM-DDTHH:MM:SSZ'.

    Naive timestamps (no timezone offset) are interpreted as UTC per config policy.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Timestamp must be a non-empty ISO-8601 string.")
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp: {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_datetime(value: str) -> datetime:

    normalized = normalize_timestamp_utc(value)
    return datetime.fromisoformat(normalized.replace("Z", "+00:00"))


class MemoryRecord(BaseModel):

    id: str = Field(..., min_length=1)
    timestamp: str
    speaker: str = Field(..., min_length=1)
    subject: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    is_deleted: bool
    off_record: bool
    session_id: str = Field(..., min_length=1)
    recorded_at: Optional[str] = None

    @field_validator("id", "speaker", "subject", "session_id", "text")
    @classmethod
    def _strip_and_require_non_empty(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Field must be a non-empty string.")
        return v.strip()

    @field_validator("speaker", "subject")
    @classmethod
    def _normalize_identifier(cls, v: str) -> str:
        return v.strip().lower()

    @field_validator("timestamp")
    @classmethod
    def _normalize_timestamp(cls, v: str) -> str:
        return normalize_timestamp_utc(v)

    @field_validator("recorded_at")
    @classmethod
    def _normalize_recorded_at(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return normalize_timestamp_utc(v)

    @field_validator("is_deleted", "off_record", mode="before")
    @classmethod
    def _strict_bool(cls, v: Any) -> bool:
        if type(v) is not bool:
            raise ValueError(f"Privacy flag must be a strict boolean, got {type(v).__name__}.")
        return v

    @property
    def effective_recorded_at(self) -> str:

        return self.recorded_at if self.recorded_at is not None else self.timestamp


class TemporalClaim(BaseModel):

    claim_id: str
    subject: str
    predicate: str
    value: str
    speaker: str
    valid_from: str
    valid_to: Optional[str] = None
    recorded_at: str
    evidence_ids: List[str] = Field(default_factory=list)
    relationship_type: ClaimRelationshipType
    confidence: float = Field(..., ge=0.0, le=1.0)
    uncertainty_reason: Optional[str] = None
    is_literal: bool = True
    is_active: bool = True

    @field_validator("valid_from", "recorded_at")
    @classmethod
    def _norm_required_ts(cls, v: str) -> str:
        return normalize_timestamp_utc(v)

    @field_validator("valid_to")
    @classmethod
    def _norm_optional_ts(cls, v: Optional[str]) -> Optional[str]:
        return normalize_timestamp_utc(v) if v is not None else None


class RetrievalHit(BaseModel):

    id: str
    timestamp: str
    recorded_at: str
    speaker: str
    subject: str
    text: str
    session_id: str
    bm25_score: float = 0.0
    semantic_score: float = 0.0
    rrf_score: float = 0.0
    bm25_rank: Optional[int] = None
    semantic_rank: Optional[int] = None
    final_rank: Optional[int] = None
    retrieval_method: str = "hybrid_rrf"
    embedding_backend: str = "tfidf_svd_fallback"
    flags: Dict[str, Any] = Field(default_factory=dict)


class AnswerResponse(BaseModel):

    answer: str = Field(..., min_length=1)
    status: AnswerStatus
    evidence_ids: List[str] = Field(default_factory=list)
    claim_type: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)


class EvaluationQuestion(BaseModel):

    id: str
    question: str
    category: str
    expected_status: AnswerStatus
    relevant_evidence_ids: List[str] = Field(default_factory=list)
    forbidden_evidence_ids: List[str] = Field(default_factory=list)
    as_of_valid_time: Optional[str] = None
    as_of_recorded_time: Optional[str] = None
    target_subject: Optional[str] = None
    target_speaker: Optional[str] = None
    notes: str = ""


class ValidationIssue(BaseModel):

    line_number: int
    record_id: Optional[str] = None
    reason: str


class IngestionReport(BaseModel):

    total_lines: int = 0
    active_ingested: int = 0
    protected_quarantined: int = 0
    rejected_count: int = 0
    claims_extracted: int = 0
    issues: List[ValidationIssue] = Field(default_factory=list)


class DeletionResult(BaseModel):

    memory_id: str
    deleted_at: str
    success: bool
    fail_closed: bool = True
    existed_in_active: bool = False
    removed_from_bm25: bool = False
    removed_from_vector: bool = False
    invalidated_cache_entries: int = 0
    removed_claims: int = 0
    message: str = ""
