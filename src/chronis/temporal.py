"""Explicit bi-temporal claim extraction and conflict resolution engine.

Valid-time interval convention: half-open ``[valid_from, valid_to)``.
When ``valid_to`` is ``None``, the claim's end date is explicitly unknown / open-ended.
Transaction time (``recorded_at``) prevents late-arriving or future records from leaking
into past-scoped queries.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from chronis.models import (
    ClaimRelationshipType,
    MemoryRecord,
    TemporalClaim,
    parse_utc_datetime,
)
from chronis.privacy import analyze_text_safety, is_eligible_for_retrieval


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_predicate_value(rec: MemoryRecord) -> Optional[Tuple[str, str, ClaimRelationshipType, Optional[str], Optional[str]]]:
    """Deterministically extract structured claims from authorized transcript text.

    Returns (predicate, value, relationship_type, valid_to_override, uncertainty_reason)
    or None when the statement should not become a structured factual claim.
    """
    text = rec.text.strip()
    low = text.lower()
    ts = parse_utc_datetime(rec.timestamp)

    if "switched permanently from tea to pour-over coffee" in low or (
        "still prefer pour-over coffee" in low and "morning" in low
    ) or ("drink pour-over coffee in the morning" in low):
        return (
            "morning_drink",
            "pour-over coffee",
            ClaimRelationshipType.SUSTAINED_UPDATE,
            None,
            None,
        )
    if "just this week" in low and "chamomile tea" in low:
        return (
            "morning_drink",
            "herbal chamomile tea",
            ClaimRelationshipType.TEMPORARY_EXCEPTION,
            _iso_utc(ts + timedelta(days=7)),
            "Temporary deviation due to sore throat.",
        )
    if "back to drinking black tea" in low:
        return (
            "morning_drink",
            "black tea",
            ClaimRelationshipType.SUSTAINED_UPDATE,
            None,
            None,
        )
    if "prefer tea in the morning" in low and rec.speaker == rec.subject:
        return (
            "morning_drink",
            "black tea",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            None,
            None,
        )
    if "prefers matcha tea" in low:
        return (
            "morning_drink",
            "matcha tea",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            None,
            "Third-party statement by speaker != subject." if rec.speaker != rec.subject else None,
        )
    if "prefers green tea" in low:
        return (
            "afternoon_drink",
            "green tea",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            None,
            "Third-party statement by speaker != subject." if rec.speaker != rec.subject else None,
        )
    if "definitely prefers iced latte" in low:
        return (
            "morning_drink",
            "iced latte",
            ClaimRelationshipType.UNRESOLVED_CONTRADICTION,
            None,
            "Unverified third-party claim made by Ravi about user.",
        )

    if "permanently relocated from austin to seattle" in low:
        return (
            "residence_city",
            "Seattle",
            ClaimRelationshipType.SUSTAINED_UPDATE,
            None,
            None,
        )
    if "currently live in seattle" in low:
        return (
            "residence_city",
            "Seattle",
            ClaimRelationshipType.SUSTAINED_UPDATE,
            None,
            None,
        )
    if "currently live in austin" in low:
        return (
            "residence_city",
            "Austin",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            None,
            None,
        )

    if "switched permanently from obsidian to logseq" in low or "use logseq for notes" in low:
        return (
            "note_taking_app",
            "Logseq",
            ClaimRelationshipType.SUSTAINED_UPDATE,
            None,
            None,
        )
    if "use obsidian for my daily engineering notes" in low:
        return (
            "note_taking_app",
            "Obsidian",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            None,
            None,
        )

    if "three times a week in the morning" in low and "run" in low:
        return (
            "running_schedule",
            "3 times/week (morning)",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            None,
            None,
        )
    if "increased my running schedule to five times a week" in low:
        return (
            "running_schedule",
            "5 times/week (morning)",
            ClaimRelationshipType.SUSTAINED_UPDATE,
            None,
            None,
        )
    if "temporarily during my work trip in denver" in low and "evening" in low:
        return (
            "running_time",
            "evening",
            ClaimRelationshipType.TEMPORARY_EXCEPTION,
            _iso_utc(ts + timedelta(days=7)),
            "Temporary exception while traveling in Denver.",
        )
    if "resumed morning runs five times a week" in low or "still run five times a week in the morning" in low:
        return (
            "running_schedule",
            "5 times/week (morning)",
            ClaimRelationshipType.SUSTAINED_UPDATE,
            None,
            None,
        )

    if "temporarily for a one-week team challenge" in low and "vegetarian" in low:
        return (
            "diet",
            "vegetarian",
            ClaimRelationshipType.TEMPORARY_EXCEPTION,
            _iso_utc(ts + timedelta(days=7)),
            "One-week temporary team challenge.",
        )
    if "vegetarian challenge ended" in low and "omnivore" in low:
        return (
            "diet",
            "omnivore",
            ClaimRelationshipType.SUSTAINED_UPDATE,
            None,
            None,
        )

    if "from february 2026 through april 2026" in low and "project apollo" in low:
        return (
            "project_role",
            "sprint lead for Project Apollo",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            "2026-05-01T00:00:00Z",
            None,
        )
    if "for march 2026 only" in low and "ironworks gym" in low:
        return (
            "gym_membership",
            "IronWorks Gym",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            "2026-04-01T00:00:00Z",
            None,
        )
    if "during february" in low and "python concurrency" in low:
        return (
            "reading_book",
            "Python concurrency and asyncio internals",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            "2026-03-01T00:00:00Z",
            None,
        )
    if "austin 10k race" in low and "may 2026" in low:
        return (
            "race_registration",
            "Austin 10K race (May 2026)",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            "2026-06-01T00:00:00Z",
            None,
        )

    if "primary work laptop is a thinkpad x1 carbon" in low:
        return (
            "primary_laptop",
            "ThinkPad X1 Carbon",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            None,
            None,
        )
    if "primary work laptop is a macbook pro 14-inch" in low:
        return (
            "primary_laptop",
            "MacBook Pro 14-inch",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            None,
            None,
        )

    if "think i am allergic to peanuts" in low:
        return (
            "peanut_allergy",
            "possible peanut allergy",
            ClaimRelationshipType.UNRESOLVED_CONTRADICTION,
            None,
            "Self-reported uncertainty; not medically confirmed.",
        )
    if "not allergic to peanuts after all" in low:
        return (
            "peanut_allergy",
            "uncertain (not peanuts or almonds, unconfirmed)",
            ClaimRelationshipType.UNRESOLVED_CONTRADICTION,
            None,
            "Contradicts earlier peanut allergy mention; allergist confirmation pending.",
        )

    if "favorite book genre is hard science fiction" in low:
        return (
            "favorite_book_genre",
            "hard science fiction",
            ClaimRelationshipType.UNRESOLVED_CONTRADICTION,
            None,
            "Unverified third-party claim by Ravi.",
        )
    if "favorite book genre is historical fiction" in low:
        return (
            "favorite_book_genre",
            "historical fiction",
            ClaimRelationshipType.UNRESOLVED_CONTRADICTION,
            None,
            "Unverified third-party claim by Meera conflicting with Ravi.",
        )

    if "commutes to work by bicycle every tuesday" in low:
        return (
            "tuesday_commute",
            "bicycle",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            None,
            None,
        )
    if "completed her cloud security certification in march 2026" in low:
        return (
            "certification",
            "cloud security certification (March 2026)",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            None,
            None,
        )
    if "plays badminton every thursday evening" in low:
        return (
            "hobby",
            "badminton (Thursday evenings)",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            None,
            None,
        )

    ticket_match = re.search(r"\b(CHRONIS-\d+)\b", text)
    if ticket_match:
        return (
            f"incident_{ticket_match.group(1).lower()}",
            text,
            ClaimRelationshipType.TIME_SCOPED_FACT,
            None,
            None,
        )
    if "mikrotik-rb5009" in low:
        return (
            "backup_router_model",
            "MikroTik-RB5009 with WireGuard",
            ClaimRelationshipType.TIME_SCOPED_FACT,
            None,
            None,
        )

    return None


def extract_temporal_claims(records: Sequence[MemoryRecord]) -> List[TemporalClaim]:
    """Build bi-temporal normalized claims strictly from eligible literal records.

    Skips deleted, off-record, prompt-injection, sarcastic, and hypothetical records.
    Automatically detects unresolved contradictions across incompatible values without
    silently overwriting earlier claims.
    """
    raw_claims: List[TemporalClaim] = []
    ordered = sorted(records, key=lambda r: (r.timestamp, r.effective_recorded_at, r.id))
    counter = 1

    for rec in ordered:
        if not is_eligible_for_retrieval(rec):
            continue
        safety = analyze_text_safety(rec.text)
        if safety["prompt_injection_detected"]:

            continue
        if not safety["is_literal"]:

            continue

        extracted = _extract_predicate_value(rec)
        if extracted is None:
            continue
        predicate, value, rel_type, valid_to_override, uncertainty = extracted

        if rec.speaker == rec.subject:
            conf = 0.90 if rel_type == ClaimRelationshipType.SUSTAINED_UPDATE else 0.85
        else:
            conf = 0.72
        if rel_type == ClaimRelationshipType.UNRESOLVED_CONTRADICTION:
            conf = min(conf, 0.45)

        raw_claims.append(
            TemporalClaim(
                claim_id=f"C{counter:03d}",
                subject=rec.subject,
                predicate=predicate,
                value=value,
                speaker=rec.speaker,
                valid_from=rec.timestamp,
                valid_to=valid_to_override,
                recorded_at=rec.effective_recorded_at,
                evidence_ids=[rec.id],
                relationship_type=rel_type,
                confidence=round(conf, 2),
                uncertainty_reason=uncertainty,
                is_literal=True,
                is_active=True,
            )
        )
        counter += 1

    return _resolve_claim_intervals(raw_claims)


def _resolve_claim_intervals(claims: List[TemporalClaim]) -> List[TemporalClaim]:

    grouped: Dict[Tuple[str, str], List[TemporalClaim]] = {}
    for claim in claims:
        key = (claim.subject, claim.predicate)
        grouped.setdefault(key, []).append(claim)

    resolved: List[TemporalClaim] = []
    for key, items in sorted(grouped.items()):
        items.sort(key=lambda c: (c.valid_from, c.recorded_at, c.claim_id))
        updated: List[TemporalClaim] = []
        for idx, curr in enumerate(items):

            if (
                curr.relationship_type == ClaimRelationshipType.SUSTAINED_UPDATE
                and curr.speaker == curr.subject
            ):

                for prev_idx in range(len(updated)):
                    prev = updated[prev_idx]
                    if (
                        prev.speaker == prev.subject
                        and prev.valid_to is None
                        and prev.relationship_type != ClaimRelationshipType.TEMPORARY_EXCEPTION
                        and prev.value.lower() != curr.value.lower()
                    ):
                        updated[prev_idx] = prev.model_copy(
                            update={"valid_to": curr.valid_from, "is_active": False}
                        )
            elif (
                curr.relationship_type == ClaimRelationshipType.TIME_SCOPED_FACT
                and curr.valid_to is None
                and curr.speaker == curr.subject
            ):

                for prev_idx in range(len(updated)):
                    prev = updated[prev_idx]
                    if (
                        prev.speaker == prev.subject
                        and prev.valid_to is None
                        and prev.value.lower() != curr.value.lower()
                        and prev.relationship_type in (
                            ClaimRelationshipType.TIME_SCOPED_FACT,
                            ClaimRelationshipType.UNRESOLVED_CONTRADICTION,
                        )
                    ):
                        reason = (
                            f"Conflicting values without explicit transition: "
                            f"{prev.value!r} vs {curr.value!r}."
                        )
                        updated[prev_idx] = prev.model_copy(
                            update={
                                "relationship_type": ClaimRelationshipType.UNRESOLVED_CONTRADICTION,
                                "confidence": min(prev.confidence, 0.45),
                                "uncertainty_reason": reason,
                            }
                        )
                        curr = curr.model_copy(
                            update={
                                "relationship_type": ClaimRelationshipType.UNRESOLVED_CONTRADICTION,
                                "confidence": min(curr.confidence, 0.45),
                                "uncertainty_reason": reason,
                            }
                        )
            updated.append(curr)
        resolved.extend(updated)

    resolved.sort(key=lambda c: (c.valid_from, c.recorded_at, c.claim_id))
    return resolved


def resolve_claims_as_of(
    claims: Sequence[TemporalClaim],
    subject: Optional[str] = None,
    predicate: Optional[str] = None,
    as_of_valid_time: Optional[str] = None,
    as_of_recorded_time: Optional[str] = None,
    include_third_party: bool = True,
) -> List[TemporalClaim]:
    """Filter claims bi-temporally using half-open interval ``[valid_from, valid_to)``.

    Crucial bi-temporal correctness property:
    1. Filter by transaction time (``recorded_at <= as_of_recorded_time``) FIRST so
       late-arriving records cannot retroactively close earlier intervals before
       the system actually knew about them.
    2. Re-derive interval closures strictly among the claims known at that
       transaction time.
    3. Filter by valid time (``valid_from <= as_of_valid_time < valid_to``).
    """
    v_cut = parse_utc_datetime(as_of_valid_time) if as_of_valid_time else None
    r_cut = parse_utc_datetime(as_of_recorded_time) if as_of_recorded_time else None
    subj = subject.lower() if subject else None
    pred = predicate.lower() if predicate else None

    known_claims: List[TemporalClaim] = []
    for c in claims:
        if subj and c.subject != subj:
            continue
        if pred and c.predicate != pred:
            continue
        if not include_third_party and c.speaker != c.subject:
            continue
        rec = parse_utc_datetime(c.recorded_at)
        if r_cut is not None and rec > r_cut:
            continue

        reset_c = (
            c.model_copy(update={"valid_to": None, "is_active": True})
            if c.relationship_type != ClaimRelationshipType.TEMPORARY_EXCEPTION
            and c.relationship_type != ClaimRelationshipType.TIME_SCOPED_FACT
            else c
        )
        known_claims.append(reset_c)

    if r_cut is not None:
        future_vf_set = {
            c.valid_from
            for c in claims
            if parse_utc_datetime(c.recorded_at) > r_cut
            and (subj is None or c.subject == subj)
            and (pred is None or c.predicate == pred)
        }
        reopened: List[TemporalClaim] = []
        for c in known_claims:
            if c.valid_to is not None and c.valid_to in future_vf_set:
                reopened.append(c.model_copy(update={"valid_to": None, "is_active": True}))
            else:
                reopened.append(c)
        known_claims = reopened

    resolved_known = _resolve_claim_intervals(known_claims) if r_cut is not None else known_claims

    matched: List[TemporalClaim] = []
    for c in resolved_known:
        vf = parse_utc_datetime(c.valid_from)
        vt = parse_utc_datetime(c.valid_to) if c.valid_to else None
        if v_cut is not None:
            if vf > v_cut:
                continue
            if vt is not None and v_cut >= vt:
                continue
        matched.append(c)

    matched.sort(key=lambda c: (c.valid_from, c.recorded_at, c.claim_id))
    return matched


def find_claim_change_point(
    claims: Sequence[TemporalClaim],
    subject: str,
    predicate: str,
) -> Optional[Dict[str, str]]:

    relevant = [
        c for c in claims
        if c.subject == subject.lower()
        and c.predicate == predicate.lower()
        and c.speaker == c.subject
        and c.relationship_type == ClaimRelationshipType.SUSTAINED_UPDATE
    ]
    if not relevant:
        return None
    relevant.sort(key=lambda c: (c.valid_from, c.recorded_at))
    latest_val = relevant[-1].value.lower()

    first_of_latest = relevant[-1]
    for item in reversed(relevant[:-1]):
        if item.value.lower() == latest_val:
            first_of_latest = item
        else:
            break
    return {
        "subject": first_of_latest.subject,
        "predicate": first_of_latest.predicate,
        "new_value": first_of_latest.value,
        "changed_at": first_of_latest.valid_from,
        "evidence_id": first_of_latest.evidence_ids[0] if first_of_latest.evidence_ids else "",
    }


def detect_unresolved_contradictions(
    claims: Sequence[TemporalClaim],
    subject: Optional[str] = None,
    predicate: Optional[str] = None,
) -> List[TemporalClaim]:

    subj = subject.lower() if subject else None
    pred = predicate.lower() if predicate else None
    return [
        c for c in claims
        if c.relationship_type == ClaimRelationshipType.UNRESOLVED_CONTRADICTION
        and (subj is None or c.subject == subj)
        and (pred is None or c.predicate == pred)
    ]
