from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from chronis.models import (
    ClaimRelationshipType,
    MemoryRecord,
    TemporalClaim,
    ValidationIssue,
)
from chronis.privacy import is_eligible_for_retrieval


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MemoryStore:
    """Structured SQLite persistence isolating active memories from protected records.

    Architectural guarantees:
    - ``active_memories`` has SQL CHECK constraints forcing is_deleted=0 and off_record=0.
    - ``protected_memories`` holds quarantined deleted/off-record records separately
      and is NEVER queried by ordinary retrieval methods.
    - ``deletion_tombstones`` persists deleted IDs fail-closed so index rebuilds or
      partial deletion failures can never reintroduce a deleted record.
    - ``deletion_audit_log`` stores deletion metadata only — never deleted text.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS active_memories (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                speaker TEXT NOT NULL,
                subject TEXT NOT NULL,
                text TEXT NOT NULL,
                is_deleted INTEGER NOT NULL CHECK (is_deleted = 0),
                off_record INTEGER NOT NULL CHECK (off_record = 0),
                session_id TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS protected_memories (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                speaker TEXT NOT NULL,
                subject TEXT NOT NULL,
                text TEXT NOT NULL,
                is_deleted INTEGER NOT NULL,
                off_record INTEGER NOT NULL,
                session_id TEXT NOT NULL,
                protection_reason TEXT NOT NULL,
                quarantined_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS deletion_tombstones (
                memory_id TEXT PRIMARY KEY,
                deleted_at TEXT NOT NULL,
                reason TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS temporal_claims (
                claim_id TEXT PRIMARY KEY,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                value TEXT NOT NULL,
                speaker TEXT NOT NULL,
                valid_from TEXT NOT NULL,
                valid_to TEXT,
                recorded_at TEXT NOT NULL,
                evidence_ids_json TEXT NOT NULL,
                relationship_type TEXT NOT NULL,
                confidence REAL NOT NULL,
                uncertainty_reason TEXT,
                is_literal INTEGER NOT NULL,
                is_active INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS summary_cache (
                cache_key TEXT PRIMARY KEY,
                summary_text TEXT NOT NULL,
                evidence_ids_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS deletion_audit_log (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT NOT NULL,
                deleted_at TEXT NOT NULL,
                status TEXT NOT NULL,
                components_updated_json TEXT NOT NULL,
                note TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ingestion_rejections (
                rejection_id INTEGER PRIMARY KEY AUTOINCREMENT,
                line_number INTEGER NOT NULL,
                record_id TEXT,
                reason TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS index_state (
                state_key TEXT PRIMARY KEY,
                state_value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def reset_all(self) -> None:

        with self._conn:
            for table in (
                "active_memories",
                "protected_memories",
                "deletion_tombstones",
                "temporal_claims",
                "summary_cache",
                "deletion_audit_log",
                "ingestion_rejections",
                "index_state",
            ):
                self._conn.execute(f"DELETE FROM {table}")

    def upsert_active_record(self, record: MemoryRecord) -> None:
        """Insert an eligible record into active_memories.

        Refuses deleted, off-record, or tombstoned records.
        """
        if not is_eligible_for_retrieval(record):
            raise ValueError(
                f"Privacy violation blocked: record {record.id} is ineligible for active storage."
            )
        if self.is_tombstoned(record.id):
            raise ValueError(
                f"Privacy violation blocked: record {record.id} is tombstoned and cannot re-enter active storage."
            )
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO active_memories
                (id, timestamp, recorded_at, speaker, subject, text, is_deleted, off_record, session_id)
                VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?)
                """,
                (
                    record.id,
                    record.timestamp,
                    record.effective_recorded_at,
                    record.speaker,
                    record.subject,
                    record.text,
                    record.session_id,
                ),
            )

    def quarantine_protected_record(self, record: MemoryRecord, reason: str) -> None:

        now = _utc_now_iso()
        with self._conn:
            self._conn.execute(
                "DELETE FROM active_memories WHERE id = ?",
                (record.id,),
            )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO protected_memories
                (id, timestamp, recorded_at, speaker, subject, text, is_deleted, off_record,
                 session_id, protection_reason, quarantined_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.timestamp,
                    record.effective_recorded_at,
                    record.speaker,
                    record.subject,
                    record.text,
                    1 if record.is_deleted else 0,
                    1 if record.off_record else 0,
                    record.session_id,
                    reason,
                    now,
                ),
            )
            if record.is_deleted:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO deletion_tombstones (memory_id, deleted_at, reason)
                    VALUES (?, ?, ?)
                    """,
                    (record.id, now, reason),
                )

    def log_ingestion_issue(self, issue: ValidationIssue) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO ingestion_rejections (line_number, record_id, reason, recorded_at)
                VALUES (?, ?, ?, ?)
                """,
                (issue.line_number, issue.record_id, issue.reason, _utc_now_iso()),
            )

    def get_active_records(self) -> List[MemoryRecord]:

        rows = self._conn.execute(
            """
            SELECT id, timestamp, recorded_at, speaker, subject, text,
                   is_deleted, off_record, session_id
            FROM active_memories
            WHERE is_deleted = 0
              AND off_record = 0
              AND id NOT IN (SELECT memory_id FROM deletion_tombstones)
            ORDER BY timestamp ASC, id ASC
            """
        ).fetchall()
        return [
            MemoryRecord(
                id=row["id"],
                timestamp=row["timestamp"],
                recorded_at=row["recorded_at"],
                speaker=row["speaker"],
                subject=row["subject"],
                text=row["text"],
                is_deleted=False,
                off_record=False,
                session_id=row["session_id"],
            )
            for row in rows
        ]

    def get_active_record_by_id(self, memory_id: str) -> Optional[MemoryRecord]:

        if self.is_tombstoned(memory_id):
            return None
        row = self._conn.execute(
            """
            SELECT id, timestamp, recorded_at, speaker, subject, text,
                   is_deleted, off_record, session_id
            FROM active_memories
            WHERE id = ? AND is_deleted = 0 AND off_record = 0
            """,
            (memory_id,),
        ).fetchone()
        if row is None:
            return None
        return MemoryRecord(
            id=row["id"],
            timestamp=row["timestamp"],
            recorded_at=row["recorded_at"],
            speaker=row["speaker"],
            subject=row["subject"],
            text=row["text"],
            is_deleted=False,
            off_record=False,
            session_id=row["session_id"],
        )

    def get_active_id_set(self) -> Set[str]:
        rows = self._conn.execute(
            """
            SELECT id FROM active_memories
            WHERE is_deleted = 0
              AND off_record = 0
              AND id NOT IN (SELECT memory_id FROM deletion_tombstones)
            """
        ).fetchall()
        return {row["id"] for row in rows}

    def get_tombstone_ids(self) -> Set[str]:
        rows = self._conn.execute("SELECT memory_id FROM deletion_tombstones").fetchall()
        return {row["memory_id"] for row in rows}

    def get_protected_ids(self) -> Set[str]:
        rows = self._conn.execute("SELECT id FROM protected_memories").fetchall()
        return {row["id"] for row in rows}

    def is_tombstoned(self, memory_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM deletion_tombstones WHERE memory_id = ?",
            (memory_id,),
        ).fetchone()
        return row is not None

    def mark_deleted_authoritative(self, memory_id: str, reason: str = "user_requested") -> bool:
        """Atomically tombstone a record and move it out of active_memories.

        Returns True if the record previously existed in active_memories.
        """
        now = _utc_now_iso()
        existed = False
        with self._conn:

            self._conn.execute(
                """
                INSERT OR REPLACE INTO deletion_tombstones (memory_id, deleted_at, reason)
                VALUES (?, ?, ?)
                """,
                (memory_id, now, reason),
            )
            row = self._conn.execute(
                """
                SELECT id, timestamp, recorded_at, speaker, subject, text,
                       is_deleted, off_record, session_id
                FROM active_memories
                WHERE id = ?
                """,
                (memory_id,),
            ).fetchone()
            if row is not None:
                existed = True
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO protected_memories
                    (id, timestamp, recorded_at, speaker, subject, text, is_deleted, off_record,
                     session_id, protection_reason, quarantined_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                    """,
                    (
                        row["id"],
                        row["timestamp"],
                        row["recorded_at"],
                        row["speaker"],
                        row["subject"],
                        row["text"],
                        row["off_record"],
                        row["session_id"],
                        reason,
                        now,
                    ),
                )
                self._conn.execute("DELETE FROM active_memories WHERE id = ?", (memory_id,))
        return existed

    def replace_claims(self, claims: Iterable[TemporalClaim]) -> int:

        count = 0
        with self._conn:
            self._conn.execute("DELETE FROM temporal_claims")
            for claim in claims:
                self._conn.execute(
                    """
                    INSERT INTO temporal_claims
                    (claim_id, subject, predicate, value, speaker, valid_from, valid_to,
                     recorded_at, evidence_ids_json, relationship_type, confidence,
                     uncertainty_reason, is_literal, is_active)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        claim.claim_id,
                        claim.subject,
                        claim.predicate,
                        claim.value,
                        claim.speaker,
                        claim.valid_from,
                        claim.valid_to,
                        claim.recorded_at,
                        json.dumps(claim.evidence_ids),
                        claim.relationship_type.value,
                        claim.confidence,
                        claim.uncertainty_reason,
                        1 if claim.is_literal else 0,
                        1 if claim.is_active else 0,
                    ),
                )
                count += 1
        return count

    def get_claims(self, subject: Optional[str] = None, predicate: Optional[str] = None) -> List[TemporalClaim]:
        query = "SELECT * FROM temporal_claims WHERE 1=1"
        params: List[Any] = []
        if subject is not None:
            query += " AND subject = ?"
            params.append(subject.lower())
        if predicate is not None:
            query += " AND predicate = ?"
            params.append(predicate.lower())
        query += " ORDER BY valid_from ASC, recorded_at ASC, claim_id ASC"
        rows = self._conn.execute(query, params).fetchall()
        tombstones = self.get_tombstone_ids()
        results: List[TemporalClaim] = []
        for row in rows:
            evidence_ids = json.loads(row["evidence_ids_json"])

            if any(eid in tombstones for eid in evidence_ids):
                continue
            results.append(
                TemporalClaim(
                    claim_id=row["claim_id"],
                    subject=row["subject"],
                    predicate=row["predicate"],
                    value=row["value"],
                    speaker=row["speaker"],
                    valid_from=row["valid_from"],
                    valid_to=row["valid_to"],
                    recorded_at=row["recorded_at"],
                    evidence_ids=evidence_ids,
                    relationship_type=ClaimRelationshipType(row["relationship_type"]),
                    confidence=float(row["confidence"]),
                    uncertainty_reason=row["uncertainty_reason"],
                    is_literal=bool(row["is_literal"]),
                    is_active=bool(row["is_active"]),
                )
            )
        return results

    def remove_claims_referencing(self, memory_id: str) -> int:
        rows = self._conn.execute("SELECT claim_id, evidence_ids_json FROM temporal_claims").fetchall()
        removed = 0
        with self._conn:
            for row in rows:
                eids = json.loads(row["evidence_ids_json"])
                if memory_id in eids:
                    self._conn.execute(
                        "DELETE FROM temporal_claims WHERE claim_id = ?",
                        (row["claim_id"],),
                    )
                    removed += 1
        return removed

    def set_cached_summary(self, cache_key: str, summary_text: str, evidence_ids: List[str]) -> None:
        tombstones = self.get_tombstone_ids()
        if any(eid in tombstones for eid in evidence_ids):
            raise ValueError("Refusing to cache summary containing deleted evidence IDs.")
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO summary_cache
                (cache_key, summary_text, evidence_ids_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (cache_key, summary_text, json.dumps(sorted(set(evidence_ids))), _utc_now_iso()),
            )

    def get_cached_summary(self, cache_key: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT cache_key, summary_text, evidence_ids_json, created_at FROM summary_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        evidence_ids = json.loads(row["evidence_ids_json"])
        tombstones = self.get_tombstone_ids()
        active_ids = self.get_active_id_set()
        if any((eid in tombstones) or (eid not in active_ids) for eid in evidence_ids):

            with self._conn:
                self._conn.execute("DELETE FROM summary_cache WHERE cache_key = ?", (cache_key,))
            return None
        return {
            "cache_key": row["cache_key"],
            "summary_text": row["summary_text"],
            "evidence_ids": evidence_ids,
            "created_at": row["created_at"],
        }

    def invalidate_caches_referencing(self, memory_id: str) -> int:
        rows = self._conn.execute("SELECT cache_key, evidence_ids_json FROM summary_cache").fetchall()
        invalidated = 0
        with self._conn:
            for row in rows:
                eids = json.loads(row["evidence_ids_json"])
                if memory_id in eids:
                    self._conn.execute(
                        "DELETE FROM summary_cache WHERE cache_key = ?",
                        (row["cache_key"],),
                    )
                    invalidated += 1
        return invalidated

    def clear_summary_cache(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) AS c FROM summary_cache")
        count = int(cur.fetchone()["c"])
        with self._conn:
            self._conn.execute("DELETE FROM summary_cache")
        return count

    def log_deletion_event(
        self,
        memory_id: str,
        status: str,
        components_updated: List[str],
        note: str = "",
    ) -> None:

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO deletion_audit_log
                (memory_id, deleted_at, status, components_updated_json, note)
                VALUES (?, ?, ?, ?, ?)
                """,
                (memory_id, _utc_now_iso(), status, json.dumps(components_updated), note),
            )

    def get_deletion_audit_log(self) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT event_id, memory_id, deleted_at, status, components_updated_json, note "
            "FROM deletion_audit_log ORDER BY event_id ASC"
        ).fetchall()
        return [
            {
                "event_id": row["event_id"],
                "memory_id": row["memory_id"],
                "deleted_at": row["deleted_at"],
                "status": row["status"],
                "components_updated": json.loads(row["components_updated_json"]),
                "note": row["note"],
            }
            for row in rows
        ]

    def set_index_state(self, key: str, value: str) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO index_state (state_key, state_value, updated_at)
                VALUES (?, ?, ?)
                """,
                (key, value, _utc_now_iso()),
            )

    def get_index_state(self) -> Dict[str, str]:
        rows = self._conn.execute("SELECT state_key, state_value FROM index_state").fetchall()
        return {row["state_key"]: row["state_value"] for row in rows}

    def get_counts(self) -> Dict[str, int]:
        tables = (
            "active_memories",
            "protected_memories",
            "deletion_tombstones",
            "temporal_claims",
            "summary_cache",
            "deletion_audit_log",
            "ingestion_rejections",
        )
        counts: Dict[str, int] = {}
        for table in tables:
            counts[table] = int(self._conn.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()["c"])
        return counts
