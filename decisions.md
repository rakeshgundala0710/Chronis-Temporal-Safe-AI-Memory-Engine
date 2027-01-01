# Chronis Memory Engine — Architecture Decision Memo

## 1. Overall Architecture

Chronis separates responsibilities into deterministic, testable modules under `src/chronis/`:

1. **`ingestion.py` & `models.py`** — Strict JSONL validation, UTC timestamp normalization, Pydantic schema enforcement.
2. **`privacy.py`** — Architectural eligibility gates, indirect prompt-injection flagging, sarcasm/hypothetical detection, disallowed label filtering, and trusted-vs-untrusted prompt envelope construction.
3. **`storage.py`** — SQLite WAL persistence physically separating `active_memories` (SQL `CHECK (is_deleted = 0)` and `CHECK (off_record = 0)`) from `protected_memories`, plus durable `deletion_tombstones`, `temporal_claims`, `summary_cache`, and content-free `deletion_audit_log`.
4. **`retrieval.py` & `ranking.py`** — Pure-Python Okapi BM25 lexical index, pluggable dense vector index (`SentenceTransformerBackend` or explicitly labeled `TfidfSvdBackend` fallback), metadata/bi-temporal pre-filtering, and Reciprocal Rank Fusion (RRF) with deterministic tie-breaking.
5. **`temporal.py`** — Bi-temporal claim extraction and resolution over `[valid_from, valid_to)` intervals and `recorded_at` transaction time.
6. **`answering.py` & `validation.py`** — Deterministic template-grounded answer generation, transparent confidence scoring, and fail-closed post-generation validation.
7. **`evaluation.py`** — Reproducible benchmark runner comparing `semantic_only`, `bm25_only`, and `hybrid` on `data/evaluation.jsonl`.

## 2. Data Model and Storage Choices

- **Why SQLite (WAL mode)?** Zero external infrastructure, atomic transactions, strict `CHECK` constraints, reproducible local file state, and full compatibility with Python's standard library.
- **Why separate `active_memories` and `protected_memories`?** A single table with a `WHERE is_deleted = 0` convention is one forgotten clause away from a privacy leak. Physical table separation plus SQL `CHECK` constraints and a durable `deletion_tombstones` table create triple defense-in-depth.
- **Timezone policy:** All ISO-8601 timestamps are normalized to UTC (`YYYY-MM-DDTHH:MM:SSZ`). Naive inputs are treated as UTC per `config.py`.

## 3. Hybrid Retrieval and Ranking Strategy

- **Lexical signal:** Pure-Python Okapi BM25 (`k1=1.5`, `b=0.75`). Hyphenated identifiers (e.g., `CHRONIS-409`, `MikroTik-RB5009`) are indexed both intact and split into sub-tokens to preserve exact-match precision and partial recall.
- **Semantic signal:** Interface `BaseEmbeddingBackend` supports `SentenceTransformerBackend` (`all-MiniLM-L6-v2`) when `sentence-transformers` is installed (Python 3.11+). On this Python 3.7 runtime where `sentence-transformers` is unavailable, `TfidfSvdBackend` (word+char TF-IDF + `TruncatedSVD` + L2 normalization) runs instead and explicitly labels every result and report with `"tfidf_svd_fallback"` — never masquerading as neural embeddings.
- **Fusion:** Reciprocal Rank Fusion (`rrf_k=60`, `bm25_weight=1.0`, `semantic_weight=1.0`):
  `RRF_score(d) = sum_i (weight_i / (60 + rank_i(d)))`
  Tie-breaking is fully deterministic: `(-rrf_score, -max_normalized_signal, -timestamp_epoch, doc_id)`.
- **Measured trade-off:** On the 20-question benchmark with `tfidf_svd_fallback`, hybrid RRF raised MRR from `0.8810` (`semantic_only`) to **`1.0000`** (`+0.1190`), while `semantic_only` achieved higher Recall@3 (`0.9167` vs `0.8571`) and Recall@5 (`0.9524` vs `0.9167`) because BM25 pulled lexical distractors (`M013`, `M007`) above secondary supporting records on multi-evidence questions (`Q02`, `Q05`, `Q12`).

## 4. Temporal Modelling Approach

- **Bi-temporal dimensions:**
  - *Valid time* (`[valid_from, valid_to)`): half-open interval when a claim held in the represented world. `valid_to=None` explicitly represents an unknown/open-ended end date rather than a fabricated date.
  - *Transaction time* (`recorded_at`): when the system learned/recorded the statement.
- **Four explicit relationship types:** `sustained_update`, `temporary_exception`, `unresolved_contradiction`, and `time_scoped_fact`.
- **Correctness fix for late-arriving records:** `resolve_claims_as_of()` filters by `recorded_at <= as_of_recorded_time` **first**, re-derives interval closures strictly among claims known at that point, and only then filters by `as_of_valid_time`. This prevents a late-arriving update recorded in May from retroactively erasing Austin as the system's March knowledge.

## 5. Privacy Enforcement and Deletion Guarantees

- **Gate placement:** Enforced before index construction, BM25 indexing, vector indexing, retrieval, ranking, claim extraction, prompt envelope construction, caching, and answer validation.
- **Deletion sequence (`delete(memory_id)`):**
  1. Persist tombstone in `deletion_tombstones` **first** (fail-closed anchor).
  2. Move record out of `active_memories` into `protected_memories`.
  3. Remove from in-memory BM25 and dense vector indexes.
  4. Remove derived `temporal_claims` referencing `memory_id`.
  5. Invalidate all `summary_cache` entries listing `memory_id` (and clear the whole cache on partial failure).
  6. Append a content-free audit event to `deletion_audit_log`.
- **Honest deletion guarantee (logical vs. physical erasure):**
  - Chronis provides **logical deletion, active-index removal, cache invalidation, and tombstone resurrection prevention**.
  - It does **not** guarantee secure physical erasure from underlying SSD/HDD media, SQLite WAL pages, OS swap, or filesystem backups. Physical sanitization would require `VACUUM` + `PRAGMA secure_delete=ON` on encrypted storage with cryptographic key erasure (crypto-shredding).

## 6. Prompt-Injection Isolation

- Prompt-injection defense is enforced in Python code and SQL isolation, **not** by telling an LLM "please ignore malicious text."
- `build_prompt_envelope()` keeps trusted instructions, the user question, and untrusted transcript records in separate JSON fields marked `trust_level="untrusted_transcript_data"`.
- Transcript text is never passed to `eval`, `exec`, dynamic SQL, or administrative functions.

## 7. Abstention and Evidence Validation

- Every answer conforms to the strict 5-field JSON schema (`answer`, `status`, `evidence_ids`, `claim_type`, `confidence`).
- `compute_confidence()` uses a transparent formula: `0.50 * retrieval_strength + 0.30 * source_trust + 0.20 * agreement_factor`.
- `validate_answer_payload()` blocks missing/unknown/deleted/off-record/out-of-set evidence IDs, inconsistent status/confidence combinations, ungrounded years/ISO dates/months (allowing explicit query `scope_dates`), and unsupported medical/diagnostic/characterological labels. Violations fail closed to `insufficient_evidence`.
- **Validation limit:** Regex/rule-based validators cannot verify arbitrary free-form paraphrases or semantic entailment of nuanced claims; that would require a calibrated NLI model or human review.

## 8. Alternatives Considered and Rejected

- **LangChain / heavy agent frameworks:** Rejected to avoid hidden abstractions, dependency bloat, and brittle prompt-only security.
- **Paid LLM APIs as a hard requirement:** Rejected so the system runs deterministically offline with zero credentials.
- **Single SQL table with soft-delete flag:** Rejected due to higher accidental leakage risk across future queries.
- **Silently substituting BM25 for semantic retrieval:** Rejected as dishonest; fallback backend is explicitly named `tfidf_svd_fallback`.

## 9. Known Failure Modes

1. **Rule-based claim extraction fragility:** Novel phrasing outside deterministic patterns skips structured temporal extraction and falls back to quoted direct retrieval.
2. **Sarcasm/hypothetical recall limits:** Subtle irony without lexical markers (`/s`, `"yeah right"`, `"hypothetically"`) can be misclassified as literal.
3. **Heuristic relevance gating:** `_is_relevant_to_question()` uses non-stopword overlap and a small list of out-of-scope keywords; sufficiently clever paraphrases of unrelated questions could still trigger `uncertain` on loosely related records.
4. **Injection-only query UX:** When the only matching hits for a query are flagged prompt injections (`ADV-01`), fallback retrieval can surface another loosely matching record mentioning the same speaker (`M031`) rather than explicitly saying the matching records were filtered as untrusted instructions.
5. **Single-process in-memory indexes:** BM25 and dense vectors live in memory and rebuild from SQLite on startup; concurrent multi-worker writes are not supported.

## 10. Performance and Scalability Constraints

- At ~50 records: ingestion + SVD index build takes <100 ms; retrieval takes <5 ms; SQLite DB is tens of kilobytes.
- Current bottlenecks beyond ~10,000 records: full in-memory NumPy matrix scan (`O(N * D)`), Python-loop BM25 scoring (`O(N * |Q|)`), full SVD refit on every rebuild, and scanning `summary_cache` JSON arrays during deletion.

## 11. What Must Change to Scale from 50 Records to 10 Million Records

| Layer | 50 Records (Current) | 10 Million Records (Target Architecture) |
| --- | --- | --- |
| Primary Store | Single SQLite WAL file | Partitioned PostgreSQL (by `tenant_id` + time) with row-level security (RLS) |
| Lexical Index | Pure-Python in-memory BM25 | Distributed OpenSearch / Elasticsearch or Postgres `pg_search` with tenant-scoped shards |
| Vector Index | Dense NumPy exact cosine scan | ANN index (HNSW/IVF via Qdrant, Milvus, or `pgvector`) with pre-filtering on `tenant_id`, `is_deleted`, `off_record` |
| Temporal Queries | In-memory interval re-derivation | Bi-temporal indexed range columns (`tstzrange` + GiST indexes in Postgres) |
| Caching & Deletion | SQLite `summary_cache` full scan | Redis + inverted dependency index (`memory_id -> cache_key[]`) + async CDC/Kafka event fan-out with tombstones & short TTLs |
| Concurrency & Consistency | Single process | Idempotent transactional outbox pattern, versioned index generations, and read-side tombstone Bloom/Redis set for immediate fail-closed reads |
| Access Control | Single-user local CLI/API | OAuth2/JWT tenant identity propagated into DB RLS, search pre-filters, and audit trails |
| Physical Erasure | Logical deletion + quarantine | Automated crypto-shredding (per-user DEK destruction) + scheduled compaction of backups/snapshots |
| Claim Extraction & NLI | Deterministic regex templates | Audited hybrid pipeline (structured extraction + NLI entailment validator + human escalation for high-risk medical/financial claims) |
