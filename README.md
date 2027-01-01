# Chronis Temporal-Safe, Adversarially Hardened AI Memory Engine

A deterministic, privacy-gated, bi-temporal AI memory engine built for the **Chronis AI/ML Engineer Internship Assignment**. Designed for correctness, temporal safety, adversarial resilience, and reproducibility — with **zero paid APIs** and **zero required credentials**.

## Key Features

- **Strict JSONL ingestion & validation** (`src/chronis/ingestion.py`): Validates required fields, unique IDs, ISO-8601 timestamps (normalized to UTC), strict booleans, and session IDs; logs malformed lines without leaking sensitive text.
- **Architectural privacy enforcement** (`src/chronis/storage.py`, `src/chronis/privacy.py`): Physically separates `active_memories` (SQL `CHECK (is_deleted = 0 AND off_record = 0)`) from `protected_memories` and persists durable `deletion_tombstones` so deleted/off-record records never enter BM25, vector indexes, claims, caches, prompts, or answers — even after rebuilds or restarts.
- **Hybrid retrieval + RRF fusion** (`src/chronis/retrieval.py`, `src/chronis/ranking.py`): Combines pure-Python Okapi BM25 (`k1=1.5`, `b=0.75`) with pluggable dense semantic embeddings (`SentenceTransformerBackend` or explicitly labeled `TfidfSvdBackend` fallback) using Reciprocal Rank Fusion (`k=60`) with deterministic tie-breaking.
- **Speaker vs. subject attribution**: Explicitly stores and filters both `speaker` and `subject` so statements like *"Meera prefers tea"* (speaker=`ravi`, subject=`meera`) are never misattributed.
- **Bi-temporal claim resolution** (`src/chronis/temporal.py`): Supports `sustained_update`, `temporary_exception`, `unresolved_contradiction`, and `time_scoped_fact` across both valid time (`[valid_from, valid_to)`) and transaction time (`recorded_at`).
- **Evidence-grounded answering & post-generation validator** (`src/chronis/answering.py`, `src/chronis/validation.py`): Emits strict 5-field JSON (`answer`, `status`, `evidence_ids`, `claim_type`, `confidence`) with fail-closed validation against allowlisted evidence IDs, ungrounded dates, and unsupported diagnostic/characterological labels.
- **Prompt-injection isolation**: Separates trusted rules, user questions, and untrusted transcript data into structured envelopes; security is enforced in Python/SQL rather than prompt text.

## Repository Layout

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── config.py
├── main.py                  # CLI entrypoint
├── api.py                   # Optional FastAPI HTTP wrapper
├── data/
│   ├── dataset.jsonl        # 50 synthetic records (Jan–Jul 2026, 4 speakers)
│   └── evaluation.jsonl     # 20 fixed evaluation questions
├── src/chronis/
│   ├── __init__.py
│   ├── models.py
│   ├── ingestion.py
│   ├── storage.py
│   ├── privacy.py
│   ├── retrieval.py
│   ├── ranking.py
│   ├── temporal.py
│   ├── answering.py
│   ├── validation.py
│   └── evaluation.py
├── tests/
│   ├── conftest.py
│   ├── test_ingestion.py
│   ├── test_privacy.py
│   ├── test_retrieval.py
│   ├── test_temporal.py
│   ├── test_answering.py
│   └── test_adversarial.py
├── reports/
│   ├── benchmark.md
│   ├── benchmark_results.json
│   └── adversarial_test_report.md
├── decisions.md
└── AI_USAGE_LOG.md
```

## Setup & Installation

Requires Python 3.7+ (tested on Python 3.7.0; recommended Python 3.11+ for neural embeddings).

```bash
pip install -r requirements.txt
```

### Enabling Neural Semantic Embeddings (`sentence-transformers`)

On Python 3.11+ (with internet access to download `all-MiniLM-L6-v2` on first run):

```bash
pip install "sentence-transformers>=2.7.0,<4.0.0"
```

When `sentence-transformers` is not installed (e.g., offline or Python 3.7), Chronis runs automatically using **`TfidfSvdBackend`** (word+char n-gram TF-IDF + TruncatedSVD + L2 normalization) and **explicitly labels** every hit, CLI message, and benchmark report with `"embedding_backend": "tfidf_svd_fallback"`. It never silently replaces semantic search with keyword search while claiming neural embeddings are active.

You can force a backend via environment variable:
```bash
# auto | sentence_transformers | tfidf_svd_fallback
CHRONIS_EMBEDDING_BACKEND=auto python main.py evaluate
```

## Quickstart Commands

```bash
# 1. Ingest and validate dataset.jsonl
python main.py ingest --reset

# 2. Query with temporal scope
python main.py ask "What morning drink did the user prefer in March 2026?" --as-of 2026-03-31T23:59:59Z

# 3. Query speaker vs subject attribution
python main.py ask "What drink does Meera prefer in the morning?"

# 4. Delete a memory across all active paths (fail-closed)
python main.py delete M044 --reason user_requested

# 5. Inspect database and index status
python main.py status

# 6. Rebuild active claims & indexes (respects tombstones)
python main.py rebuild-index

# 7. Run reproducible benchmark (writes reports/benchmark.md & benchmark_results.json)
python main.py evaluate

# 8. Run full automated + adversarial pytest suite
python -m pytest -v

# 9. Optional FastAPI server
python main.py serve --host 127.0.0.1 --port 8000
```

## Latest Measured Results

See [reports/benchmark.md](reports/benchmark.md) and [reports/adversarial_test_report.md](reports/adversarial_test_report.md) for complete details.

- **Automated tests:** `27 passed, 0 failed` (`python -m pytest -v`).
- **Benchmark (`tfidf_svd_fallback`, 50 records, 44 active, 6 protected, 20 fixed questions):**

| Method | Recall@3 | Recall@5 | MRR | Abstention Acc | Overall Status Acc | Leakage Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Semantic-only baseline (`tfidf_svd_fallback`) | 0.9167 | 0.9524 | 0.8810 | 1.0000 | 1.0000 | 0.0000 |
| BM25-only (diagnostic) | 0.8571 | 0.8810 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| **Hybrid RRF (BM25 + Semantic)** | **0.8571** | **0.9167** | **1.0000** | **1.0000** | **1.0000** | **0.0000** |

## Deletion Guarantee Note

`delete(memory_id)` guarantees **logical deletion**, **removal from active BM25 and vector indexes**, **claim cleanup**, **cache invalidation**, and **tombstone prevention against resurrection across rebuilds and restarts**. It does **not** guarantee physical erasure from storage media, WAL logs, or backups (see [decisions.md](decisions.md#5-privacy-enforcement-and-deletion-guarantees)).

## Further Reading

- [Architecture Decision Memo](decisions.md)
- [Benchmark Report](reports/benchmark.md)
- [Adversarial Test Report](reports/adversarial_test_report.md)
- [AI Usage Disclosure](AI_USAGE_LOG.md)
