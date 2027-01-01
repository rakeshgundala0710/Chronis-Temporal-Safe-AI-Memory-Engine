# AI Usage Disclosure — Chronis Memory Engine

This one-page disclosure documents how AI assistance was used to design, implement, and verify this project.

## 1. AI Tools and Models Used

- **Antigravity IDE assistant (Gemini Helium, High)** — used for architecture scaffolding, code generation across `src/chronis/`, synthetic dataset drafting, pytest test authoring, and documentation drafting.

## 2. Purposes

- Translating the Chronis assignment specification into modular Python code (`models.py`, `storage.py`, `privacy.py`, `ingestion.py`, `retrieval.py`, `ranking.py`, `temporal.py`, `answering.py`, `validation.py`, `evaluation.py`).
- Drafting a 50-record synthetic JSONL dataset (`data/dataset.jsonl`) and 20-question fixed evaluation suite (`data/evaluation.jsonl`).
- Writing unit and adversarial pytest suites and capturing real benchmark metrics.

## 3. Key Prompts and Refinements

- **Master Build Prompt:** Full specification defining the 12 objectives, strict schema, 4 temporal relationship types, 8 adversarial scenarios, RRF fusion, fail-closed deletion, and honesty constraints.
- **Refinement during runtime inspection:** Checking `python --version` revealed Python 3.7.0 without `sentence-transformers`. Rather than silently downgrading semantic search to BM25, the design was refined to implement a clean `BaseEmbeddingBackend` interface with an explicitly labeled local dense fallback (`tfidf_svd_fallback`) plus exact Python 3.11+ upgrade instructions in `README.md` and `requirements.txt`.

## 4. Real AI-Generated Bug Found and Corrected

During the first real `pytest` execution (`21 passed, 6 failed`), automated testing exposed **three real bugs** in the initial generated code:

1. **Bi-temporal late-arriving closure bug (`temporal.py`):** The initial `resolve_claims_as_of()` filtered `recorded_at <= as_of_recorded_time` *after* `_resolve_claim_intervals()` had already closed `L001` (Austin, Jan 10) using late-arriving `L002` (Seattle, valid Feb 15, recorded May 1). Querying what the system knew on March 1 returned `[]` instead of `["Austin"]`. **Fix:** Filter by `recorded_at` first, reopen intervals closed solely by future-recorded claims, and re-run interval resolution strictly inside the known subset.
2. **Over-strict date validator (`validation.py`):** `validate_answer_payload()` rejected valid `as_of` responses like `"as of 2026-03-31"` because `2026-03-31` did not appear in `M012`'s timestamp (`2026-02-18`). **Fix:** Pass authorized query cutoff `scope_dates` separately while keeping fabricated dates blocked.
3. **Stopword leakage in fallback vectors (`retrieval.py` / `answering.py`):** Leaving English stopwords in `TfidfVectorizer` caused `"What is the user's passport number?"` and paraphrased deleted-memory queries to falsely match `M026` (`"I believe the user's favorite book genre..."`) and return `uncertain` instead of `insufficient_evidence`. **Fix:** Added `stop_words="english"` and required real non-stopword content overlap in `_is_relevant_to_question()`.

## 5. AI Suggestion Rejected (With Reason)

- **Silently substituting keyword search / mock embeddings or rewriting `evaluation.jsonl` to push Hybrid Recall above Baseline:** Rejected. Keeping `evaluation.jsonl` frozen preserved honest empirical results: Hybrid RRF beat `semantic_only` on MRR (`1.0000` vs `0.8810`), while `semantic_only` (`tfidf_svd_fallback`) scored higher on Recall@3 (`0.9167` vs `0.8571`) and Recall@5 (`0.9524` vs `0.9167`). Reporting the real delta and explaining why (BM25 lexical distractors on multi-evidence queries) is more scientifically honest than gaming the benchmark.

## 6. Independently Evaluated Decisions

- Table-level SQLite separation (`active_memories` vs `protected_memories` with `CHECK` constraints) plus durable `deletion_tombstones` for fail-closed deletion.
- Clear distinction between logical deletion / cache invalidation and physical media erasure.
- Honest labeling of `tfidf_svd_fallback` vs neural `SentenceTransformerBackend`.
- Freezing `data/evaluation.jsonl` prior to evaluating fixes.

## 7. Independently Verified Implementation and Testing Tasks

- Executed `python -m pytest -v` directly in the workspace (final result: **27/27 passed**).
- Executed `python main.py evaluate` directly to generate `reports/benchmark.md` and `reports/benchmark_results.json`.
- Verified individual post-fix JSON outputs for all 8 adversarial scenarios (`ADV-01` through `ADV-08`).
- Reviewers are encouraged to re-run `python -m pytest -v` and `python main.py evaluate` directly to reproduce every reported number.
