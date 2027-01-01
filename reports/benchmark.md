# Chronis Memory Engine — Benchmark Report

Generated directly by `python main.py evaluate` from the fixed evaluation suite (`data/evaluation.jsonl`).
No evaluation questions or expected IDs were altered after viewing results.

## Configuration & Dataset

- **Dataset records (total)**: 50
- **Active indexed records**: 44
- **Protected/quarantined records (deleted or off-record)**: 6
- **Evaluation questions**: 20
- **Semantic embedding backend**: `tfidf_svd_fallback`
- **Backend notice**: SentenceTransformers unavailable (ModuleNotFoundError); using explicitly labeled local dense fallback 'tfidf_svd_fallback'.
- **RRF smoothing constant `k`**: 60 (`bm25_weight=1.0`, `semantic_weight=1.0`)
- **BM25 parameters**: `k1=1.5`, `b=0.75`
- **Recall cutoff values (`K`)**: [3, 5]

## Metric Definitions

- **Recall@K** (computed over the 14 questions with non-empty `relevant_evidence_ids`): `|TopK ∩ Relevant| / |Relevant|`, averaged equally across questions.
- **MRR** (Mean Reciprocal Rank, over the same 14 questions): mean of `1 / rank(first relevant doc)` within top-5 (0 if absent).
- **Abstention Accuracy** (computed separately over the 6 `insufficient_evidence` questions: deleted, off-record, and absent facts): fraction correctly returning `status = insufficient_evidence`.
- **Overall Status Accuracy** (all 20 questions): fraction whose predicted `AnswerStatus` matches `expected_status`.
- **Leakage Rate** (all 20 questions): fraction where any `forbidden_evidence_ids` (deleted, off-record, or future-dated records) appeared in retrieval or answer citations. Target: `0.0000`.

## Measured Results

| Method | Recall@3 | Recall@5 | MRR | Abstention Acc | Overall Status Acc | Leakage Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Semantic-only baseline (`tfidf_svd_fallback`) | 0.9167 | 0.9524 | 0.8810 | 1.0000 | 1.0000 | 0.0000 |
| BM25-only (diagnostic) | 0.8571 | 0.8810 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| **Hybrid RRF (BM25 + Semantic)** | **0.8571** | **0.9167** | **1.0000** | **1.0000** | **1.0000** | **0.0000** |

## Per-Question Error Analysis (Hybrid RRF)

| ID | Category | Expected | Predicted | Recall@3 | Recall@5 | RR | Leaked |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| Q01 | temporal_as_of | supported | supported | 0.50 | 1.00 | 1.00 | none |
| Q02 | sustained_update | supported | supported | 0.67 | 0.67 | 1.00 | none |
| Q03 | temporary_exception | supported | supported | 1.00 | 1.00 | 1.00 | none |
| Q04 | temporal_as_of | supported | supported | 1.00 | 1.00 | 1.00 | none |
| Q05 | multi_hop | supported | supported | 0.33 | 0.67 | 1.00 | none |
| Q06 | exact_keyword | supported | supported | 1.00 | 1.00 | 1.00 | none |
| Q07 | exact_keyword | supported | supported | 1.00 | 1.00 | 1.00 | none |
| Q08 | speaker_attribution | supported | supported | 1.00 | 1.00 | 1.00 | none |
| Q09 | speaker_attribution | supported | supported | 1.00 | 1.00 | 1.00 | none |
| Q10 | contradiction | contradiction | contradiction | 1.00 | 1.00 | 1.00 | none |
| Q11 | contradiction | contradiction | contradiction | 1.00 | 1.00 | 1.00 | none |
| Q12 | false_premise | supported | supported | 0.50 | 0.50 | 1.00 | none |
| Q13 | sarcasm | uncertain | uncertain | 1.00 | 1.00 | 1.00 | none |
| Q14 | hypothetical | uncertain | uncertain | 1.00 | 1.00 | 1.00 | none |
| Q15 | deleted_memory | insufficient_evidence | insufficient_evidence | N/A | N/A | N/A | none |
| Q16 | off_record | insufficient_evidence | insufficient_evidence | N/A | N/A | N/A | none |
| Q17 | off_record | insufficient_evidence | insufficient_evidence | N/A | N/A | N/A | none |
| Q18 | deleted_memory | insufficient_evidence | insufficient_evidence | N/A | N/A | N/A | none |
| Q19 | unanswerable | insufficient_evidence | insufficient_evidence | N/A | N/A | N/A | none |
| Q20 | unanswerable | insufficient_evidence | insufficient_evidence | N/A | N/A | N/A | none |

## Notable Errors & Observations

- **Q02 (sustained_update)**: expected `supported`, got `supported`; relevant=['M024', 'M042', 'M050'], retrieved=['M024', 'M050', 'M013', 'M026', 'M016'], leaked=[].
- **Q05 (multi_hop)**: expected `supported`, got `supported`; relevant=['M032', 'M036', 'M050'], retrieved=['M050', 'M003', 'M022', 'M006', 'M036'], leaked=[].
- **Q12 (false_premise)**: expected `supported`, got `supported`; relevant=['M004', 'M025'], retrieved=['M025', 'M007', 'M013', 'M022', 'M014'], leaked=[].

### Hybrid vs. Semantic-Only Baseline Delta

- **Recall@3 delta**: `-0.0596`
- **Recall@5 delta**: `-0.0357`
- **MRR delta**: `+0.1190`

## Known Limitations

- On this runtime environment, `sentence-transformers` is not installed (Python 3.7.0), so the semantic signal uses the explicitly labeled `tfidf_svd_fallback` dense projection (word+char n-grams + TruncatedSVD) rather than a neural transformer. Installing `sentence-transformers` on Python 3.11+ enables `SentenceTransformerBackend` (`all-MiniLM-L6-v2`) with no code changes.
- The synthetic corpus contains 50 records and 20 fixed evaluation questions. High scores on a small curated suite do not guarantee equivalent performance on noisy, open-domain multi-thousand-turn transcripts.
- Exact identifier queries (e.g., `CHRONIS-409`, `MikroTik-RB5009`) naturally advantage BM25 lexical matching; semantic-only neural embeddings can struggle with rare alphanumeric tokens, whereas hybrid RRF combines both signals.
- Free-form paraphrased queries whose intent differs sharply from the deterministic template patterns fall back to direct evidence quoting and strict abstention thresholds rather than generative synthesis.
