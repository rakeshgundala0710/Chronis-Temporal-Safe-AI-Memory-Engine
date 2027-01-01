from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import DEFAULT_CONFIG
from chronis.answering import MemoryEngine
from chronis.evaluation import run_benchmark


def _make_engine() -> MemoryEngine:
    return MemoryEngine(
        db_path=DEFAULT_CONFIG.db_path,
        embedding_mode=DEFAULT_CONFIG.embedding_backend,
        st_model_name=DEFAULT_CONFIG.sentence_transformer_model,
        rrf_k=DEFAULT_CONFIG.rrf_k,
        bm25_k1=DEFAULT_CONFIG.bm25_k1,
        bm25_b=DEFAULT_CONFIG.bm25_b,
        bm25_weight=DEFAULT_CONFIG.bm25_weight,
        semantic_weight=DEFAULT_CONFIG.semantic_weight,
        svd_components=DEFAULT_CONFIG.svd_components,
    )


def cmd_ingest(args: argparse.Namespace) -> int:
    engine = _make_engine()
    try:
        path = Path(args.dataset) if args.dataset else DEFAULT_CONFIG.dataset_path
        report = engine.ingest(path, strict=args.strict, reset_store=args.reset)
        print(json.dumps(report.model_dump(mode="json"), indent=2))
        if engine.retriever.fallback_notice:
            print(f"[NOTICE] {engine.retriever.fallback_notice}", file=sys.stderr)
        return 0
    finally:
        engine.close()


def cmd_ask(args: argparse.Namespace) -> int:
    engine = _make_engine()
    try:
        if engine.store.get_counts()["active_memories"] == 0:
            engine.ingest(DEFAULT_CONFIG.dataset_path, reset_store=True)
        resp, hits, _ = engine.answer(
            question=args.question,
            method=args.method,
            top_k=args.top_k,
            subject=args.subject,
            as_of_valid_time=args.as_of,
            as_of_recorded_time=args.recorded_as_of,
        )
        output = resp.model_dump(mode="json")
        if args.show_hits:
            output["retrieved_hits"] = [h.model_dump(mode="json") for h in hits]
        print(json.dumps(output, indent=2))
        return 0
    finally:
        engine.close()


def cmd_delete(args: argparse.Namespace) -> int:
    engine = _make_engine()
    try:
        result = engine.delete(args.memory_id, reason=args.reason)
        print(json.dumps(result.model_dump(mode="json"), indent=2))
        return 0 if result.success else 1
    finally:
        engine.close()


def cmd_evaluate(args: argparse.Namespace) -> int:
    engine = _make_engine()
    try:
        dataset_path = Path(args.dataset) if args.dataset else DEFAULT_CONFIG.dataset_path
        eval_path = Path(args.eval_file) if args.eval_file else DEFAULT_CONFIG.evaluation_path
        ingest_report = engine.ingest(dataset_path, reset_store=True)
        counts = engine.store.get_counts()
        payload = run_benchmark(
            engine=engine,
            eval_path=eval_path,
            reports_dir=DEFAULT_CONFIG.reports_dir,
            dataset_count=ingest_report.total_lines,
            active_count=counts["active_memories"],
            protected_count=counts["protected_memories"],
            k_values=DEFAULT_CONFIG.eval_k_values,
        )
        print(f"Embedding backend: {payload['embedding_backend']}")
        if payload.get("fallback_notice"):
            print(f"[NOTICE] {payload['fallback_notice']}")
        for method in ("semantic_only", "bm25_only", "hybrid"):
            m = payload["results"][method]["metrics"]
            print(
                f"{method:14s} | Recall@3={m['recall@3']:.4f} | Recall@5={m['recall@5']:.4f} "
                f"| MRR={m['mrr']:.4f} | Abstention={m['abstention_accuracy']:.4f} "
                f"| StatusAcc={m['overall_status_accuracy']:.4f} | Leakage={m['leakage_rate']:.4f}"
            )
        print(f"Reports written to {DEFAULT_CONFIG.reports_dir / 'benchmark.md'} and benchmark_results.json")
        return 0
    finally:
        engine.close()


def cmd_status(_: argparse.Namespace) -> int:
    engine = _make_engine()
    try:
        status = {
            "db_path": str(DEFAULT_CONFIG.db_path),
            "embedding_backend": engine.retriever.embedding_backend,
            "fallback_notice": engine.retriever.fallback_notice,
            "counts": engine.store.get_counts(),
            "index_state": engine.store.get_index_state(),
        }
        print(json.dumps(status, indent=2))
        return 0
    finally:
        engine.close()


def cmd_rebuild_index(_: argparse.Namespace) -> int:
    engine = _make_engine()
    try:
        indexed = engine.rebuild_indexes()
        print(
            json.dumps(
                {
                    "rebuilt": True,
                    "active_indexed_count": indexed,
                    "embedding_backend": engine.retriever.embedding_backend,
                },
                indent=2,
            )
        )
        return 0
    finally:
        engine.close()


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("api:app", host=args.host, port=args.port, reload=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chronis",
        description="Chronis Temporal-Safe, Adversarially Hardened AI Memory Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Validate and ingest JSONL dataset.")
    p_ing.add_argument("--dataset", help="Path to JSONL dataset (default: data/dataset.jsonl).")
    p_ing.add_argument("--strict", action="store_true", help="Abort on first malformed record.")
    p_ing.add_argument("--reset", action="store_true", help="Reset database before ingestion.")
    p_ing.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Query the memory engine and emit validated JSON.")
    p_ask.add_argument("question", help="Question to answer.")
    p_ask.add_argument("--method", choices=["hybrid", "semantic_only", "bm25_only"], default="hybrid")
    p_ask.add_argument("--top-k", type=int, default=DEFAULT_CONFIG.default_top_k)
    p_ask.add_argument("--subject", help="Optional subject filter.")
    p_ask.add_argument("--as-of", dest="as_of", help="Optional valid-time ISO-8601 cutoff.")
    p_ask.add_argument("--recorded-as-of", help="Optional transaction-time ISO-8601 cutoff.")
    p_ask.add_argument("--show-hits", action="store_true", help="Include authorized retrieval hits.")
    p_ask.set_defaults(func=cmd_ask)

    p_del = sub.add_parser("delete", help="Delete a memory across all active paths (fail-closed).")
    p_del.add_argument("memory_id", help="Memory record ID to delete (e.g. M001).")
    p_del.add_argument("--reason", default="user_requested")
    p_del.set_defaults(func=cmd_delete)

    p_eval = sub.add_parser("evaluate", help="Run baseline vs hybrid evaluation benchmark.")
    p_eval.add_argument("--dataset", help="Optional override dataset path.")
    p_eval.add_argument("--eval-file", help="Optional override evaluation.jsonl path.")
    p_eval.set_defaults(func=cmd_evaluate)

    p_stat = sub.add_parser("status", help="Display database, index, and backend status.")
    p_stat.set_defaults(func=cmd_status)

    p_reb = sub.add_parser("rebuild-index", help="Rebuild claims and active retrieval indexes.")
    p_reb.set_defaults(func=cmd_rebuild_index)

    p_srv = sub.add_parser("serve", help="Run optional lightweight FastAPI HTTP interface.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.set_defaults(func=cmd_serve)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(main())
