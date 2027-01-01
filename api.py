from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
STATIC_DIR = BASE_DIR / "static"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import DEFAULT_CONFIG
from chronis.answering import MemoryEngine
from chronis.evaluation import run_benchmark

app = FastAPI(
    title="Chronis Temporal-Safe AI Memory Engine",
    version="0.1.0",
    description="Privacy-gated, bi-temporal, adversarially hardened memory retrieval API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8001",
        "http://localhost:8001",
        "http://127.0.0.1:8501",
        "http://localhost:8501",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
)

_engine = MemoryEngine(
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

if (
    _engine.store.get_counts()["active_memories"] == 0
    and _engine.store.get_counts()["protected_memories"] == 0
):
    _engine.ingest(DEFAULT_CONFIG.dataset_path, reset_store=True)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    method: str = Field(default="hybrid")
    top_k: int = Field(default=5, ge=1, le=20)
    subject: Optional[str] = None
    as_of_valid_time: Optional[str] = None
    as_of_recorded_time: Optional[str] = None


@app.get("/")
def root():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file), media_type="text/html")
    return HTMLResponse("<h1>Chronis Memory Engine</h1><p>Open <a href='/docs'>/docs</a>.</p>")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "embedding_backend": _engine.retriever.embedding_backend,
        "counts": _engine.store.get_counts(),
    }


@app.get("/api/status")
def api_status() -> dict:
    return {
        "embedding_backend": _engine.retriever.embedding_backend,
        "fallback_notice": _engine.retriever.fallback_notice,
        "rrf_k": _engine.retriever.rrf_k,
        "bm25_k1": _engine.retriever.bm25_index.k1,
        "bm25_b": _engine.retriever.bm25_index.b,
        "counts": _engine.store.get_counts(),
        "deletion_audit_log": _engine.store.get_deletion_audit_log(),
    }


@app.get("/api/claims")
def api_claims(subject: Optional[str] = None) -> dict:
    subj = None if not subject or subject == "all" else subject
    claims = _engine.store.get_claims(subject=subj)
    return {"claims": [c.model_dump(mode="json") for c in claims]}


@app.post("/query")
def query_memory(req: QueryRequest) -> dict:
    if req.method not in ("hybrid", "semantic_only", "bm25_only"):
        raise HTTPException(status_code=400, detail="Unsupported retrieval method.")
    resp, hits, envelope = _engine.answer(
        question=req.question,
        method=req.method,
        top_k=req.top_k,
        subject=req.subject,
        as_of_valid_time=req.as_of_valid_time,
        as_of_recorded_time=req.as_of_recorded_time,
    )
    return {
        "response": resp.model_dump(mode="json"),
        "hits": [h.model_dump(mode="json") for h in hits],
        "envelope": envelope,
        "evidence_count": len(hits),
        "embedding_backend": _engine.retriever.embedding_backend,
    }


@app.delete("/memories/{memory_id}")
def delete_memory(memory_id: str, reason: str = "api_requested") -> dict:
    result = _engine.delete(memory_id, reason=reason)
    return result.model_dump(mode="json")


@app.post("/api/reset")
def api_reset() -> dict:
    report = _engine.ingest(DEFAULT_CONFIG.dataset_path, reset_store=True)
    return {
        "report": report.model_dump(mode="json"),
        "counts": _engine.store.get_counts(),
    }


@app.get("/api/benchmark")
def api_benchmark() -> dict:
    bench_file = DEFAULT_CONFIG.reports_dir / "benchmark_results.json"
    if not bench_file.exists():
        return {"exists": False}
    return {"exists": True, "data": json.loads(bench_file.read_text(encoding="utf-8"))}


@app.post("/api/benchmark/run")
def api_benchmark_run() -> dict:
    counts = _engine.store.get_counts()
    payload = run_benchmark(
        engine=_engine,
        eval_path=DEFAULT_CONFIG.evaluation_path,
        reports_dir=DEFAULT_CONFIG.reports_dir,
        dataset_count=counts["active_memories"] + counts["protected_memories"],
        active_count=counts["active_memories"],
        protected_count=counts["protected_memories"],
        k_values=DEFAULT_CONFIG.eval_k_values,
    )
    return {"exists": True, "data": payload}


@app.get("/api/adversarial-report")
def api_adversarial_report() -> dict:
    report_file = DEFAULT_CONFIG.reports_dir / "adversarial_test_report.md"
    if not report_file.exists():
        return {"exists": False, "content": ""}
    return {"exists": True, "content": report_file.read_text(encoding="utf-8")}
