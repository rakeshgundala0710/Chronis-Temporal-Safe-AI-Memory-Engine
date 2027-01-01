from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

API_BASE = os.environ.get("CHRONIS_API_URL", "http://127.0.0.1:8001").rstrip("/")

st.set_page_config(
    page_title="Chronis Memory Engine",
    layout="wide",
)


def api_request(
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    url = API_BASE + path
    data = None
    headers: Dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


try:
    status_data = api_request("GET", "/api/status")
except Exception as exc:
    st.title("Chronis Temporal-Safe AI Memory Engine")
    st.error(f"Cannot reach FastAPI backend at {API_BASE}: {exc}")
    st.code("python main.py serve --host 127.0.0.1 --port 8001")
    st.stop()

st.title("Chronis Temporal-Safe AI Memory Engine")
st.caption(
    f"Connected to FastAPI backend: `{API_BASE}` | "
    f"Embedding backend: `{status_data['embedding_backend']}` | "
    f"RRF k={status_data['rrf_k']} | "
    f"BM25 k1={status_data['bm25_k1']}, b={status_data['bm25_b']}"
)

counts = status_data["counts"]
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Active Memories", counts["active_memories"])
m2.metric("Protected / Quarantined", counts["protected_memories"])
m3.metric("Tombstones", counts["deletion_tombstones"])
m4.metric("Temporal Claims", counts["temporal_claims"])
m5.metric("Cached Summaries", counts["summary_cache"])

tab_ask, tab_claims, tab_delete, tab_bench, tab_reports = st.tabs(
    ["Query & Time Travel", "Bi-Temporal Claims", "Privacy & Deletion", "Benchmark", "Adversarial Report"]
)

with tab_ask:
    presets = [
        "Custom question...",
        "What morning drink did the user prefer in March 2026?",
        "What is the user's latest supported morning drink preference?",
        "Did drinking chamomile tea in February permanently replace the user's black tea preference?",
        "Where does the user currently live and what note-taking app do they use?",
        "What drink does Meera prefer in the morning?",
        "What is the user's primary work laptop?",
        "Why did the user quit running in April 2026?",
        "Does the user enjoy waking up at 4 AM for production outages?",
        "What caused incident ticket CHRONIS-409?",
        "What is the user's storage locker padlock code?",
        "What is the user's passport number?",
    ]
    chosen = st.selectbox("Sample assignment scenarios", presets)
    default_q = "" if chosen == "Custom question..." else chosen
    question = st.text_input("Question", value=default_q)

    c1, c2, c3, c4 = st.columns(4)
    method = c1.selectbox("Retrieval Method", ["hybrid", "semantic_only", "bm25_only"])
    top_k = c2.slider("Top K", min_value=1, max_value=10, value=5)
    subject_opt = c3.selectbox("Subject Filter", ["auto", "user", "meera", "ravi", "alex"])
    as_of_valid = c4.text_input("As-Of Valid Time (optional ISO)", value="")
    as_of_recorded = st.text_input("As-Of Recorded Time (optional ISO)", value="")

    if st.button("Run Query") and question.strip():
        body = {
            "question": question.strip(),
            "method": method,
            "top_k": top_k,
            "subject": None if subject_opt == "auto" else subject_opt,
            "as_of_valid_time": as_of_valid.strip() or None,
            "as_of_recorded_time": as_of_recorded.strip() or None,
        }
        result = api_request("POST", "/query", payload=body)
        resp = result["response"]
        hits = result.get("hits", [])
        envelope = result.get("envelope", {})

        st.subheader("Validated Structured JSON Output")
        status_val = resp["status"]
        if status_val == "supported":
            st.success(f"Status: {status_val} | Confidence: {resp['confidence']}")
        elif status_val == "contradiction":
            st.warning(f"Status: {status_val} | Confidence: {resp['confidence']}")
        elif status_val == "uncertain":
            st.info(f"Status: {status_val} | Confidence: {resp['confidence']}")
        else:
            st.error(f"Status: {status_val} | Confidence: {resp['confidence']}")
        st.json(resp)

        st.subheader("Authorized Retrieved Evidence")
        if hits:
            hit_rows = [
                {
                    "rank": h["final_rank"],
                    "id": h["id"],
                    "timestamp": h["timestamp"],
                    "speaker": h["speaker"],
                    "subject": h["subject"],
                    "bm25": h["bm25_score"],
                    "semantic": h["semantic_score"],
                    "rrf": h["rrf_score"],
                    "injection": bool(h.get("flags", {}).get("prompt_injection_detected")),
                    "sarcastic": bool(h.get("flags", {}).get("is_sarcastic")),
                    "hypothetical": bool(h.get("flags", {}).get("is_hypothetical")),
                    "text": h["text"],
                }
                for h in hits
            ]
            st.dataframe(pd.DataFrame(hit_rows))
        else:
            st.write("No authorized evidence matched.")

        with st.expander("Prompt Isolation Envelope (Trusted vs Untrusted)"):
            st.json(envelope)

with tab_claims:
    subj_filter = st.selectbox("Filter Claims by Subject", ["all", "user", "meera", "ravi", "alex"])
    qs = urllib.parse.urlencode({"subject": subj_filter})
    claims = api_request("GET", f"/api/claims?{qs}").get("claims", [])
    claim_rows = [
        {
            "claim_id": c["claim_id"],
            "subject": c["subject"],
            "predicate": c["predicate"],
            "value": c["value"],
            "speaker": c["speaker"],
            "relationship": c["relationship_type"],
            "valid_from": c["valid_from"],
            "valid_to": c["valid_to"] if c["valid_to"] else "open",
            "recorded_at": c["recorded_at"],
            "evidence_ids": ",".join(c["evidence_ids"]),
            "confidence": c["confidence"],
            "active": c["is_active"],
        }
        for c in claims
    ]
    st.dataframe(pd.DataFrame(claim_rows))

with tab_delete:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Dynamic Tombstone Deletion")
        del_id = st.text_input("Memory ID to delete (e.g. M044)", value="M044")
        del_reason = st.text_input("Reason", value="demo_erasure")
        if st.button("Delete Memory"):
            qs = urllib.parse.urlencode({"reason": del_reason.strip() or "user_requested"})
            res = api_request("DELETE", f"/memories/{urllib.parse.quote(del_id.strip())}?{qs}")
            st.json(res)

    with col_b:
        st.subheader("Reset Dataset")
        st.write("Re-ingest `data/dataset.jsonl` through the shared backend.")
        if st.button("Reset & Re-Ingest"):
            res = api_request("POST", "/api/reset")
            st.json(res["report"])

    st.subheader("Deletion Audit Log (Content-Free)")
    audit = status_data.get("deletion_audit_log", [])
    if audit:
        st.dataframe(pd.DataFrame(audit))
    else:
        st.write("No dynamic deletion events recorded yet.")

with tab_bench:
    st.subheader("Baseline vs Hybrid RRF Benchmark")
    if st.button("Re-Run Evaluation Benchmark"):
        api_request("POST", "/api/benchmark/run")
        st.success("Benchmark completed and reports updated.")

    bench_payload = api_request("GET", "/api/benchmark")
    if bench_payload.get("exists"):
        data = bench_payload["data"]
        rows = []
        for m_key in ("semantic_only", "bm25_only", "hybrid"):
            m = data["results"][m_key]["metrics"]
            rows.append(
                {
                    "method": m_key,
                    "Recall@3": m["recall@3"],
                    "Recall@5": m["recall@5"],
                    "MRR": m["mrr"],
                    "Abstention Acc": m["abstention_accuracy"],
                    "Status Acc": m["overall_status_accuracy"],
                    "Leakage Rate": m["leakage_rate"],
                }
            )
        st.table(pd.DataFrame(rows))
        st.caption(f"Backend: `{data['embedding_backend']}` | Questions: {data['evaluation_question_count']}")
    else:
        st.write("No benchmark results yet. Click Re-Run Evaluation Benchmark.")

with tab_reports:
    adv_payload = api_request("GET", "/api/adversarial-report")
    if adv_payload.get("exists"):
        st.markdown(adv_payload["content"])
    else:
        st.write("Adversarial report not found.")
