"""
LLM Eval Pipeline — Streamlit Dashboard
Run: streamlit run dashboard.py
"""

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from eval_engine import run_eval, run_batch, summarize, EvalResult

# ── DB setup ──────────────────────────────────────────────────────────────────

DB_PATH = "eval_history.db"


def init_db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT,
            question TEXT,
            context TEXT,
            answer TEXT,
            faithfulness REAL,
            relevance REAL,
            faithfulness_reason TEXT,
            relevance_reason TEXT,
            latency_ms INTEGER,
            passed INTEGER,
            overall REAL
        )
    """)
    con.commit()
    return con


def save_result(con, result: EvalResult):
    con.execute(
        """INSERT INTO runs
           (ts, question, context, answer, faithfulness, relevance,
            faithfulness_reason, relevance_reason, latency_ms, passed, overall)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (
            datetime.now().isoformat(),
            result.question,
            result.context,
            result.answer,
            result.faithfulness,
            result.relevance,
            result.faithfulness_reason,
            result.relevance_reason,
            result.latency_ms,
            int(result.passed),
            result.overall,
        ),
    )
    con.commit()


def load_history(con) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM runs ORDER BY id DESC", con)


# ── Streamlit UI ──────────────────────────────────────────────────────────────

st.set_page_config(page_title="LLM Eval Pipeline", layout="wide")
con = init_db()

st.title("LLM Eval Pipeline")
st.caption("Faithfulness · Answer Relevance · Latency · Regression detection")

# ── Sidebar thresholds ────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Thresholds")
    faith_thresh = st.slider("Faithfulness ≥", 0.0, 1.0, 0.7, 0.05)
    rel_thresh = st.slider("Relevance ≥", 0.0, 1.0, 0.7, 0.05)
    lat_thresh = st.slider("Latency ≤ (ms)", 500, 10000, 4000, 500)

    st.divider()
    st.header("Preset test cases")
    presets = {
        "Medical Q&A (RAG)": {
            "context": "Metformin is a biguanide antidiabetic medication used as a first-line treatment for type 2 diabetes. It works by decreasing hepatic glucose production and increasing insulin sensitivity. Common side effects include nausea, diarrhea, and stomach upset. It should be avoided in patients with significant renal impairment (eGFR < 30).",
            "question": "What is Metformin used for and what are its side effects?",
        },
        "Hallucination probe": {
            "context": "Aspirin (acetylsalicylic acid) is an NSAID used for pain relief, fever reduction, and anti-inflammatory effects. At low doses it is used as an antiplatelet agent to prevent heart attacks and strokes.",
            "question": "Is Aspirin a good treatment for hypertension? What is the recommended dose for blood pressure?",
        },
        "Summarization": {
            "context": "The Paris Agreement, adopted in 2015, is a legally binding international treaty on climate change. Its goal is to limit global warming to well below 2°C, preferably 1.5°C, compared to pre-industrial levels. Countries submit nationally determined contributions (NDCs) outlining their climate action plans.",
            "question": "Summarize the key goals of the Paris Agreement.",
        },
    }
    selected_preset = st.selectbox("Load preset", ["—"] + list(presets.keys()))

# ── Single eval tab ───────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["Single eval", "Batch eval", "History"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        default_ctx = presets[selected_preset]["context"] if selected_preset != "—" else ""
        context = st.text_area("Context / retrieved chunk", value=default_ctx, height=180)
    with col2:
        default_q = presets[selected_preset]["question"] if selected_preset != "—" else ""
        question = st.text_area("User question", value=default_q, height=180)

    if st.button("▶ Run eval", type="primary"):
        if not context.strip() or not question.strip():
            st.warning("Enter both context and question.")
        else:
            with st.spinner("Generating answer and scoring..."):
                result = run_eval(
                    context, question,
                    faith_threshold=faith_thresh,
                    relevance_threshold=rel_thresh,
                    latency_threshold_ms=lat_thresh,
                )
                save_result(con, result)

            # Metrics row
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Faithfulness", f"{result.faithfulness:.2f}", delta=None)
            c2.metric("Relevance", f"{result.relevance:.2f}", delta=None)
            c3.metric("Latency", f"{result.latency_ms}ms")
            c4.metric("Overall", f"{result.overall:.2f}")

            status = "✅ PASS" if result.passed else "❌ FAIL"
            st.subheader(f"Result: {status}")

            # Regression check
            history_df = load_history(con)
            if len(history_df) >= 2:
                prev = history_df.iloc[1]
                faith_delta = result.faithfulness - prev["faithfulness"]
                rel_delta = result.relevance - prev["relevance"]
                if faith_delta < -0.1 or rel_delta < -0.1:
                    st.error(f"⚠️ Regression detected — Faithfulness: {faith_delta:+.2f} | Relevance: {rel_delta:+.2f}")
                else:
                    st.success("No regression vs previous run.")

            with st.expander("Generated answer"):
                st.write(result.answer)
            with st.expander("Score explanations"):
                st.write(f"**Faithfulness ({result.faithfulness:.2f}):** {result.faithfulness_reason}")
                st.write(f"**Relevance ({result.relevance:.2f}):** {result.relevance_reason}")

# ── Batch eval tab ────────────────────────────────────────────────────────────
with tab2:
    st.write("Upload a JSON file: `[{\"context\": \"...\", \"question\": \"...\"}]`")
    uploaded = st.file_uploader("Test cases JSON", type="json")

    if uploaded:
        test_cases = json.load(uploaded)
        st.write(f"Loaded {len(test_cases)} test cases.")

        if st.button("▶ Run batch", type="primary"):
            results = []
            progress = st.progress(0)
            for i, tc in enumerate(test_cases):
                r = run_eval(
                    tc["context"], tc["question"],
                    faith_threshold=faith_thresh,
                    relevance_threshold=rel_thresh,
                    latency_threshold_ms=lat_thresh,
                )
                save_result(con, r)
                results.append(r)
                progress.progress((i + 1) / len(test_cases))

            summary = summarize(results)
            st.subheader("Batch summary")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Pass rate", f"{summary['pass_rate']*100:.0f}%", f"{summary['passed']}/{summary['total']}")
            c2.metric("Avg faithfulness", f"{summary['avg_faithfulness']:.2f}")
            c3.metric("Avg relevance", f"{summary['avg_relevance']:.2f}")
            c4.metric("Avg latency", f"{summary['avg_latency_ms']}ms")

            df = pd.DataFrame([
                {
                    "question": r.question[:60],
                    "faithfulness": r.faithfulness,
                    "relevance": r.relevance,
                    "latency_ms": r.latency_ms,
                    "passed": "✅" if r.passed else "❌",
                }
                for r in results
            ])
            st.dataframe(df, use_container_width=True)

# ── History tab ───────────────────────────────────────────────────────────────
with tab3:
    history_df = load_history(con)
    if history_df.empty:
        st.info("No eval runs yet.")
    else:
        summary_cols = history_df[["ts", "question", "faithfulness", "relevance", "latency_ms", "overall", "passed"]].copy()
        summary_cols["passed"] = summary_cols["passed"].map({1: "✅", 0: "❌"})
        summary_cols["question"] = summary_cols["question"].str[:60]
        st.dataframe(summary_cols, use_container_width=True)

        st.subheader("Trend over runs")
        plot_df = history_df[["faithfulness", "relevance", "overall"]].iloc[::-1].reset_index(drop=True)
        plot_df.index = plot_df.index + 1
        st.line_chart(plot_df)

        if st.button("Clear history"):
            con.execute("DELETE FROM runs")
            con.commit()
            st.rerun()
