from __future__ import annotations

import io
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from predictive_agent import PredictiveDataAgent, default_llm

st.set_page_config(page_title="Predictive Data Agent", layout="wide")
st.title("Predictive Data Agent")
st.caption("Look up a recorded fact or predict an unknown outcome. Review the route before running it.")
demo = Path(__file__).parent / "data" / "telco_churn.csv"
uploaded = st.file_uploader("CSV file", type="csv")
if uploaded is not None:
    raw = uploaded.getvalue()
elif demo.exists() and st.checkbox("Use the IBM Telco example", value=True):
    raw = demo.read_bytes()
else:
    st.info("Upload a CSV or run python scripts/fetch_demo_data.py to enable the example.")
    st.stop()
try:
    frame = pd.read_csv(io.BytesIO(raw))
except (ValueError, UnicodeError):
    st.error("Choose a readable UTF-8 CSV with column headers.")
    st.stop()
st.caption(f"{len(frame):,} rows · {frame.shape[1]} columns")
with st.expander("Preview the table"):
    st.dataframe(frame.head(10))
choice = st.selectbox("Start with an example", ["How many customers use Fiber optic internet service?",
    "Which customers are most likely to churn?", "What is the average total charges?", "Custom question"])
question = st.text_input("Question", value="" if choice=="Custom question" else choice)
remote = bool(os.getenv("AGENT_MODEL_URL") and os.getenv("AGENT_MODEL"))
use_llm = st.checkbox("Use configured remote planner" if remote else "Use local Qwen", value=False)
if remote and use_llm:
    st.warning("The configured planner receives the question, column names and sample values.")
if not question.strip():
    st.stop()
if use_llm and not st.checkbox("Prepare the language model route"):
    st.stop()
agent = PredictiveDataAgent(llm=default_llm() if use_llm else None)
if use_llm and agent.llm is None:
    st.warning("The language model is unavailable. Using the rules-based router.")
# Keep the reviewed decision stable across widget reruns.
context = (raw,question,use_llm,remote)
if st.session_state.get("context") != context:
    st.session_state.decision = agent._route(frame,question)
    st.session_state.context = context
decision = st.session_state.decision.model_copy()
st.subheader(decision.route.capitalize())
st.write(decision.rationale)
if decision.route == "prediction":
    columns = list(frame.columns)
    target = st.selectbox("Confirm prediction target",columns,
        index=columns.index(decision.target) if decision.target in columns else None)
    if target is None:
        st.stop()
    decision.target = target
    decision.task = st.selectbox("Task",["classification","regression"],
        index=int(agent._task_for(frame[target])=="regression"))
    st.warning("Running prediction sends table data to the TabPFN API and can consume credits.")
    if not os.getenv("TABPFN_TOKEN"):
        st.info("Set TABPFN_TOKEN to enable prediction. Local lookups still work.")
        st.stop()
elif decision.sql:
    st.code(decision.sql, language="sql")
else:
    st.info("Try one count or average and use the column name as it appears in the CSV.")
    st.stop()
if st.button("Run reviewed "+decision.route, type="primary"):
    try:
        with st.spinner("Running the reviewed plan"):
            if decision.route == "prediction":
                result = agent._predict(frame, question, decision)
            else:
                result = agent._lookup(frame, question, decision)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    st.markdown(result.answer)
    if result.details.get("top"):
        st.dataframe(pd.DataFrame(result.details["top"]))
        st.caption("Scores apply to "+result.details["scored_on"])
    calibration = result.details.get("diagnostics", {}).get("calibration")
    if calibration:
        st.subheader("How well did scores match outcomes?")
        st.caption("Each row groups held-out scores. Small groups can give unstable rates.")
        st.dataframe(pd.DataFrame(calibration["bins"]))
    with st.expander("Execution details"):
        st.json(result.details)
