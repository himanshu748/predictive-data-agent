from __future__ import annotations

import pandas as pd
import streamlit as st

from predictive_agent import PredictiveDataAgent, default_llm

st.set_page_config(page_title="Predictive Data Agent", layout="wide")
st.title("Predictive Data Agent")
st.caption("Ask a table a lookup question or a prediction question. Predictions are delegated to TabPFN-4.")

uploaded = st.file_uploader("CSV file", type="csv")
question = st.text_input("Question", placeholder="Which customers are most likely to churn?")
use_llm = st.checkbox("Use local Qwen router", value=True)

if uploaded and question and st.button("Answer"):
    frame = pd.read_csv(uploaded)
    with st.status("Inspecting data and routing question", expanded=True) as status:
        agent = PredictiveDataAgent(llm=default_llm() if use_llm else None)
        result = agent.ask(frame, question)
        status.update(label=f"Routed as {result.route}", state="complete")
    st.write(result.rationale)
    st.markdown(result.answer)
    with st.expander("Execution details"):
        st.json(result.details)
