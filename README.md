# Predictive Data Agent

Upload a CSV, ask a plain-language question, and the agent decides whether the answer is already in the table or has to be predicted. Lookup questions are executed as constrained DuckDB SQL; prediction questions are delegated to TabPFN-4.

The demo uses IBM's public Telco customer churn table.

**Video:** [Predictive Data Agent — TabPFN-4 demo](https://youtu.be/SezpXFR9vGg)

## Why this is different from a chatbot over CSV

The agent is deliberately split into two paths:

1. **Lookup** — questions such as “How many customers use Fiber optic internet service?” become one read-only `SELECT` over DuckDB. No model is asked to invent a number.
2. **Prediction** — questions such as “Which customers are most likely to churn?” select a target column, fit TabPFN-4 on labeled rows, score held-out or unlabeled rows, and report validation quality with the answer.

The router can run fully locally with a small Qwen GGUF model through `llama-cpp-python`. An OpenAI-compatible endpoint can be used instead, but it is not required. There is a deterministic fallback when the local model returns malformed JSON or no language model is configured.

## Architecture

```mermaid
flowchart LR
    Q[Question + CSV] --> R{Router<br/>local Qwen, OpenAI-compatible,<br/>or deterministic fallback}
    R -- lookup --> V[SQL guard<br/>one SELECT only]
    V --> D[(DuckDB sandbox<br/>table `data`, no file or network access)]
    D --> A[Answer + SQL shown]
    R -- prediction --> T[Pick target<br/>classification or regression]
    T --> C[Data checks<br/>missing, duplicates, IDs, imbalance]
    C --> P[TabPFN-4 fit on labeled rows<br/>random held-out validation]
    P --> S[Scores + metrics +<br/>permutation importance]
    S --> A2[Answer + validation shown]
```

## Demo results

On `data/telco_churn.csv` (7,043 rows, 21 columns):

```text
Question: Which customers are most likely to churn?
Route: prediction, target=Churn, task=classification
Validation: accuracy=0.796, ROC AUC=0.840
Top scored customers:
- 5178-LMXOP: 0.937
- 3551-HUAZH: 0.909
- 6513-EECDB: 0.903
```

```text
Question: How many customers use Fiber optic internet service?
Route: lookup
SQL: SELECT COUNT(*) AS count FROM data WHERE CAST("InternetService" AS VARCHAR) ILIKE '%Fiber optic%'
Answer: 3,096
```

The prediction path also reports small data-quality checks (missing cells, duplicates, identifier-like columns, target imbalance) and held-out permutation importance for up to five non-identifier columns.

## Quick start

```bash
uv sync
uv run python scripts/fetch_demo_data.py

export TABPFN_TOKEN=...   # Prior Labs API token
uv run python scripts/ask.py data/telco_churn.csv \
  'Which customers are most likely to churn?' --json

uv run python scripts/ask.py data/telco_churn.csv \
  'How many customers use Fiber optic internet service?' --json
```

Run the app:

```bash
uv run streamlit run app.py
```

Then upload `data/telco_churn.csv` and ask either question.

## Configuration

Environment variables:

- `TABPFN_TOKEN` — required for prediction questions.
- `HF_TOKEN` — optional; speeds up the first local Qwen download.
- `PREDICTIVE_AGENT_MODEL_DIR` — optional cache location for the local router model.
- `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` — optional OpenAI-compatible router. If unset, the agent downloads `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` from Hugging Face.

## Safety and failure behavior

- Lookup execution accepts only a single statement starting with `SELECT`; the dataframe is registered as the DuckDB table `data`.
- The DuckDB connection is opened with `enable_external_access=false` and its configuration locked, so a model-written `SELECT` cannot call `read_text`, `read_csv` or similar table functions on local files or URLs. Before this guard, a single `SELECT * FROM read_text('/some/path')` would have passed the statement check.
- The router must return an exact target column. If it cannot, a deterministic target guess is used and exposed in the execution details.
- Numeric targets with more than 20 distinct values are treated as regression; other targets are classification.
- If labeled rows are unavailable or too few, the agent raises an explicit error instead of fabricating predictions.
- Validation is a random held-out split in the demo. It is useful for a lightweight agent, but it is not a substitute for domain-specific temporal or grouped validation.

## Development

```bash
uv run pytest -q
uv run ruff check .
```

Project layout:

- `src/predictive_agent/agent.py` — routing, lookup execution, prediction, validation, data checks.
- `src/predictive_agent/llm.py` — local Qwen and OpenAI-compatible router clients.
- `app.py` — Streamlit UI.
- `scripts/ask.py` — CLI demo.
- `scripts/fetch_demo_data.py` — downloads the public Telco churn CSV.
