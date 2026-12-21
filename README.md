# Predictive Data Agent

**[Trace the lookup and prediction paths](https://himanshu748.github.io/tabpfn-workshop/agent/#lab)** · Interactive replay using recorded results. No API key required.

[![CI](https://github.com/himanshu748/predictive-data-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/himanshu748/predictive-data-agent/actions/workflows/ci.yml)

Advent of TabPFN-4, Door 10 (Best Predictive Agent).

Upload a CSV, ask a plain-language question, and the agent decides whether the answer is already in the table or has to be predicted. Lookup questions are executed as constrained DuckDB SQL; prediction questions are delegated to TabPFN-4.

The demo uses IBM's public Telco customer churn table.

**[Watch both routes in 24 seconds](https://himanshu748.github.io/tabpfn-workshop/agent/routes.mp4)** · [Recorded output](demo_run.txt) · [Earlier TabPFN-4 demo](https://youtu.be/SezpXFR9vGg)

### Reproduce the local demonstration

The agent’s fallback router sends the fiber question to DuckDB, which counts **3,096** customers. It selects Churn for the second question. The companion script then fits CPU TabPFN v1 on 800 rows and gets **397 of 500** held-out labels correct (79.4%). Row numbers refer to the original CSV including its header. This retrospective check uses the local calibration pipeline. The hosted application uses v4.

In an isolated Python 3.12 environment run

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 scikit-learn==1.6.1 pandas requests duckdb pydantic
python -m pip install --no-deps tabpfn==0.1.11
python checkpoint.py
python scripts/fetch_demo_data.py
OMP_NUM_THREADS=3 PYTHONPATH=src python scripts/demo_routes.py
```

The checkpoint helper checks the official v1 weights by SHA-256. The code license does not change the model or dataset terms.

## Try a decision before spending credits

Fetch the demo CSV and launch Streamlit using the quick start below. Choose the IBM example and try **How many customers use Fiber optic internet service?** The app previews the SQL. Run the lookup to see 3,096 customers. Switch to **Which customers are most likely to churn?** to review the target and task before any prediction request. Prediction requires TabPFN access. Lookup and rules-based routing work without a key.

The app starts in rules mode. Enable the language model for Qwen or a configured endpoint. Remote routing shares the question, schema and example values. The results distinguish random validation rows from unlabelled customers. A high model score alone does not measure reliability.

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

## How trustworthy are the scores?

For classification on a labelled table, the agent reports a 95% Wilson interval for aggregate holdout accuracy. For a binary target it also compares Brier score with a constant prediction equal to training prevalence. Expand the calibration table to see how often outcomes occurred at each score level. Rows without labels get predictions only. A random split assumes exchangeable examples and the interval assumes independent outcomes. Use grouped or temporal validation for related customers or future periods.

### Separate CPU check on IBM Telco

[Recorded results](results/local_calibration.json) · [Reproduction script](scripts/local_calibration.py)

On a stratified random split with 800 training examples and 500 test examples, local TabPFN v1 classified 397 of 500 correctly at a 0.5 threshold. The Wilson interval was 75.6% to 82.7%. Brier score was 0.1399 versus 0.1952 for the training prevalence. These are separate from the TabPFN-4 video measurements.

| Predicted churn | Customers | Average score | Observed churn |
|---|---:|---:|---:|
| 0–20% | 267 | 5.3% | 8.6% |
| 20–40% | 86 | 29.6% | 25.6% |
| 40–60% | 67 | 50.8% | 49.3% |
| 60–80% | 54 | 69.1% | 63.0% |
| 80–100% | 26 | 84.8% | 80.8% |

The highest band contained just 26 customers. Its score is a useful ranking signal, but the observed frequency is too imprecise to promise any one customer's outcome.

Run this optional check in a separate Python 3.12 environment on Linux. It downloads public data and legacy weights on first use. It makes no paid predictions.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
python -m pip install scikit-learn==1.6.1 pandas requests duckdb pydantic tabpfn-client==0.11.6
python -m pip install --no-deps tabpfn==0.1.11
python scripts/fetch_demo_data.py
OMP_NUM_THREADS=3 PYTHONPATH=src python scripts/local_calibration.py
```

## Current router checks

The deterministic fallback now handles numeric text with blank cells, binary flags, service cancellation paraphrases and short acronyms such as TV. It refuses some ambiguous filters instead of returning the total row count. Review the SQL for unsupported or compound requests.

| Question set | Earlier result | Current regression result |
|---|---:|---:|
| [Development](results/after_dev.json) | 18/18 | 18/18 |
| [Original holdout](results/after_regression.json) | 8/12 | 12/12 |
| [Additional questions](results/transfer_regression.json) | [12/16 on first run](results/transfer_eval.json) | 16/16 |

All three sets informed implementation. The 46 passes measure regression coverage on the same IBM table. They do not estimate accuracy on unseen questions or measure the LLM. A prediction case checks the route and target. A lookup additionally executes DuckDB and compares the answer to a pandas reference.

```sh
uv run python scripts/eval_router.py --cases eval/router_transfer.json --out results/transfer_regression.json
```

## Original router evaluation

An agent is only as good as its decision about *whether* to predict. `scripts/eval_router.py` scores that decision on labeled questions over the Telco table: the route (lookup vs prediction), the prediction target, and, for lookups, whether the executed SQL answer equals a pandas ground truth. It makes no LLM or TabPFN calls, so it measures the deterministic fallback router, the path used when no language model is configured or the model returns malformed JSON.

| question set | route | prediction target | lookup answer | fully correct |
|---|---:|---:|---:|---:|
| 18 development questions, original router | 18/18 | 5/7 | 8/11 | 13/18 |
| 18 development questions, improved router | 18/18 | 7/7 | 11/11 | 18/18 |
| 12 held-out questions, improved router | 12/12 | 3/4 | 5/8 | **8/12** |

The improvements (CamelCase-aware column matching that never picks an ID column as a target, Yes/No counts such as "how many customers churned", and `AVG` lookups) were written against the development set, so its 18/18 is an in-sample score. The 12 held-out questions were written after those changes and scored once; **8/12 was the original score**. The original misses were: a paraphrase with no column word ("stop using the service" picked `PhoneService` instead of `Churn`), a numeric column stored as text (`TotalCharges`), a 0/1 column (`SeniorCitizen`) and a lookup phrased as "show the number of".

One held-out miss originally returned the average of `MonthlyCharges` for "average total charges", a confident wrong number. At that stage, aggregates required every word of the column name to appear in the question and otherwise refused. The current version parses numeric text when all nonblank cells are numeric. That change did not alter the held-out score.

```bash
uv run python scripts/fetch_demo_data.py
uv run python scripts/eval_router.py                                   # development set
uv run python scripts/eval_router.py --cases eval/router_cases_heldout.json \
  --out results/router_eval_heldout.json                              # held-out set
```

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

Choose the bundled example after downloading the CSV, or upload another table.

## Configuration

Environment variables:

- `TABPFN_TOKEN` — required for prediction questions.
- `HF_TOKEN` — optional; speeds up the first local Qwen download.
- `PREDICTIVE_AGENT_MODEL_DIR` — optional cache location for the local router model.
- `AGENT_MODEL_URL`, `AGENT_MODEL_API_KEY`, `AGENT_MODEL` — optional OpenAI-compatible router. When enabled without a remote URL and model, the router uses `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` from Hugging Face.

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
