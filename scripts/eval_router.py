"""Score the agent's deterministic router on labeled questions. No LLM, no TabPFN calls.

For every question this checks the route (lookup vs prediction), the prediction
target, and, for lookups, whether the executed SQL answer matches a pandas ground
truth. It measures the fallback path the agent uses when no language model is
configured or the model returns malformed JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from predictive_agent.agent import PredictiveDataAgent

ROOT = Path(__file__).resolve().parents[1]


def truth_value(frame: pd.DataFrame, spec: dict[str, Any]) -> float:
    if spec.get("all"):
        return float(len(frame))
    if "mean" in spec:
        return float(pd.to_numeric(frame[spec["mean"]], errors="coerce").mean())
    return float((frame[spec["col"]].astype(str) == spec["eq"]).sum())


def score(frame: pd.DataFrame, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    agent = PredictiveDataAgent(llm=None)
    rows = []
    for case in cases:
        decision = agent._heuristic_route(frame, case["q"])
        row: dict[str, Any] = {
            "question": case["q"],
            "expected_route": case["route"],
            "route": decision.route,
            "route_ok": decision.route == case["route"],
        }
        if case["route"] == "prediction":
            row["expected_target"] = case["target"]
            row["target"] = decision.target
            row["target_ok"] = decision.target == case["target"]
        else:
            expected = truth_value(frame, case["truth"])
            row["expected_answer"] = expected
            answer = None
            if decision.route == "lookup":
                try:
                    result = agent._lookup(frame, case["q"], decision)
                    first = result.details["rows"][0]
                    answer = float(next(iter(first.values())))
                    row["sql"] = result.details["sql"]
                except Exception as exc:  # noqa: BLE001 - failures are part of the score
                    row["error"] = repr(exc)
            row["answer"] = answer
            row["answer_ok"] = answer is not None and abs(answer - expected) < 1e-6
        rows.append(row)
    return rows


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pred = [r for r in rows if r["expected_route"] == "prediction"]
    look = [r for r in rows if r["expected_route"] == "lookup"]
    return {
        "questions": len(rows),
        "route_correct": sum(r["route_ok"] for r in rows),
        "prediction_target_correct": sum(r.get("target_ok", False) for r in pred),
        "prediction_questions": len(pred),
        "lookup_answer_correct": sum(r.get("answer_ok", False) for r in look),
        "lookup_questions": len(look),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "telco_churn.csv"))
    parser.add_argument("--cases", default=str(ROOT / "eval" / "router_cases.json"))
    parser.add_argument("--out", default=str(ROOT / "results" / "router_eval.json"))
    args = parser.parse_args()
    frame = pd.read_csv(args.data)
    rows = score(frame, json.loads(Path(args.cases).read_text()))
    report = {"router": "deterministic fallback (llm=None)", "summary": summary(rows), "cases": rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
    for r in rows:
        ok = r["route_ok"] and r.get("target_ok", True) and r.get("answer_ok", True)
        print(("PASS " if ok else "FAIL ") + r["question"])


if __name__ == "__main__":
    main()
