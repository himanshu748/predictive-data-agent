from __future__ import annotations

import argparse
import json

import pandas as pd

from predictive_agent import PredictiveDataAgent, default_llm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("question")
    parser.add_argument("--no-llm", action="store_true", help="use the deterministic fallback router")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    frame = pd.read_csv(args.csv)
    agent = PredictiveDataAgent(llm=None if args.no_llm else default_llm())
    result = agent.ask(frame, args.question)
    if args.json:
        print(json.dumps({"route": result.route, "answer": result.answer, "rationale": result.rationale, "details": result.details}, indent=2))
    else:
        print(f"[{result.route}] {result.rationale}\n\n{result.answer}")


if __name__ == "__main__":
    main()
