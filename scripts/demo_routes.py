"""Route two Telco questions and evaluate the forecast locally."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from tabpfn import TabPFNClassifier

from predictive_agent.agent import PredictiveDataAgent

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = pd.read_csv(ROOT / "data/telco_churn.csv")
    agent = PredictiveDataAgent()
    lookup = "How many customers use Fiber optic internet service?"
    print(lookup)
    print(agent.ask(data, lookup).answer)
    question = "Which customers are likely to churn?"
    print(question)
    decision = agent._route(data, question)
    assert decision.route == "prediction" and decision.target == "Churn"
    print("Route:", decision.route, "| Target:", decision.target)
    labels = (data.pop("Churn") == "Yes").astype(int)
    data = data.drop(columns="customerID")
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    train, test, y_train, y_test = train_test_split(
        data, labels, train_size=800, test_size=500, stratify=labels, random_state=42
    )
    numeric = ["MonthlyCharges", "TotalCharges", "SeniorCitizen", "tenure"]
    encoder = ColumnTransformer(
        [
            ("numbers", SimpleImputer(strategy="median"), numeric),
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [name for name in data if name not in numeric],
            ),
        ]
    )
    model = TabPFNClassifier(device="cpu", N_ensemble_configurations=3, seed=42)
    model.fit(encoder.fit_transform(train), y_train.to_numpy())
    scores = model.predict_proba(encoder.transform(test))[:, 1].astype(float)
    correct = int(np.count_nonzero((scores >= 0.5) == y_test.to_numpy()))
    print(f"TabPFN v1 CPU | 800 train, 500 held out | {correct}/500 correct")
    for i in np.argsort(-scores)[:3]:
        print(f"CSV row {test.index[i]+2} | churn score {scores[i]:.3f}")
    print("Retrospective test. Scores are estimates, not outcomes.")


if __name__ == "__main__":
    main()
