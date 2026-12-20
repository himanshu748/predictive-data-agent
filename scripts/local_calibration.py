"""Check binary probability reliability on a local CPU without sending rows to a service."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from tabpfn import TabPFNClassifier

from predictive_agent.agent import accuracy_interval, calibration_report

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = pd.read_csv(ROOT / "data/telco_churn.csv")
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
    report = {
        "model": "TabPFN v1 CPU",
        "train": len(train),
        "validation": len(test),
        "accuracy": correct / len(test),
        "accuracy_95": accuracy_interval(correct, len(test)),
        "calibration": calibration_report(y_test, scores, float(y_train.mean())),
    }
    out = ROOT / "results/local_calibration.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
