import numpy as np
import pandas as pd
import pytest

from predictive_agent import agent


def test_wilson_and_bin_boundaries():
    assert agent.accuracy_interval(397, 500) == pytest.approx((0.756374, 0.827143), abs=1e-6)
    check = agent.calibration_report([0, 0, 1, 1], [0, 0.2, 0.8, 1], 0.5)
    assert check["brier"] == pytest.approx(0.02)
    assert check["baseline_brier"] == 0.25
    assert [r["rows"] for r in check["bins"]] == [1, 1, 2]
    with pytest.raises(ValueError):
        agent.calibration_report([0], [float("nan")], 0.5)
    with pytest.raises(ValueError):
        agent.accuracy_interval(1, 0)


def test_exact_class_name():
    assert agent.PredictiveDataAgent._positive_index(["no churn", "churn"]) == 1
    assert agent.PredictiveDataAgent._positive_index(["1.0", "0.0"]) == 0


def test_held_out_only(monkeypatch):
    class Model:
        classes_ = ("Yes", "No")

        def __init__(self, **kwargs):
            pass

        def fit(self, x, y):
            pass

        def predict_proba(self, x):
            return np.tile([0.8, 0.2], (len(x), 1))

        def predict(self, x):
            return np.repeat("Yes", len(x))

    monkeypatch.setattr(agent, "TabPFNClassifier", Model)
    monkeypatch.setenv("TABPFN_TOKEN", "offline-test")
    monkeypatch.setattr(agent.tabpfn_client, "set_access_token", lambda _: None)
    table = pd.DataFrame({"usage": range(50), "churn": ["Yes", "No"] * 25})
    decision = agent.RouteDecision(route="prediction", target="churn", task="classification")
    model = agent.PredictiveDataAgent()
    report = model._predict(table, "predict churn", decision).details
    assert report["diagnostics"]["calibration"]["brier"] == pytest.approx(0.34)
    assert report["diagnostics"]["accuracy_95"] == agent.accuracy_interval(5, 10)
    table.loc[0, "churn"] = None
    future = model._predict(table, "predict churn", decision).details
    assert future["diagnostics"] == {} and not future["metrics"]
