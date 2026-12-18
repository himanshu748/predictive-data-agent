import duckdb
import pandas as pd
import pytest

from predictive_agent.agent import PredictiveDataAgent, RouteDecision


def frame():
    return pd.DataFrame(
        {
            "customer_id": ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"],
            "plan": ["basic", "pro", "basic", "pro", "basic", "pro", "basic", "pro", "basic", "pro", "basic", "pro"],
            "usage": [10, 40, 12, 44, 9, 41, 11, 43, 8, 42, 13, 45],
            "churn": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        }
    )


def test_heuristic_prediction_route():
    agent = PredictiveDataAgent(llm=None)
    decision = agent._heuristic_route(frame(), "Which customers are most likely to churn next month?")
    assert decision.route == "prediction"
    assert decision.target == "churn"


def test_lookup_count_sql():
    agent = PredictiveDataAgent(llm=None)
    decision = RouteDecision(route="lookup", rationale="test")
    result = agent._lookup(frame(), "How many customers use the pro plan?", decision)
    assert result.details["rows"][0]["count"] == 6


def _lookup_sql(sql):
    agent = PredictiveDataAgent(llm=None)
    decision = RouteDecision(route="lookup", rationale="test", sql=sql)
    return agent._lookup(frame(), "lookup", decision)


def test_lookup_cannot_read_local_files(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("do not read")
    with pytest.raises(duckdb.PermissionException):
        _lookup_sql(f"SELECT content FROM read_text('{secret}')")


def test_lookup_rejects_multiple_statements():
    with pytest.raises(ValueError):
        _lookup_sql("SELECT * FROM data; SET enable_external_access = true")


def test_sandbox_configuration_is_locked():
    con = PredictiveDataAgent._sandboxed_connection(frame())
    assert con.execute("SELECT COUNT(*) FROM data").fetchone()[0] == 12
    with pytest.raises(duckdb.Error):
        con.execute("SET enable_external_access = true")
    with pytest.raises(duckdb.Error):
        con.execute("SET lock_configuration = false")


def test_lookup_rejects_non_select():
    with pytest.raises(ValueError):
        _lookup_sql("DELETE FROM data")


def test_regression_vs_classification_rule():
    many = pd.Series(range(30), dtype=float)
    few = pd.Series([0, 1] * 15)
    assert PredictiveDataAgent._task_for(many) == "regression"
    assert PredictiveDataAgent._task_for(few) == "classification"


def test_router_eval_scores_small_frame():
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_router.py"
    spec = importlib.util.spec_from_file_location("eval_router", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cases = [
        {"q": "Which customers are likely to churn?", "route": "prediction", "target": "churn"},
        {"q": "How many customers use the pro plan?", "route": "lookup", "truth": {"col": "plan", "eq": "pro"}},
        {"q": "What is the average usage?", "route": "lookup", "truth": {"mean": "usage"}},
    ]
    rows = mod.score(frame(), cases)
    assert all(r["route_ok"] for r in rows)
    assert rows[0]["target_ok"] and rows[1]["answer_ok"] and rows[2]["answer_ok"]


def test_partial_column_match_is_refused_not_guessed():
    data = pd.DataFrame({"MonthlyCharges": [1.0, 2.0], "TotalCharges": ["5", "7"]})
    assert PredictiveDataAgent._fallback_sql(data, "What is the average total charges?") is None
