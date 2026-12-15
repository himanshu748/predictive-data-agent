import pandas as pd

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
