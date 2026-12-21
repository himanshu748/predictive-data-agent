from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .llm import ChatLLM, extract_json

try:
    import tabpfn_client
    from tabpfn_client import TabPFNClassifier, TabPFNRegressor
except ModuleNotFoundError as exc:
    if exc.name != "tabpfn_client":
        raise
    tabpfn_client = None

PREDICTION_WORDS = re.compile(
    r"\b(predict|prediction|forecast|likely|likelihood|probability|risk|will|won't|"
    r"next|future|before|expected|estimate)\b",
    re.IGNORECASE,
)
LOOKUP_WORDS = re.compile(r"\b(how many|number of|count|total|average|mean|show|list|what was|what is)\b", re.IGNORECASE)
ID_WORDS = ("id", "name", "customer", "user", "account", "entity")


class RouteDecision(BaseModel):
    route: str = Field(pattern="^(prediction|lookup)$")
    target: str | None = None
    task: str | None = Field(default=None, pattern="^(classification|regression)$")
    rationale: str = ""
    sql: str | None = None


@dataclass
class AgentResult:
    route: str
    answer: str
    rationale: str
    details: dict[str, Any]


def accuracy_interval(correct: int, total: int) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval for independent correctness indicators."""
    if total <= 0 or not 0 <= correct <= total:
        raise ValueError("Expected a nonempty test set and a valid correct count")
    z = 1.959963984540054
    rate = correct / total
    scale = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / scale
    radius = z * ((rate * (1 - rate) + z**2 / (4 * total)) / total) ** 0.5 / scale
    return max(0.0, center - radius), min(1.0, center + radius)


def calibration_report(truth, scores, prior: float) -> dict[str, Any]:
    """Compare binary probabilities to a constant learned from training labels."""
    y = np.asarray(truth, dtype=float)
    p = np.asarray(scores, dtype=float)
    if (p.ndim != 1 or y.shape != p.shape or not p.size or not 0 <= prior <= 1
            or not np.isin(y, [0, 1]).all() or not ((p >= 0) & (p <= 1)).all()):
        raise ValueError("Expected aligned binary labels and finite probabilities")
    bins = []
    groups = np.minimum((p * 5).astype(int), 4)
    for i in range(5):
        mask = groups == i
        if mask.any():
            bins.append({
                "range": f"{20*i}–{20*(i+1)}%",
                "rows": int(mask.sum()),
                "mean_prediction": float(p[mask].mean()),
                "observed_rate": float(y[mask].mean()),
            })
    return {"brier": float(np.mean((p-y)**2)),
            "baseline_brier": float(np.mean((prior-y)**2)), "bins": bins}


class PredictiveDataAgent:
    def __init__(self, llm: ChatLLM | None = None, max_train_rows: int = 5_000, max_predict_rows: int = 1_000) -> None:
        self.llm = llm
        self.max_train_rows = max_train_rows
        self.max_predict_rows = max_predict_rows

    def ask(self, frame: pd.DataFrame, question: str) -> AgentResult:
        decision = self._route(frame, question)
        if decision.route == "lookup":
            return self._lookup(frame, question, decision)
        return self._predict(frame, question, decision)

    def _route(self, frame: pd.DataFrame, question: str) -> RouteDecision:
        schema = self._schema_text(frame)
        if self.llm is not None:
            system = (
                "You are a careful tabular-data agent. Return only compact JSON. "
                "Route to prediction only when the user asks for an unknown future/probabilistic outcome "
                "learned from rows. Route to lookup when SQL can answer from existing rows."
            )
            user = (
                f"Question: {question}\n\nDataset schema and small candidate values:\n{schema}\n\n"
                "Return JSON with keys route ('prediction' or 'lookup'), target (exact column name or null), "
                "task ('classification', 'regression', or null), rationale (one sentence), and sql "
                "(one safe SELECT over table named data when route is lookup, otherwise null)."
            )
            try:
                decision = RouteDecision.model_validate(extract_json(self.llm.complete(system, user)))
                clear_lookup = bool(LOOKUP_WORDS.search(question)) and not bool(PREDICTION_WORDS.search(question))
                if clear_lookup:
                    decision.route = "lookup"
                if decision.route == "prediction" and decision.target not in frame.columns:
                    decision.target = self._guess_target(frame, question)
                if decision.route == "lookup" and not decision.sql:
                    decision.sql = self._fallback_sql(frame, question)
                return decision
            except (ValidationError, ValueError, json.JSONDecodeError):
                pass
        return self._heuristic_route(frame, question)

    def _heuristic_route(self, frame: pd.DataFrame, question: str) -> RouteDecision:
        prediction = bool(PREDICTION_WORDS.search(question))
        lookup = bool(LOOKUP_WORDS.search(question))
        route = "prediction" if prediction or not lookup else "lookup"
        target = self._guess_target(frame, question) if route == "prediction" else None
        task = self._task_for(frame[target]) if target else None
        return RouteDecision(
            route=route,
            target=target,
            task=task,
            rationale="question asks for a probabilistic/future outcome" if route == "prediction" else "question can be answered from stored rows",
            sql=self._fallback_sql(frame, question) if route == "lookup" else None,
        )

    @staticmethod
    def _schema_text(frame: pd.DataFrame) -> str:
        lines = []
        for col in frame.columns:
            s = frame[col]
            examples = ", ".join(map(str, s.dropna().unique()[:4]))
            lines.append(f"{col}: dtype={s.dtype}, unique={s.nunique(dropna=True)}, examples=[{examples}]")
        return "\n".join(lines[:80])

    @staticmethod
    def _task_for(y: pd.Series) -> str:
        if pd.api.types.is_numeric_dtype(y) and y.nunique(dropna=True) > 20:
            return "regression"
        return "classification"

    @staticmethod
    def _column_words(col: Any) -> list[str]:
        """Words in a column name: splits snake_case and CamelCase, drops a plural 's'."""
        text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(col))
        words = re.sub(r"[^a-z0-9]+", " ", text.lower()).split()
        return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if len(w) >= 2]

    @staticmethod
    def _is_identifier(series: pd.Series) -> bool:
        return (
            not pd.api.types.is_numeric_dtype(series)
            and series.nunique(dropna=True) >= 0.95 * max(1, len(series))
        )

    @classmethod
    def _guess_target(cls, frame: pd.DataFrame, question: str) -> str | None:
        q = re.sub(r"[^a-z0-9]+", " ", question.lower())
        if re.search(r"\b(stop using|leave|leaving|cancel(?:ling|ing)?|discontinue)\b",q):
            churn = next((c for c in frame if str(c).lower() == "churn"), None)
            if churn is not None:
                return churn
        best = None
        best_score = 0
        for col in frame.columns:
            if cls._is_identifier(frame[col]):
                continue  # an ID column is never a sensible prediction target
            score = 10 * sum(1 for w in cls._column_words(col) if w in q)
            if str(col).lower() in {"churn", "target", "label", "outcome", "class", "y"}:
                score += 3  # conventional target names win only when nothing else matches
            if score > best_score:
                best, best_score = col, score
        if best is not None:
            return best
        candidates = [c for c in frame.columns if frame[c].nunique(dropna=True) <= 10]
        return candidates[-1] if candidates else str(frame.columns[-1])

    @classmethod
    def _mentioned_column(cls, frame: pd.DataFrame, question: str, numeric: bool) -> str | None:
        """Column whose name words appear in the question, preferring the most matched words."""
        q = re.sub(r"[^a-z0-9]+", " ", question.lower())
        best = None
        for col in frame.columns:
            if pd.api.types.is_numeric_dtype(frame[col]) != numeric or cls._is_identifier(frame[col]):
                continue
            words = cls._column_words(col)
            hits = sum(1 for w in words if w in q)
            if words and hits and (best is None or (hits, -len(words)) > best[0]):
                best = ((hits, -len(words)), col)
        return best[1] if best else None

    @staticmethod
    def _quote(col: Any) -> str:
        return '"' + str(col).replace('"', '""') + '"'

    @classmethod
    def _fallback_sql(cls, frame: pd.DataFrame, question: str) -> str | None:
        q = question.lower()
        if re.search(r"\b(average|mean)\b", q):
            # Match full column names. An ambiguous or partially numeric field needs clarification.
            words = set(cls._column_words(q))
            matches = [c for c in frame if not re.search(r"(?i)(?:id|identifier)$",str(c)) and cls._column_words(c)
                       and set(cls._column_words(c)) <= words]
            if len(matches) != 1 or re.search(r"\b(for|among|where|with|by|excluding)\b",q):
                return None
            col = matches[0]
            values = frame[col].dropna().astype(str).str.strip()
            values = values[values != ""]
            parsed = pd.to_numeric(values,errors="coerce")
            if values.empty or not np.isfinite(parsed).all():
                return None
            expr = cls._quote(col)
            if not pd.api.types.is_numeric_dtype(frame[col]):
                expr = f"CAST(NULLIF(TRIM({expr}), '') AS DOUBLE)"
            return f"SELECT AVG({expr}) AS average FROM data"
        if re.search(r"\b(how many|count|number of)\b", q):
            if re.search(r"\b(and|or|except|excluding)\b",q):
                return None
            for col in frame:
                words = cls._column_words(col)
                if not words or not set(words) <= set(cls._column_words(q)):
                    continue
                values = set(frame[col].dropna().astype(str).str.lower().unique())
                negative = bool(re.search(r"\b(no|not|without|non)\b",q))
                if values and values <= {"0","1","true","false","yes","no"}:
                    choices = "'0','false','no'" if negative else "'1','true','yes'"
                    return f"SELECT COUNT(*) AS count FROM data WHERE LOWER(CAST({cls._quote(col)} AS VARCHAR)) IN ({choices})"
                if not negative and "yes" in values and all(
                    v in {"yes","no"} or v.startswith("no ") for v in values
                ):
                    return f"SELECT COUNT(*) AS count FROM data WHERE LOWER(CAST({cls._quote(col)} AS VARCHAR)) = 'yes'"
                if negative and "no" in values:
                    return f"SELECT COUNT(*) AS count FROM data WHERE LOWER(CAST({cls._quote(col)} AS VARCHAR)) = 'no'"
            best = None
            for col in frame.columns:
                if not (pd.api.types.is_object_dtype(frame[col]) or pd.api.types.is_string_dtype(frame[col])):
                    continue
                for value in frame[col].dropna().astype(str).unique():
                    if len(value) >= 3 and re.search(r"(?<!\w)" + re.escape(value.lower()) + r"(?!\w)", q):
                        score = len(value)
                        if best is None or score > best[0]:
                            best = (score, col, value)
            if best:
                _, col, value = best
                escaped = value.replace("'", "''")
                return f"SELECT COUNT(*) AS count FROM data WHERE CAST({cls._quote(col)} AS VARCHAR) = '{escaped}'"
            # "how many churned", "count ... paperless billing": a Yes/No column named in the question
            col = cls._mentioned_column(frame, question, numeric=False)
            if col is not None and set(frame[col].dropna().astype(str).unique()) <= {"Yes", "No"}:
                return f"SELECT COUNT(*) AS count FROM data WHERE CAST({cls._quote(col)} AS VARCHAR) = 'Yes'"
            if re.fullmatch(r"(how many|count|show the number of|number of) (the )?(customers|rows|records|entries)( are there| in total)?[?. ]*",q.strip()):
                return "SELECT COUNT(*) AS count FROM data"
            return None
        return None

    @staticmethod
    def _data_checks(frame: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
        checks: dict[str, Any] = {
            "rows": len(frame),
            "columns": int(frame.shape[1]),
            "missing_cell_rate": float(frame.isna().mean().mean()),
            "duplicate_row_rate": float(frame.duplicated().mean()),
        }
        warnings = []
        if len(frame) < 100:
            warnings.append("small table: validation metrics will be unstable")
        if checks["missing_cell_rate"] > 0.05:
            warnings.append("more than 5% of cells are missing")
        if checks["duplicate_row_rate"] > 0.01:
            warnings.append("more than 1% of rows are exact duplicates")
        for col in frame.columns:
            if col == target:
                continue
            if len(frame) and frame[col].nunique(dropna=True) / len(frame) > 0.95:
                warnings.append(f"`{col}` is nearly unique per row and may behave like an identifier")
        if target and target in frame.columns:
            y = frame[target].dropna()
            if len(y) and y.nunique() <= 20:
                minority = float(y.value_counts(normalize=True).min())
                checks["target_minority_rate"] = minority
                if minority < 0.1:
                    warnings.append("target is imbalanced; accuracy alone can be misleading")
        checks["warnings"] = warnings
        return checks

    @staticmethod
    def _importance_columns(frame: pd.DataFrame, limit: int = 5) -> list[str]:
        cols = []
        for col in frame.columns:
            lowered = str(col).lower()
            unique_rate = frame[col].nunique(dropna=True) / max(1, len(frame))
            if not any(word in lowered for word in ID_WORDS) and unique_rate < 0.95:
                cols.append(str(col))
        return cols[:limit]

    @staticmethod
    def _permutation_importance(
        model: Any,
        X: pd.DataFrame,
        y: pd.Series,
        task: str,
        columns: list[str],
    ) -> list[dict[str, float | str]]:
        if not columns or len(X) < 20:
            return []
        X_eval = X.head(min(200, len(X))).copy()
        y_eval = y.iloc[: len(X_eval)] if hasattr(y, "iloc") else y[: len(X_eval)]
        scoring = "accuracy" if task == "classification" else "neg_mean_squared_error"
        try:
            result = permutation_importance(
                model,
                X_eval,
                y_eval,
                scoring=scoring,
                n_repeats=1,
                random_state=0,
            )
            rows = [
                {"feature": col, "importance": float(result.importances_mean[list(X_eval.columns).index(col)])}
                for col in columns
                if col in X_eval.columns
            ]
            return sorted(rows, key=lambda row: abs(float(row["importance"])), reverse=True)
        except Exception:  # noqa: BLE001 - importance is explanatory, not required for an answer
            return []

    @staticmethod
    def _sandboxed_connection(frame: pd.DataFrame) -> duckdb.DuckDBPyConnection:
        """In-memory DuckDB that can see only the registered dataframe.

        A single SELECT can still call table functions such as ``read_text`` or
        ``read_csv`` on local paths or URLs, so file and network access are disabled
        and the configuration is locked before any model-written SQL runs.
        """
        con = duckdb.connect(config={"enable_external_access": False})
        con.register("data", frame)
        con.execute("SET lock_configuration = true")
        return con

    def _lookup(self, frame: pd.DataFrame, question: str, decision: RouteDecision) -> AgentResult:
        sql = decision.sql or self._fallback_sql(frame, question)
        if not sql:
            raise ValueError("Could not translate lookup question into a safe SELECT")
        if not re.match(r"^\s*select\b", sql, re.IGNORECASE) or ";" in sql.strip().rstrip(";"):
            raise ValueError("Only a single SELECT statement is allowed")
        con = self._sandboxed_connection(frame)
        try:
            result = con.execute(sql).df()
        finally:
            con.close()
        try:
            answer = result.to_markdown(index=False)
        except ImportError:
            answer = result.to_string(index=False)
        return AgentResult(
            route="lookup",
            answer=f"Lookup answer:\n\n{answer}",
            rationale=decision.rationale,
            details={"sql": sql, "rows": result.to_dict(orient="records")},
        )

    def _predict(self, frame: pd.DataFrame, question: str, decision: RouteDecision) -> AgentResult:
        if not decision.target or decision.target not in frame.columns:
            raise ValueError("Prediction route did not identify a target column")
        target = decision.target
        data_checks = self._data_checks(frame, target)
        y_all = frame[target]
        labeled = y_all.notna()
        X_labeled = frame.loc[labeled].drop(columns=[target])
        y_labeled = y_all.loc[labeled]
        X_unlabeled = frame.loc[~labeled].drop(columns=[target])
        task = decision.task or self._task_for(y_labeled)

        if task == "classification" and y_labeled.nunique() < 2:
            raise ValueError("Classification needs at least two observed classes")
        if len(X_labeled) > self.max_train_rows:
            stratify = y_labeled if task == "classification" else None
            X_labeled, _, y_labeled, _ = train_test_split(
                X_labeled, y_labeled, train_size=self.max_train_rows, random_state=0, stratify=stratify
            )

        if len(X_unlabeled) > 0:
            X_train, y_train = X_labeled, y_labeled
            X_predict = X_unlabeled.tail(self.max_predict_rows)
            evaluate = False
        else:
            stratify = y_labeled if task == "classification" and y_labeled.nunique() > 1 else None
            X_train, X_predict, y_train, y_true = train_test_split(
                X_labeled,
                y_labeled,
                test_size=min(self.max_predict_rows, max(1, int(len(X_labeled) * 0.2))),
                random_state=0,
                stratify=stratify,
            )
            evaluate = True

        if len(X_train) < 10:
            raise ValueError("Need at least 10 labeled rows to fit TabPFN")
        if X_train.shape[1] > 500:
            raise ValueError("This dataset is wider than the agent's configured TabPFN column limit")

        if tabpfn_client is None:
            raise RuntimeError("Install tabpfn-client to use hosted predictions")
        tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])
        diagnostics = {}
        importance: list[dict[str, float | str]] = []
        started = time.perf_counter()
        if task == "classification":
            model = TabPFNClassifier(model_path="v4_default", random_state=0)
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_predict)
            pred = model.predict(X_predict)
            labels = list(model.classes_)
            positive_idx = self._positive_index(labels)
            score = proba[:, positive_idx]
            top = np.argsort(score)[::-1][:5]
            score_label = f"Model probability for class {labels[positive_idx]!r}"
            metrics = {}
            if evaluate:
                metrics["accuracy"] = float(accuracy_score(y_true, pred))
                correct = int(np.count_nonzero(np.asarray(y_true) == np.asarray(pred).reshape(-1)))
                diagnostics["accuracy_95"] = accuracy_interval(correct, len(y_true))
                if len(labels) == 2:
                    positives = y_true == labels[positive_idx]
                    if positives.nunique() == 2:
                        metrics["roc_auc"] = float(roc_auc_score(positives, score))
                    prior = float((y_train == labels[positive_idx]).mean())
                    diagnostics["calibration"] = calibration_report(positives, score, prior)
        else:
            model = TabPFNRegressor(model_path="v4_default", random_state=0)
            model.fit(X_train, y_train)
            score = np.asarray(model.predict(X_predict), dtype=float)
            top = np.argsort(score)[::-1][:5]
            score_label = "Predicted target value"
            metrics = {}
            if evaluate:
                metrics["rmse"] = float(mean_squared_error(y_true, score) ** 0.5)
                metrics["mae"] = float(mean_absolute_error(y_true, score))
                metrics["r2"] = float(r2_score(y_true, score))
        if evaluate:
            importance = self._permutation_importance(
                model,
                X_predict,
                y_true,
                task,
                self._importance_columns(X_predict),
            )
        seconds = time.perf_counter() - started

        entity_col = self._entity_col(X_predict)
        entities = [str(X_predict.iloc[i][entity_col]) if entity_col else f"row {X_predict.index[i]}" for i in top]
        values = [float(score[i]) for i in top]
        metric_text = ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()) or "not held out"
        extras = []
        if "accuracy_95" in diagnostics:
            low, high = diagnostics["accuracy_95"]
            extras.append(f"Holdout accuracy 95% Wilson interval {low:.1%} to {high:.1%}, "
                          "assuming independent rows. This covers aggregate accuracy only.")
        if "calibration" in diagnostics:
            cal = diagnostics["calibration"]
            extras.append(f"Brier score {cal['brier']:.4f} vs {cal['baseline_brier']:.4f} "
                          "for the training prevalence. Lower is better.")
        if importance:
            top_feature = importance[0]
            extras.append(f"Strongest held-out signal: `{top_feature['feature']}`.")
        if data_checks["warnings"]:
            extras.append("Data checks: " + "; ".join(data_checks["warnings"][:3]) + ".")
        answer = (
            f"Prediction answer for `{target}` ({task}):\n"
            + "\n".join(f"- {entity}: {value:.3f}" for entity, value in zip(entities, values, strict=True))
            + f"\n\n{score_label}. Validation: {metric_text}."
            + (("\n" + "\n".join(extras)) if extras else "")
        )
        return AgentResult(
            route="prediction",
            answer=answer,
            rationale=decision.rationale,
            details={
                "target": target,
                "task": task,
                "train_rows": len(X_train),
                "predict_rows": len(X_predict),
                "metrics": metrics,
                "score_label": score_label,
                "diagnostics": diagnostics,
                "scored_on": "random holdout" if evaluate else "unlabelled rows",
                "top": [{"entity": e, "score": s} for e, s in zip(entities, values, strict=True)],
                "feature_importance": importance,
                "data_checks": data_checks,
                "seconds": seconds,
            },
        )

    @staticmethod
    def _positive_index(labels: list[Any]) -> int:
        for i, label in enumerate(labels):
            if re.fullmatch(r"yes|true|churn|churned|fraud|positive|1(?:\.0+)?", str(label).strip(), re.IGNORECASE):
                return i
        return len(labels) - 1

    @staticmethod
    def _entity_col(frame: pd.DataFrame) -> str | None:
        for col in frame.columns:
            lowered = str(col).lower()
            if any(word in lowered for word in ID_WORDS):
                return str(col)
        return str(frame.columns[0]) if len(frame.columns) else None
