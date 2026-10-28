"""Evaluates numeric distribution drift using DuckDB summary statistics."""

from __future__ import annotations

from typing import Any, Sequence

from src.datapulse.core.execution_context import QualityGateExecutionContext
from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from src.datapulse.core.models.results import CheckResult
from src.datapulse.core.models.schema_baseline import SchemaBaseline
from src.datapulse.engine.evaluators.base_sql import BaseSqlEvaluator


class SqlDriftEvaluator(BaseSqlEvaluator):
    """Check: Compares runtime column summary statistics against baseline values."""

    check_name: str = "numerical_drift_check"
    check_type: str = "drift"

    def run_sql_check(
        self,
        context: QualityGateExecutionContext,
        *,
        columns: Sequence[str],
        schema_baseline: SchemaBaseline,
        threshold: float = 0.15,
        **kwargs: Any,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        view_name: str = context.virtual_table_identifier
        baseline_stats_map: dict[str, dict[str, float]] = {
            col.name: col.stats for col in schema_baseline.columns
        }

        drifted_columns: dict[str, dict[str, Any]] = {}
        for col in columns:
            baseline_stats: dict[str, float] = baseline_stats_map.get(col, {})
            if "mean" not in baseline_stats:
                continue

            query: str = f"SELECT AVG({col}) AS observed_mean FROM {view_name} WHERE {col} IS NOT NULL;"
            result = context.duckdb_connection.execute(query).fetchone()
            observed_mean: float = float(result[0]) if result and result[0] is not None else 0.0

            expected_mean: float = baseline_stats["mean"]
            drift_delta: float = (
                abs(observed_mean - expected_mean) / abs(expected_mean) if expected_mean != 0 else abs(observed_mean)
            )

            if drift_delta > threshold:
                drifted_columns[col] = {
                    "expected_mean": expected_mean,
                    "observed_mean": round(observed_mean, 4),
                    "relative_drift": round(drift_delta, 4),
                    "threshold": threshold,
                }

        metrics: dict[str, Any] = {
            "baseline_version": schema_baseline.version,
            "drifted_columns": drifted_columns,
            "evaluated_columns": list(columns),
        }

        if not drifted_columns:
            return (
                CheckStatus.PASSED,
                None,
                f"Numeric drift within acceptable threshold ({threshold}) across columns ({', '.join(columns)}).",
                metrics,
            )

        return (
            CheckStatus.FAILED,
            ReasonCode.DRIFT_EXCEEDED,
            f"Detected statistical drift exceeding threshold in {len(drifted_columns)} column(s).",
            metrics,
        )


def evaluate_sql_drift(
    context: QualityGateExecutionContext,
    columns: Sequence[str],
    schema_baseline: SchemaBaseline,
    threshold: float = 0.15,
    severity: Severity = Severity.CRITICAL,
    **kwargs: Any,
) -> CheckResult:
    """Convenience functional wrapper for SqlDriftEvaluator."""
    return SqlDriftEvaluator().evaluate(
        context=context,
        severity=severity,
        columns=columns,
        schema_baseline=schema_baseline,
        threshold=threshold,
        **kwargs,
    )
