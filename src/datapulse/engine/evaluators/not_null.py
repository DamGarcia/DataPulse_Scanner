"""Evaluates null value ratios using DuckDB whole-table aggregate scans."""

from __future__ import annotations

from typing import Any, Sequence

from src.datapulse.core.execution_context import QualityGateExecutionContext
from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from src.datapulse.core.models.results import CheckResult
from src.datapulse.engine.evaluators.base_sql import BaseSqlEvaluator


class SqlNotNullEvaluator(BaseSqlEvaluator):
    """Check: Validates that column null ratios do not exceed configured limits."""

    check_name: str = "not_null_aggregate_check"
    check_type: str = "not_null"

    def run_sql_check(
        self,
        context: QualityGateExecutionContext,
        *,
        columns: Sequence[str],
        max_null_ratio: float = 0.0,
        **kwargs: Any,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        view_name: str = context.virtual_table_identifier

        # Build single-pass SQL aggregation query across all requested columns
        select_clauses: list[str] = [
            f"COUNT(*) AS total_row_count",
            *[f"COUNT(*) - COUNT({col}) AS null_count_{col}" for col in columns],
        ]
        query: str = f"SELECT {', '.join(select_clauses)} FROM {view_name};"
        aggregation_result = context.duckdb_connection.execute(query).fetchone()

        total_rows: int = aggregation_result[0]
        if total_rows == 0:
            return (
                CheckStatus.PASSED,
                None,
                "Dataset contains zero rows; not-null audit skipped.",
                {"total_rows": 0},
            )

        failing_columns: dict[str, dict[str, Any]] = {}
        for index, column_name in enumerate(columns, start=1):
            null_count: int = aggregation_result[index]
            observed_ratio: float = round(null_count / total_rows, 4)
            if observed_ratio > max_null_ratio:
                failing_columns[column_name] = {
                    "null_count": null_count,
                    "observed_ratio": observed_ratio,
                    "max_threshold": max_null_ratio,
                }

        if not failing_columns:
            return (
                CheckStatus.PASSED,
                None,
                f"All evaluated columns ({', '.join(columns)}) comply with null ratio threshold ({max_null_ratio}).",
                {"total_rows": total_rows, "evaluated_columns": list(columns)},
            )

        metrics: dict[str, Any] = {
            "total_rows": total_rows,
            "failing_columns": failing_columns,
            "failing_column_count": len(failing_columns),
        }
        return (
            CheckStatus.FAILED,
            ReasonCode.NULL_THRESHOLD_EXCEEDED,
            f"{len(failing_columns)} column(s) exceeded the maximum null ratio of {max_null_ratio}.",
            metrics,
        )


def evaluate_sql_not_null(
    context: QualityGateExecutionContext,
    columns: Sequence[str],
    max_null_ratio: float = 0.0,
    severity: Severity = Severity.CRITICAL,
    **kwargs: Any,
) -> CheckResult:
    """Convenience functional wrapper for SqlNotNullEvaluator."""
    return SqlNotNullEvaluator().evaluate(
        context=context,
        severity=severity,
        columns=columns,
        max_null_ratio=max_null_ratio,
        **kwargs,
    )
