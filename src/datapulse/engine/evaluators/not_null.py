"""Vectorized null-ratio evaluator utilizing zero-copy DuckDB aggregate scans.

Executes a single-pass whole-table aggregate query across all targeted columns,
minimizing I/O overhead on large tabular Databricks Delta extracts.
"""

from __future__ import annotations

from typing import Any, Sequence

from src.datapulse.core.execution_context import QualityGateExecutionContext
from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from src.datapulse.core.models.results import CheckResult
from src.datapulse.engine.evaluators.base_sql import BaseSqlEvaluator


class SqlNotNullEvaluator(BaseSqlEvaluator):
    """Validates that null counts across designated columns do not breach thresholds.
    
    Attributes:
        check_name: Default identifier string for this check class.
        check_type: Registry lookup token ('not_null').
    """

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
        """Executes a single-pass SQL scan counting missing rows per target column.
        
        Args:
            context: QualityGateExecutionContext containing the active DuckDB connection.
            columns: Ordered collection of column names to audit.
            max_null_ratio: Maximum tolerated ratio of null values (0.0 to 1.0).
            **kwargs: Extra parameters passed by the evaluator dispatcher.
            
        Returns:
            Tuple containing:
                - CheckStatus: Evaluation outcome (PASSED or FAILED).
                - ReasonCode | None: NULL_THRESHOLD_EXCEEDED if breaching limit, else None.
                - str: Diagnostic message summarizing findings.
                - dict[str, Any]: Detailed metrics payload for audit ledgers.
        """
        view_name: str = context.virtual_table_identifier

        # Compile single-pass SQL statement: total row count and null count per column
        select_clauses: list[str] = [
            "COUNT(*) AS total_row_count",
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
    """Functional wrapper for executing SqlNotNullEvaluator against an execution context.
    
    Args:
        context: Active execution context holding DuckDB connection and dataset view.
        columns: Sequence of target column names to evaluate.
        max_null_ratio: Maximum allowable null ratio (default 0.0).
        severity: Gating severity assigned to this check (default CRITICAL).
        **kwargs: Additional parameters forwarded to the evaluator.
        
    Returns:
        CheckResult: Serialized and validated evaluation outcome.
    """
    return SqlNotNullEvaluator().evaluate(
        context=context,
        severity=severity,
        columns=columns,
        max_null_ratio=max_null_ratio,
        **kwargs,
    )
