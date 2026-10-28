"""Evaluates uniqueness constraints using DuckDB distinct aggregate counts."""

from __future__ import annotations

from typing import Any, Sequence

from src.datapulse.core.execution_context import QualityGateExecutionContext
from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from src.datapulse.core.models.results import CheckResult
from src.datapulse.engine.evaluators.base_sql import BaseSqlEvaluator


class SqlUniqueEvaluator(BaseSqlEvaluator):
    """Check: Validates that column values or column combinations contain zero duplicate records."""

    check_name: str = "unique_constraint_check"
    check_type: str = "unique"

    def run_sql_check(
        self,
        context: QualityGateExecutionContext,
        *,
        columns: Sequence[str],
        **kwargs: Any,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        view_name: str = context.virtual_table_identifier
        columns_csv: str = ", ".join(columns)

        # Single-pass query comparing total rows against distinct rows
        query: str = f"""
        SELECT 
            COUNT(*) AS total_rows,
            COUNT(DISTINCT ({columns_csv})) AS distinct_rows
        FROM {view_name};
        """
        total_rows, distinct_rows = context.duckdb_connection.execute(query).fetchone()

        duplicate_count: int = total_rows - distinct_rows
        if duplicate_count == 0:
            return (
                CheckStatus.PASSED,
                None,
                f"Columns ({columns_csv}) satisfy the unique constraint with 0 duplicates.",
                {"total_rows": total_rows, "distinct_rows": distinct_rows},
            )

        # Retrieve a sample of duplicate occurrences for telemetry
        sample_query: str = f"""
        SELECT {columns_csv}, COUNT(*) AS duplicate_occurrences
        FROM {view_name}
        GROUP BY {columns_csv}
        HAVING COUNT(*) > 1
        LIMIT 5;
        """
        sample_df = context.duckdb_connection.execute(sample_query).df()
        duplicate_samples: list[dict[str, Any]] = sample_df.to_dict(orient="records")

        metrics: dict[str, Any] = {
            "total_rows": total_rows,
            "distinct_rows": distinct_rows,
            "duplicate_count": duplicate_count,
            "duplicate_samples": duplicate_samples,
        }
        return (
            CheckStatus.FAILED,
            ReasonCode.DUPLICATES_FOUND,
            f"Detected {duplicate_count} duplicate record(s) on columns ({columns_csv}).",
            metrics,
        )


def evaluate_sql_unique(
    context: QualityGateExecutionContext,
    columns: Sequence[str],
    severity: Severity = Severity.CRITICAL,
    **kwargs: Any,
) -> CheckResult:
    """Convenience functional wrapper for SqlUniqueEvaluator."""
    return SqlUniqueEvaluator().evaluate(
        context=context,
        severity=severity,
        columns=columns,
        **kwargs,
    )
