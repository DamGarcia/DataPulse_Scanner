"""
    SQL-based quality gate responsible for validating column completeness
    requirements against datasets exposed through a DuckDB-backed execution
    context.

Design Characteristics:
    - Evaluates all requested columns using a single aggregate query.
    - Minimizes repeated scans on large datasets.
    - Produces standardized quality gate results consumed by the
      DataPulse validation framework.
    - Enforces identifier validation before dynamic SQL generation.

Business Rules:
    - Empty datasets are treated as passing.
    - A column fails when its null ratio exceeds the configured threshold.
    - Threshold comparison is strictly greater-than (>), not greater-than-or-equal.
"""

from __future__ import annotations

import math
import re

from typing import Any, Sequence

from src.datapulse.core.execution_context import QualityGateExecutionContext
from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from src.datapulse.core.models.results import CheckResult
from src.datapulse.engine.evaluators.base_sql import BaseSqlEvaluator


_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_identifier(identifier: str    # Table, view, or column identifier
                         ) -> str:
    """
    Validates that a value can safely be used as a SQL identifier.

    The evaluator dynamically constructs SQL statements because DuckDB
    does not support parameterization of identifiers. Validation is
    therefore required to prevent malformed queries and identifier-based
    SQL injection.

    Returns:
        The validated identifier.

    Raises:
        ValueError:
            If the identifier is empty or contains unsupported characters.
    """
    if not identifier:
        raise ValueError("SQL identifier cannot be empty.")

    if not _IDENTIFIER_PATTERN.fullmatch(identifier):
        raise ValueError(
            f"Invalid SQL identifier: '{identifier}'. "
            "Only alphanumeric characters and underscores are permitted."
        )

    return identifier


def _quote_identifier(identifier: str   # SQL identifier
                      ) -> str:
    """
    Produces a safely quoted SQL identifier.

    Validation is performed before quoting to ensure only supported
    identifiers enter query generation.

    Returns:
        Quoted identifier suitable for SQL generation.
    """
    validated = _validate_identifier(identifier)
    return f'"{validated}"'


class SqlNotNullEvaluator(BaseSqlEvaluator):
    """
    Evaluates column-level null thresholds using a single aggregate query.

    This evaluator participates in the SQL quality gate execution pipeline
    and is responsible for determining whether one or more columns exceed
    an allowed null ratio.

    Performance Considerations:
        All requested columns are evaluated within a single aggregate query
        to avoid repeated table scans and reduce I/O overhead on large
        datasets.
    """

    check_name: str = "not_null_aggregate_check"
    check_type: str = "not_null"

    def run_sql_check(
        self,
        context: QualityGateExecutionContext,   # Active execution context containing the DuckDB connection and dataset reference
        *,
        columns: Sequence[str], # Collection of column names to evaluate
        max_null_ratio: float = 0.0,    # Max allowable null ratio expressed as value between 0.0 and 1.0 inclusive
        **kwargs: Any,  # Additional evaluator params supplied by execution framework
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """
        Executes a not-null threshold evaluation across target columns.

        Returns:
            Tuple containing status, reason code, diagnostic message,
            and evaluation metrics.

        Raises:
            ValueError:
                When configuration parameters are invalid.

            RuntimeError:
                When query execution fails or produces an unexpected result.
        """
        if not columns:
            raise ValueError(
                "At least one column must be supplied for not-null evaluation."
            )

        if (
            math.isnan(max_null_ratio)
            or math.isinf(max_null_ratio)
            or not 0.0 <= max_null_ratio <= 1.0
        ):
            raise ValueError(
                "max_null_ratio must be a finite value between 0.0 and 1.0."
            )

        table_identifier = _quote_identifier(
            context.virtual_table_identifier
        )

        validated_columns = [
            _quote_identifier(column_name)
            for column_name in columns
        ]

        aggregate_expressions: list[str] = [
            "COUNT(*) AS total_row_count"
        ]

        for index, column_identifier in enumerate(
            validated_columns,
            start=1,
        ):
            aggregate_expressions.append(
                (
                    f"COUNT(*) - COUNT({column_identifier}) "
                    f"AS null_count_{index}"
                )
            )

        aggregate_query = (
            f"SELECT {', '.join(aggregate_expressions)} "
            f"FROM {table_identifier}"
        )

        try:
            aggregate_row = (
                context.duckdb_connection
                .execute(aggregate_query)
                .fetchone()
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to execute not-null quality evaluation."
            ) from exc

        if aggregate_row is None:
            raise RuntimeError(
                "Aggregate query returned no result."
            )

        total_row_count = int(aggregate_row[0])

        if total_row_count == 0:
            return (
                CheckStatus.PASSED,
                None,
                "Dataset contains zero rows; not-null evaluation skipped.",
                {
                    "total_rows": 0,
                    "evaluated_columns": list(columns),
                },
            )

        threshold_violations: dict[str, dict[str, Any]] = {}

        for index, column_name in enumerate(columns, start=1):
            null_count = int(aggregate_row[index])
            null_ratio = round(
                null_count / total_row_count,
                4,
            )

            if null_ratio > max_null_ratio:
                threshold_violations[column_name] = {
                    "null_count": null_count,
                    "null_ratio": null_ratio,
                    "allowed_threshold": max_null_ratio,
                }

        if not threshold_violations:
            return (
                CheckStatus.PASSED,
                None,
                (
                    f"All evaluated columns comply with the configured "
                    f"null-ratio threshold ({max_null_ratio})."
                ),
                {
                    "total_rows": total_row_count,
                    "evaluated_columns": list(columns),
                    "max_null_ratio": max_null_ratio,
                },
            )

        metrics: dict[str, Any] = {
            "total_rows": total_row_count,
            "max_null_ratio": max_null_ratio,
            "failing_column_count": len(threshold_violations),
            "failing_columns": threshold_violations,
        }

        return (
            CheckStatus.FAILED,
            ReasonCode.NULL_THRESHOLD_EXCEEDED,
            (
                f"{len(threshold_violations)} column(s) exceeded "
                f"the maximum null ratio of {max_null_ratio}."
            ),
            metrics,
        )


def evaluate_sql_not_null(
    context: QualityGateExecutionContext,   # Active execution context containing the dataset view and DuckDB connection
    columns: Sequence[str], # Columns to validate
    max_null_ratio: float = 0.0,    # Max permitted ratio of null values
    severity: Severity = Severity.CRITICAL, # Severity assigned to the resulting quality gate outcome
    **kwargs: Any,  # Additional evaluator params forwarded unchanged
) -> CheckResult:
    """
    Executes a not-null quality gate evaluation.
    Replaces instantiating the evaluator.

        Returns:
            Fully populated and validated CheckResult instance.

        Side Effects:
            Executes a read-only aggregate query against the configured
            dataset.
    """
    return SqlNotNullEvaluator().evaluate(
        context=context,
        severity=severity,
        columns=columns,
        max_null_ratio=max_null_ratio,
        **kwargs,
    )