"""
SQL-based quality gate responsible for validating columns completeness
requirements against datasets exposed through a DuckDB-backed execution
context, fully aligned with the canonical BaseCheck contract.
"""

from __future__ import annotations

import math
import re
from typing import Any, Self

from datapulse.checks.domain_patterns import _IDENTIFIER_PATTERN
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import CheckSpec, NotNullCheckSpec

ColumnName = str

def _validate_identifier(identifier: str) -> str:
    """Validates that a value can safely be used as a SQL identifier."""
    if not identifier:
        raise ValueError("SQL identifier cannot be empty.")
    if not _IDENTIFIER_PATTERN.fullmatch(identifier):
        raise ValueError(
            f"Invalid SQL identifier: '{identifier}'. "
            "Only alphanumeric characters and underscores are permitted."
        )
    return identifier


def _quote_identifier(identifier: str) -> str:
    """Produces a safely quoted SQL identifier."""
    validated = _validate_identifier(identifier)
    return f'"{validated}"'


class SqlNotNullCheck(BaseCheck):
    """
    Responsibilities:
    - Stage 1 (pre_check): Verify columns existence and validate max_null_ratio parameter.
    - Stage 2 (run_check): Execute vectorized aggregate null evaluation query and compute null ratios.
    - Stage 3 (post_check): Enrich standardized quality-gate results.
    """

    def __init__(
        self,
        name: str = "not_null_aggregate_check",
        severity: Severity = Severity.CRITICAL,
        *,
        columns: tuple[ColumnName, ...],
        max_null_ratio: float = 0.0,
    ) -> None:
        super().__init__(name=name, severity=severity)

        if not columns:
            raise CheckConfigurationError("At least one column must be supplied.")

        if (
            not isinstance(max_null_ratio, (int, float))
            or isinstance(max_null_ratio, bool)
            or not math.isfinite(max_null_ratio)
            or not 0.0 <= max_null_ratio <= 1.0
        ):
            raise CheckConfigurationError("max_null_ratio must be between 0.0 and 1.0.")

        cleaned_columns = []

        for col in columns:
            if not col or not col.strip():
                raise CheckConfigurationError("Column names must not be empty.")
            cleaned_columns.append(col.strip())

        self.columns = tuple(cleaned_columns)
        self.max_null_ratio = float(max_null_ratio)

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        if not isinstance(spec, NotNullCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects NotNullCheckSpec, got {type(spec).__name__}."
            )

        return cls(
            name=spec.name,
            severity=spec.severity,
            columns=spec.columns,
            max_null_ratio=spec.max_null_ratio,
        )

    def pre_check(
        self,
        context: QualityGateExecutionContext,
    ) -> None:
        """Stage 1: Verify structural prerequisites and columns existence."""
        if not self.columns:
            raise ValueError(
                "At least one columns must be supplied for not-null evaluation."
            )

        if (
            math.isnan(self.max_null_ratio)
            or math.isinf(self.max_null_ratio)
            or not 0.0 <= self.max_null_ratio <= 1.0
        ):
            raise ValueError(
                "max_null_ratio must be a finite value between 0.0 and 1.0."
            )

        # Verify columnss exist in the active DuckDB virtual view catalog
        view_name = context.virtual_table_identifier
        schema_query = f"DESCRIBE {view_name}"
        try:
            schema_df = context.duckdb_connection.execute(schema_query).df()
            existing_columnss = set(schema_df["columns_name"].tolist())
        except Exception as exc:
            raise RuntimeError(
                f"Failed to inspect view schema for '{view_name}'."
            ) from exc

        for col in self.columns:
            if col not in existing_columnss:
                raise KeyError(
                    f"columns '{col}' does not exist in dataset view '{view_name}'."
                )

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Stage 2: Execute vectorized aggregate null evaluation query."""
        table_identifier = _quote_identifier(context.virtual_table_identifier)
        validated_columns = [_quote_identifier(col) for col in self.columns]

        aggregate_expressions: list[str] = ["COUNT(*) AS total_row_count"]
        for index, col_id in enumerate(validated_columns, start=1):
            aggregate_expressions.append(
                f"COUNT(*) - COUNT({col_id}) AS null_count_{index}"
            )

        aggregate_query = (
            f"SELECT {', '.join(aggregate_expressions)} FROM {table_identifier}"
        )

        try:
            aggregate_row = context.duckdb_connection.execute(
                aggregate_query
            ).fetchone()
        except Exception as exc:
            raise RuntimeError(
                "Failed to execute not-null quality evaluation query."
            ) from exc

        if aggregate_row is None:
            raise RuntimeError("Aggregate query returned no result.")

        total_row_count = int(aggregate_row[0])

        if total_row_count == 0:
            return (
                CheckStatus.PASSED,
                None,
                "Dataset contains zero rows; not-null evaluation skipped.",
                {
                    "total_rows": 0,
                    "evaluated_columnss": self.columns,
                },
            )

        threshold_violations: dict[str, dict[str, Any]] = {}

        for index, columns_name in enumerate(self.columns, start=1):
            null_count = int(aggregate_row[index])
            null_ratio = null_count / total_row_count

            if null_ratio > self.max_null_ratio:
                threshold_violations[columns_name] = {
                    "null_count": null_count,
                    "null_ratio": round(null_ratio, 4),
                    "allowed_threshold": self.max_null_ratio,
                }

        if not threshold_violations:
            return (
                CheckStatus.PASSED,
                None,
                (
                    f"All evaluated columnss comply with the configured "
                    f"null-ratio threshold ({self.max_null_ratio})."
                ),
                {
                    "total_rows": total_row_count,
                    "evaluated_columnss": self.columns,
                    "max_null_ratio": self.max_null_ratio,
                },
            )

        metrics: dict[str, Any] = {
            "total_rows": total_row_count,
            "max_null_ratio": self.max_null_ratio,
            "failing_columns_count": len(threshold_violations),
            "failing_columnss": threshold_violations,
        }

        return (
            CheckStatus.FAILED,
            ReasonCode.NULL_THRESHOLD_EXCEEDED,
            (
                f"{len(threshold_violations)} columns(s) exceeded "
                f"the maximum null ratio of {self.max_null_ratio}."
            ),
            metrics,
        )
