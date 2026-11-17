"""Built-in validation checks for DataPulse.

Provides concrete implementations of foundational structural checks adhering
to the canonical BaseCheck lifecycle contract (from_spec -> pre_check -> run_check -> post_check).
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Self

from pydantic import Field

from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.common import (
    CheckStatus,
    ColumnName,
    ReasonCode,
    Severity,
)
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import (
    CheckSpec,
    RowCountCheckSpec,
    UniqueCheckSpec,
)

# Strict allowlist to prevent SQL injection when interpolating identifiers into DuckDB SQL
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_sql_identifier(identifier: str, identifier_type: str) -> None:
    """Validate SQL identifiers before interpolating them into dynamic DuckDB queries.

    DuckDB does not support bind parameters for table, view, or column identifiers;
    strict allowlisting prevents injection before query construction.
    """
    if not _IDENTIFIER_PATTERN.fullmatch(identifier):
        raise CheckConfigurationError(
            f"Invalid {identifier_type}: '{identifier}'. Must match {_IDENTIFIER_PATTERN.pattern}"
        )


def _fetch_view_columns(context: QualityGateExecutionContext) -> set[str]:
    """Verify the target view exists in DuckDB and return its available column names.

    Centralizes catalog inspection so all built-in checks fail fast with consistent
    domain exceptions during Stage 1 (`pre_check`) before running expensive scans.
    """
    validate_sql_identifier(context.view_name, "view name")

    column_lookup_query = (
        "SELECT columns FROM information_schema.columns WHERE table_name = ?"
    )
    try:
        column_rows = context.con.execute(
            column_lookup_query, [context.view_name]
        ).fetchall()
    except Exception as exc:
        raise CheckExecutionError(
            f"Failed to query information_schema for view '{context.view_name}'."
        ) from exc

    if not column_rows:
        # Raising a non-structural error lets BaseCheck.evaluate() map this to DATASET_NOT_FOUND
        raise CheckExecutionError(
            f"Dataset view '{context.view_name}' does not exist or has no columns."
        )

    return {row[0] for row in column_rows}

class UniqueCountCheck(BaseCheck):
    """Validates that duplicate values across specified columns do not exceed a threshold."""

    def __init__(
        self,
        name: str,
        severity: Severity,
        columnss: Annotated[tuple[ColumnName, ...], Field(min_length=1)],
        max_allowed_duplicates: int = 0,
    ) -> None:
        super().__init__(name, severity)
        if not columnss:
            raise CheckConfigurationError("columnss list must not be empty.")

        cleaned_columns: list[str] = []

        for col in columnss:
            if not col or not col.strip():
                raise CheckConfigurationError(
                    "Column names within list must not be empty."
                )
            cleaned_columns.append(col.strip())

        if max_allowed_duplicates < 0:
            raise CheckConfigurationError(
                "max_allowed_duplicates must be non-negative."
            )

        self.columnss = tuple(cleaned_columns)
        self.max_allowed_duplicates = max_allowed_duplicates

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        """Bind a strongly typed UniqueCheckSpec into a UniqueCountCheck instance."""
        if not isinstance(spec, UniqueCheckSpec):
            raise TypeError(
                f"{cls.__name__} requires UniqueCheckSpec, got {type(spec).__name__}."
            )

        return cls(
            name=spec.name,
            severity=spec.severity,
            columnss=spec.columns,
            max_allowed_duplicates=getattr(spec, "max_allowed_duplicates", 0),
        )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        """Stage 1: Validate all target identifiers and verify columns exist in catalog."""
        for col in self.columnss:
            validate_sql_identifier(col, "column name")

        available_columns = _fetch_view_columns(context)
        for col in self.columnss:
            if col not in available_columns:
                raise CheckValidationError(
                    f"{ReasonCode.COLUMN_MISSING}: Column '{col}' "
                    f"does not exist in dataset view '{context.view_name}'."
                )

    def run_check(
        self, context: QualityGateExecutionContext
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Stage 2: Execute duplicate-count query and return raw outcome tuple."""
        cols_quoted = ", ".join(f'"{col}"' for col in self.columnss)
        query = (
            f'SELECT (SELECT COUNT(*) FROM "{context.view_name}") - '
            f'(SELECT COUNT(*) FROM (SELECT DISTINCT {cols_quoted} FROM "{context.view_name}"))'
        )

        try:
            query_result = context.con.execute(query).fetchone()
            if query_result is None or not isinstance(query_result[0], int):
                raise CheckExecutionError(
                    "Duplicate-count query returned an invalid result."
                )
            duplicate_count = query_result[0]
        except Exception as exc:
            if isinstance(exc, CheckExecutionError):
                raise
            raise CheckExecutionError(
                "Failed to execute uniqueness validation query."
            ) from exc

        passed = duplicate_count <= self.max_allowed_duplicates
        status = CheckStatus.PASSED if passed else CheckStatus.FAILED
        failure_reason = None if passed else ReasonCode.DUPLICATES_FOUND
        result_message = (
            f"Columns {self.columnss} contain {duplicate_count} duplicate records "
            f"(allowed <= {self.max_allowed_duplicates})."
        )
        metrics = {
            "duplicate_count": duplicate_count,
            "max_allowed_duplicates": self.max_allowed_duplicates,
        }

        return status, failure_reason, result_message, metrics


class RowCountCheck(BaseCheck):
    """Validates that total dataset row count falls within acceptable numerical bounds."""

    def __init__(
        self,
        name: str,
        severity: Severity,
        min_rows: int | None = None,
        max_rows: int | None = None,
    ) -> None:
        super().__init__(name, severity)
        if min_rows is not None and min_rows < 0:
            raise CheckConfigurationError("min_rows must be non-negative.")
        if max_rows is not None and max_rows < 0:
            raise CheckConfigurationError("max_rows must be non-negative.")
        if min_rows is not None and max_rows is not None and min_rows > max_rows:
            raise CheckConfigurationError("min_rows cannot exceed max_rows.")

        self.min_rows = min_rows
        self.max_rows = max_rows

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        """Bind a strongly typed RowCountCheckSpec into a RowCountCheck instance."""
        if not isinstance(spec, RowCountCheckSpec):
            raise TypeError(
                f"{cls.__name__} requires RowCountCheckSpec, got {type(spec).__name__}."
            )
        return cls(
            name=spec.name,
            severity=spec.severity,
            min_rows=spec.min_rows,
            max_rows=spec.max_rows,
        )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        """Stage 1: Verify view identifier safety and confirm view exists in DuckDB catalog."""
        _fetch_view_columns(context)

    def run_check(
        self, context: QualityGateExecutionContext
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Stage 2: Execute row count query and return raw outcome tuple."""
        query = f'SELECT COUNT(*) FROM "{context.view_name}"'

        try:
            query_result = context.con.execute(query).fetchone()
            if query_result is None or not isinstance(query_result[0], int):
                raise CheckExecutionError("Row count query returned an invalid result.")
            row_count = query_result[0]
        except Exception as exc:
            if isinstance(exc, CheckExecutionError):
                raise
            raise CheckExecutionError("Failed to execute row count query.") from exc

        passed = True
        if self.min_rows is not None and row_count < self.min_rows:
            passed = False
        if self.max_rows is not None and row_count > self.max_rows:
            passed = False

        status = CheckStatus.PASSED if passed else CheckStatus.FAILED
        # Use a volume/threshold reason code rather than SCHEMA_CHANGED
        failure_reason = None if passed else ReasonCode.ROW_COUNT_OUT_OF_BOUNDS
        result_message = (
            f"Dataset row count is {row_count} "
            f"(expected bounds: min={self.min_rows}, max={self.max_rows})."
        )
        metrics = {
            "row_count": row_count,
            "min_rows": self.min_rows,
            "max_rows": self.max_rows,
        }

        return status, failure_reason, result_message, metrics
