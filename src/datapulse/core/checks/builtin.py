"""Built-in validation checks for DataPulse.

This module provides concrete implementations of validation checks adhering
to the BaseCheck lifecycle contract. All checks utilize centralized domain
exceptions, secure SQL identifier validation to prevent injection, and
structured Ruff-compliant formatting.
"""

from __future__ import annotations

import logging
import re
from time import perf_counter

from datapulse.core.checks.check_contract import BaseCheck
from datapulse.core.checks.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.models.common import (
    CheckStatus,
    ReasonCode,
    Severity,
)
from datapulse.core.models.results import CheckResult
from datapulse.engine.runtime_execution_context import QualityGateExecutionContext

logger = logging.getLogger(__name__)

# Strict identifier pattern to prevent SQL injection in DuckDB dynamic DDL/DML
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_sql_identifier(identifier: str, identifier_type: str) -> None:
    """Validate SQL identifiers used in dynamically generated queries.

    DuckDB does not support parameterization of table, view, or column identifiers,
    requiring rigorous regex allowlisting prior to query construction.
    """
    if not _IDENTIFIER_PATTERN.fullmatch(identifier):
        raise CheckConfigurationError(
            f"Invalid {identifier_type}: '{identifier}'. Must match {_IDENTIFIER_PATTERN.pattern}"
        )


class NullCountCheck(BaseCheck):
    """Validates that the number of NULL values in a dataset column does not exceed a threshold."""

    def __init__(
        self,
        name: str,
        severity: Severity,
        column_name: str,
        max_allowed_nulls: int = 0,
    ) -> None:
        super().__init__(name, severity)
        self._validate_configuration(column_name, max_allowed_nulls)
        self.column_name = column_name
        self.max_allowed_nulls = max_allowed_nulls

    @staticmethod
    def _validate_configuration(column_name: str, max_allowed_nulls: int) -> None:
        if not column_name or not column_name.strip():
            raise CheckConfigurationError("column_name must not be empty.")
        if max_allowed_nulls < 0:
            raise CheckConfigurationError("max_allowed_nulls must be non-negative.")

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        validate_sql_identifier(context.view_name, "view name")
        validate_sql_identifier(self.column_name, "column name")

        column_lookup_query = (
            "SELECT column_name FROM information_schema.columns WHERE table_name = ?"
        )
        try:
            column_rows = context.con.execute(
                column_lookup_query, [context.view_name]
            ).fetchall()
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to query information_schema for view '{context.view_name}'."
            ) from exc

        available_columns = {row[0] for row in column_rows}
        if self.column_name not in available_columns:
            raise CheckValidationError(
                f"{ReasonCode.COLUMN_MISSING}: Configured column '{self.column_name}' "
                f"does not exist in dataset view '{context.view_name}'."
            )

    def execute(self, context: QualityGateExecutionContext) -> CheckResult:
        execution_start_time = perf_counter()
        null_count_query = (
            f"SELECT COUNT(*) "
            f'FROM "{context.view_name}" '
            f'WHERE "{self.column_name}" IS NULL'
        )

        try:
            query_result = context.con.execute(null_count_query).fetchone()
            if query_result is None:
                raise CheckExecutionError("Null-count query returned no result.")
            null_count = query_result[0]
            if not isinstance(null_count, int):
                raise CheckExecutionError("Unexpected result type returned from query.")
        except Exception as exc:
            if isinstance(exc, CheckExecutionError):
                raise
            raise CheckExecutionError(
                f"Failed to execute null-count validation for column '{self.column_name}'."
            ) from exc

        passed = null_count <= self.max_allowed_nulls
        status = CheckStatus.PASSED if passed else CheckStatus.FAILED
        failure_reason = None if passed else ReasonCode.NULL_THRESHOLD_EXCEEDED
        result_message = (
            f"Column '{self.column_name}' contains {null_count} NULL values "
            f"(allowed <= {self.max_allowed_nulls})."
        )
        duration_ms = max(0, int((perf_counter() - execution_start_time) * 1000))

        return CheckResult(
            check_name=self.name,
            check_type="null_count",
            severity=self.severity,
            status=status,
            reason_code=failure_reason,
            message=result_message,
            metrics={
                "null_count": null_count,
                "max_allowed_nulls": self.max_allowed_nulls,
            },
            duration_ms=duration_ms,
        )


class UniqueCountCheck(BaseCheck):
    """Validates that duplicate values in specified columns do not exceed a threshold."""

    def __init__(
        self,
        name: str,
        severity: Severity,
        column_names: list[str],
        max_allowed_duplicates: int = 0,
    ) -> None:
        super().__init__(name, severity)
        if not column_names:
            raise CheckConfigurationError("column_names list must not be empty.")
        for col in column_names:
            if not col or not col.strip():
                raise CheckConfigurationError(
                    "Column names within list must not be empty."
                )
        if max_allowed_duplicates < 0:
            raise CheckConfigurationError(
                "max_allowed_duplicates must be non-negative."
            )

        self.column_names = column_names
        self.max_allowed_duplicates = max_allowed_duplicates

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        validate_sql_identifier(context.view_name, "view name")
        for col in self.column_names:
            validate_sql_identifier(col, "column name")

        column_lookup_query = (
            "SELECT column_name FROM information_schema.columns WHERE table_name = ?"
        )
        column_rows = context.con.execute(
            column_lookup_query, [context.view_name]
        ).fetchall()
        available_columns = {row[0] for row in column_rows}

        for col in self.column_names:
            if col not in available_columns:
                raise CheckValidationError(
                    f"{ReasonCode.COLUMN_MISSING}: Column '{col}' does not exist in dataset view '{context.view_name}'."
                )

    def execute(self, context: QualityGateExecutionContext) -> CheckResult:
        execution_start_time = perf_counter()
        cols_quoted = ", ".join(f'"{col}"' for col in self.column_names)

        # Calculate duplicate count via total rows minus distinct rows
        query = (
            f'SELECT (SELECT COUNT(*) FROM "{context.view_name}") - '
            f'(SELECT COUNT(*) FROM (SELECT DISTINCT {cols_quoted} FROM "{context.view_name}"))'
        )

        try:
            query_result = context.con.execute(query).fetchone()
            if query_result is None:
                raise CheckExecutionError("Duplicate-count query returned no result.")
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
            f"Columns {self.column_names} contain {duplicate_count} duplicate records "
            f"(allowed <= {self.max_allowed_duplicates})."
        )
        duration_ms = max(0, int((perf_counter() - execution_start_time) * 1000))

        return CheckResult(
            check_name=self.name,
            check_type="unique_count",
            severity=self.severity,
            status=status,
            reason_code=failure_reason,
            message=result_message,
            metrics={
                "duplicate_count": duplicate_count,
                "max_allowed_duplicates": self.max_allowed_duplicates,
            },
            duration_ms=duration_ms,
        )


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

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        validate_sql_identifier(context.view_name, "view name")

    def execute(self, context: QualityGateExecutionContext) -> CheckResult:
        execution_start_time = perf_counter()
        query = f'SELECT COUNT(*) FROM "{context.view_name}"'

        try:
            query_result = context.con.execute(query).fetchone()
            if query_result is None:
                raise CheckExecutionError("Row count query returned no result.")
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
        failure_reason = None if passed else ReasonCode.SCHEMA_CHANGED
        result_message = (
            f"Dataset row count is {row_count} "
            f"(expected bounds: min={self.min_rows}, max={self.max_rows})."
        )
        duration_ms = max(0, int((perf_counter() - execution_start_time) * 1000))

        return CheckResult(
            check_name=self.name,
            check_type="row_count",
            severity=self.severity,
            status=status,
            reason_code=failure_reason,
            message=result_message,
            metrics={
                "row_count": row_count,
                "min_rows": self.min_rows,
                "max_rows": self.max_rows,
            },
            duration_ms=duration_ms,
        )
