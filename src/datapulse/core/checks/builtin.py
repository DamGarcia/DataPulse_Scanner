"""
Null Count Validation Check

Architectural Role:
    Data quality validation component executed within the DataPulse
    validation framework.

Responsibilities:
    - Verify that a configured column exists in the target dataset.
    - Measure the number of NULL values in the column.
    - Evaluate the result against a configured threshold.
    - Return a standardized CheckResult consumed by downstream
      reporting and orchestration components.

Security Considerations:
    - SQL identifiers cannot be parameterized in DuckDB.
    - Table and column names are therefore validated against a
      strict identifier pattern before query generation.
    - Validation prevents malformed identifiers from being used
      in dynamically constructed SQL statements.

Dependencies:
    - DuckDB execution context
    - BaseCheck lifecycle
    - DataPulse result models
"""

from __future__ import annotations

import logging
import re
from time import perf_counter

from src.datapulse.core.checks.base_validation_check import BaseCheck
from src.datapulse.core.models.common import (
    CheckStatus,
    ReasonCode,
    Severity,
)
from src.datapulse.core.models.results import CheckResult
from src.datapulse.engine.runtime_execution_context import ExecutionContext

logger = logging.getLogger(__name__)

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ValidationConfigurationError(ValueError):
    """
    Raised when a validation check is configured with invalid settings.
    """


class ColumnMissingError(ValueError):
    """
    Raised when the configured column is not present in the dataset.
    """


class CheckExecutionError(RuntimeError):
    """
    Raised when a validation check cannot be executed successfully.
    """


class NullCountCheck(BaseCheck):
    """
    Validates that the number of NULL values in a dataset column does
    not exceed a configured threshold.

    This check is commonly used to enforce data completeness
    requirements for critical business attributes.

    Relationship:
        Inherits from BaseCheck and participates in the standard
        validation lifecycle:

        pre_check() -> execute()
    """

    def __init__(
        self,
        name: str,
        severity: Severity,
        column_name: str,
        max_allowed_nulls: int = 0,
    ) -> None:
        """
        Initialize a null-count validation check.

        Args:
            name:
                Logical name of the check.

            severity:
                Severity assigned to failures.

            column_name:
                Dataset column to validate.

            max_allowed_nulls:
                Maximum permitted number of NULL values.

        Raises:
            ValidationConfigurationError:
                If configuration values are invalid.
        """
        super().__init__(name, severity)

        self._validate_configuration(
            column_name=column_name,
            max_allowed_nulls=max_allowed_nulls,
        )

        self.column_name = column_name
        self.max_allowed_nulls = max_allowed_nulls

    @staticmethod
    def _validate_configuration(
        column_name: str,
        max_allowed_nulls: int,
    ) -> None:
        """
        Validate constructor arguments early so configuration
        errors are detected before execution.

        Args:
            column_name:
                Target column name.

            max_allowed_nulls:
                Allowed NULL threshold.

        Raises:
            ValidationConfigurationError:
                When configuration values are invalid.
        """
        if not column_name or not column_name.strip():
            raise ValidationConfigurationError(
                "column_name must not be empty."
            )

        if max_allowed_nulls < 0:
            raise ValidationConfigurationError(
                "max_allowed_nulls must be non-negative."
            )

    @staticmethod
    def _validate_identifier(identifier: str, identifier_type: str) -> None:
        """
        Validate SQL identifiers used in dynamically generated queries.

        DuckDB does not support parameterization of identifiers,
        therefore validation is required before query construction.

        Args:
            identifier:
                Table or column name.

            identifier_type:
                Human-readable identifier category.

        Raises:
            ValidationConfigurationError:
                If the identifier contains unsafe characters.
        """
        if not _IDENTIFIER_PATTERN.fullmatch(identifier):
            raise ValidationConfigurationError(
                f"Invalid {identifier_type}: '{identifier}'."
            )

    def pre_check(self, context: ExecutionContext) -> None:
        """
        Verify that the configured column exists in the dataset.

        Args:
            context:
                Runtime execution context.

        Raises:
            ColumnMissingError:
                If the target column does not exist.
        """
        self._validate_identifier(
            context.view_name,
            "view name",
        )

        self._validate_identifier(
            self.column_name,
            "column name",
        )

        column_lookup_query = (
            "SELECT column_name "
            "FROM information_schema.columns "
            "WHERE table_name = ?"
        )

        column_rows = (
            context.con.execute(
                column_lookup_query,
                [context.view_name],
            ).fetchall()
        )

        available_columns = {
            row[0]
            for row in column_rows
        }

        if self.column_name not in available_columns:
            logger.warning(
                "Configured validation column was not found.",
                extra={
                    "check_name": self.name,
                    "column_name": self.column_name,
                    "view_name": context.view_name,
                },
            )

            raise ColumnMissingError(
                f"{ReasonCode.COLUMN_MISSING}: "
                f"Configured column '{self.column_name}' "
                f"does not exist in dataset."
            )

    def execute(self, context: ExecutionContext) -> CheckResult:
        """
        Execute the null-count validation.

        Args:
            context:
                Runtime execution context.

        Returns:
            Standardized validation result.

        Raises:
            CheckExecutionError:
                If query execution fails or returns an unexpected result.
        """
        execution_start_time = perf_counter()

        logger.info(
            "Starting null-count validation.",
            extra={
                "check_name": self.name,
                "column_name": self.column_name,
                "view_name": context.view_name,
            },
        )

        null_count_query = (
            f'SELECT COUNT(*) '
            f'FROM "{context.view_name}" '
            f'WHERE "{self.column_name}" IS NULL'
        )

        try:
            query_result = (
                context.con.execute(null_count_query)
                .fetchone()
            )

            if query_result is None:
                raise CheckExecutionError(
                    "Null-count query returned no result."
                )

            null_count = query_result[0]

            if not isinstance(null_count, int):
                raise CheckExecutionError(
                    "Unexpected result type returned from query."
                )

        except Exception as exc:
            logger.exception(
                "Null-count validation execution failed.",
                extra={
                    "check_name": self.name,
                    "column_name": self.column_name,
                    "view_name": context.view_name,
                },
            )

            raise CheckExecutionError(
                "Failed to execute null-count validation."
            ) from exc

        check_passed = (
            null_count <= self.max_allowed_nulls
        )

        status = (
            CheckStatus.PASSED
            if check_passed
            else CheckStatus.FAILED
        )

        failure_reason = (
            None
            if check_passed
            else ReasonCode.NULL_THRESHOLD_EXCEEDED
        )

        result_message = (
            f"Column '{self.column_name}' contains "
            f"{null_count} NULL values "
            f"(allowed <= {self.max_allowed_nulls})."
        )

        execution_duration_ms = max(
            0,
            int(
                (perf_counter() - execution_start_time)
                * 1000
            ),
        )

        if check_passed:
            logger.info(
                "Null-count validation passed.",
                extra={
                    "check_name": self.name,
                    "column_name": self.column_name,
                    "null_count": null_count,
                    "threshold": self.max_allowed_nulls,
                    "duration_ms": execution_duration_ms,
                },
            )
        else:
            logger.warning(
                "Null-count threshold exceeded.",
                extra={
                    "check_name": self.name,
                    "column_name": self.column_name,
                    "null_count": null_count,
                    "threshold": self.max_allowed_nulls,
                    "duration_ms": execution_duration_ms,
                },
            )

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
            duration_ms=execution_duration_ms,
        )