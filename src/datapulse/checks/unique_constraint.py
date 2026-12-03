"""Evaluates uniqueness constraints across SQL engines using distinct aggregate counts."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any, Self

from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.check_telemetry import sanitize_text, to_json_value
from datapulse.core.check_validation import validate_non_negative_int
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.core.domain_patterns import IDENTIFIER_PATTERN
from datapulse.core.events import UniqueConstraintEvent, UniqueConstraintLogField
from datapulse.core.sql_utils import quote_column
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import CheckSpec, UniqueCheckSpec

logger = logging.getLogger(__name__)

_MAX_DUPLICATE_SAMPLES: int = 5


class SqlUniqueCheck(BaseCheck):
    """Evaluates that target columns or column combinations satisfy uniqueness thresholds.

    Executes SQL pushdown queries via ``QualityGateExecutionContext`` so the same
    evaluator runs against local DuckDB views and Databricks Unity Catalog relations
    while honoring ``max_allowed_duplicates`` and emitting structured telemetry events.
    """

    def __init__(
        self,
        columns: Sequence[str],
        severity: Severity = Severity.CRITICAL,
        name: str = "unique_constraint_check",
        max_allowed_duplicates: int = 0,
    ) -> None:
        """Initialize and validate uniqueness check parameters.

        Args:
            columns: Non-empty sequence of target column names to evaluate.
            severity: Business impact severity when a check fails.
            name: Check name used for reporting and audit records.
            max_allowed_duplicates: Maximum permitted duplicate records before failing.

        Raises:
            ValueError: If ``columns`` is empty or any column identifier is invalid.
            CheckConfigurationError: If ``max_allowed_duplicates`` is negative or non-integer.
        """
        super().__init__(name=name, severity=severity)
        if not columns:
            raise ValueError(
                "At least one column must be supplied for uniqueness evaluation."
            )

        # Validate column identifiers up front so malformed specs fail fast at construction
        validated_columns: list[str] = []
        for col in columns:
            validated_columns.append(self._validate_identifier(col))

        try:
            validated_max_dups = validate_non_negative_int(
                max_allowed_duplicates,
                field_name="max_allowed_duplicates",
            )
        except ValueError as exc:
            raise CheckConfigurationError(sanitize_text(str(exc))) from exc

        self.columns: list[str] = validated_columns
        self.max_allowed_duplicates: int = validated_max_dups

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        """Instantiate ``SqlUniqueCheck`` from a validated ``UniqueCheckSpec``."""
        cls._validate_runtime_deps(runtime_deps, allowed_keys=frozenset())
        if not isinstance(spec, UniqueCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects UniqueCheckSpec, got {type(spec).__name__}."
            )
        return cls(
            name=spec.name,
            severity=spec.severity,
            columns=spec.columns,
            max_allowed_duplicates=spec.max_allowed_duplicates,
        )

    def pre_check(
        self,
        context: QualityGateExecutionContext,
    ) -> None:
        """Validate target relation, identifier syntax, and required column presence.

        Args:
            context: Active execution context holding engine, dialect, and relation info.

        Raises:
            ValueError: If a column identifier violates identifier syntax rules.
            CheckConfigurationError: If the target relation identifier is invalid.
            CheckValidationError: If any target column is missing from the relation schema.
            CheckExecutionError: If catalog/schema inspection fails.
        """
        logger.debug(
            UniqueConstraintEvent.EVALUATION_STARTED.value,
            extra=self._build_log_extra(
                context,
                columns=self.columns,
            ),
        )

        # Validate relation syntax via context (raises CheckConfigurationError if malformed)
        context.format_relation()

        # Re-check column identifiers in case `self.columns` was mutated after __init__
        for col in self.columns:
            self._validate_identifier(col)

        # Verify all requested columns exist before running aggregate scans
        available_columns = context.get_table_columns()
        missing_columns = [col for col in self.columns if col not in available_columns]
        if missing_columns:
            logger.warning(
                UniqueConstraintEvent.COLUMN_NOT_FOUND.value,
                extra=self._build_log_extra(
                    context,
                    columns=missing_columns,
                ),
            )
            raise CheckValidationError(
                sanitize_text(
                    f"Target column(s) {missing_columns} not found in relation "
                    f"'{context.virtual_table_identifier}'."
                ),
                details={
                    UniqueConstraintLogField.COLUMNS.value: list(missing_columns),
                    UniqueConstraintLogField.RELATION.value: context.virtual_table_identifier,
                    UniqueConstraintLogField.DIALECT.value: context.dialect,
                },
            )

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Execute uniqueness evaluation against the target SQL relation.

        Args:
            context: Active execution context providing SQL execution and quoting helpers.

        Returns:
            Standard 4-tuple of ``(status, reason_code, message, metrics)``.

        Raises:
            CheckExecutionError: If SQL execution fails or returns malformed/empty results.
        """
        start_time = time.perf_counter()
        relation_sql = context.format_relation()
        quote_char = "`" if context.dialect == "databricks" else '"'
        quoted_columns = [
            quote_column(col, quote_char=quote_char) for col in self.columns
        ]
        columns_csv = ", ".join(quoted_columns)
        columns_label = sanitize_text(", ".join(self.columns))

        aggregate_query = f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT ({columns_csv})) AS distinct_rows
        FROM {relation_sql}
        """

        try:
            cursor = context.engine.execute(aggregate_query)
            result_row = cursor.fetchone() if hasattr(cursor, "fetchone") else None
        except CheckExecutionError as exc:
            self._log_query_failed(context, start_time, CheckExecutionError)
            if not exc.details:
                exc.details = {
                    UniqueConstraintLogField.COLUMNS.value: list(self.columns),
                    UniqueConstraintLogField.RELATION.value: context.virtual_table_identifier,
                    UniqueConstraintLogField.DIALECT.value: context.dialect,
                }
            raise
        except Exception as exc:
            self._log_query_failed(context, start_time, type(exc))
            raise CheckExecutionError(
                sanitize_text(
                    f"Failed to execute uniqueness aggregate query on relation "
                    f"'{context.virtual_table_identifier}'. Cause: {exc}"
                ),
                details={
                    UniqueConstraintLogField.COLUMNS.value: list(self.columns),
                    UniqueConstraintLogField.RELATION.value: context.virtual_table_identifier,
                    UniqueConstraintLogField.DIALECT.value: context.dialect,
                },
            ) from exc

        if result_row is None or len(result_row) < 2:
            self._log_query_failed(context, start_time, CheckExecutionError)
            raise CheckExecutionError(
                sanitize_text(
                    f"Uniqueness query on relation '{context.virtual_table_identifier}' "
                    "returned an empty or incomplete result row."
                ),
                details={
                    UniqueConstraintLogField.COLUMNS.value: list(self.columns),
                    UniqueConstraintLogField.RELATION.value: context.virtual_table_identifier,
                    UniqueConstraintLogField.DIALECT.value: context.dialect,
                },
            )

        total_rows, distinct_rows = result_row[0], result_row[1]
        if total_rows is None or distinct_rows is None:
            self._log_query_failed(context, start_time, CheckExecutionError)
            raise CheckExecutionError(
                sanitize_text(
                    f"Uniqueness query on relation '{context.virtual_table_identifier}' "
                    "returned NULL aggregate counts."
                ),
                details={
                    UniqueConstraintLogField.COLUMNS.value: list(self.columns),
                    UniqueConstraintLogField.RELATION.value: context.virtual_table_identifier,
                    UniqueConstraintLogField.DIALECT.value: context.dialect,
                },
            )

        duplicate_count = int(total_rows) - int(distinct_rows)
        elapsed_ms = max(0, round((time.perf_counter() - start_time) * 1000))

        if duplicate_count <= self.max_allowed_duplicates:
            logger.info(
                UniqueConstraintEvent.EVALUATION_COMPLETED.value,
                extra=self._build_log_extra(
                    context,
                    columns=self.columns,
                    total_rows=int(total_rows),
                    distinct_rows=int(distinct_rows),
                    duplicate_count=duplicate_count,
                    max_allowed_duplicates=self.max_allowed_duplicates,
                    duration_ms=elapsed_ms,
                ),
            )
            return (
                CheckStatus.PASSED,
                None,
                sanitize_text(
                    f"Columns ({columns_label}) satisfy uniqueness within threshold "
                    f"({duplicate_count} duplicate(s); max allowed: {self.max_allowed_duplicates})."
                ),
                {
                    "total_rows": int(total_rows),
                    "distinct_rows": int(distinct_rows),
                    "duplicate_count": duplicate_count,
                    "max_allowed_duplicates": self.max_allowed_duplicates,
                },
            )

        # Fetch limited duplicate group samples for diagnostic inspection
        sample_query = f"""
        SELECT {columns_csv}, COUNT(*) AS duplicate_occurrences
        FROM {relation_sql}
        GROUP BY {columns_csv}
        HAVING COUNT(*) > 1
        LIMIT {_MAX_DUPLICATE_SAMPLES}
        """

        try:
            sample_df = context.execute_sql_query(sample_query)
        except Exception as exc:
            self._log_query_failed(context, start_time, type(exc))
            raise CheckExecutionError(
                sanitize_text(
                    f"Failed to retrieve duplicate samples on relation "
                    f"'{context.virtual_table_identifier}'. Cause: {exc}"
                ),
                details={
                    UniqueConstraintLogField.COLUMNS.value: list(self.columns),
                    UniqueConstraintLogField.RELATION.value: context.virtual_table_identifier,
                    UniqueConstraintLogField.DIALECT.value: context.dialect,
                    UniqueConstraintLogField.DUPLICATE_COUNT.value: duplicate_count,
                    UniqueConstraintLogField.MAX_ALLOWED_DUPLICATES.value: (
                        self.max_allowed_duplicates
                    ),
                },
            ) from exc

        duplicate_samples: list[dict[str, Any]] = [
            {str(key): value for key, value in row.items()}
            for row in sample_df.to_dict(orient="records")
        ]

        logger.warning(
            UniqueConstraintEvent.DUPLICATES_DETECTED.value,
            extra=self._build_log_extra(
                context,
                columns=self.columns,
                total_rows=int(total_rows),
                distinct_rows=int(distinct_rows),
                duplicate_count=duplicate_count,
                max_allowed_duplicates=self.max_allowed_duplicates,
                sample_count=len(duplicate_samples),
                duration_ms=elapsed_ms,
            ),
        )
        logger.info(
            UniqueConstraintEvent.EVALUATION_COMPLETED.value,
            extra=self._build_log_extra(
                context,
                columns=self.columns,
                total_rows=int(total_rows),
                distinct_rows=int(distinct_rows),
                duplicate_count=duplicate_count,
                max_allowed_duplicates=self.max_allowed_duplicates,
                duration_ms=elapsed_ms,
            ),
        )

        metrics: dict[str, Any] = {
            "total_rows": int(total_rows),
            "distinct_rows": int(distinct_rows),
            "duplicate_count": duplicate_count,
            "max_allowed_duplicates": self.max_allowed_duplicates,
            "duplicate_samples": duplicate_samples,
        }
        return (
            CheckStatus.FAILED,
            ReasonCode.DUPLICATES_FOUND,
            sanitize_text(
                f"Detected {duplicate_count} duplicate record(s) on columns ({columns_label}) "
                f"(exceeds max_allowed_duplicates={self.max_allowed_duplicates})."
            ),
            metrics,
        )

    def _build_log_extra(
        self,
        context: QualityGateExecutionContext,
        *,
        columns: Sequence[str] | None = None,
        total_rows: int | None = None,
        distinct_rows: int | None = None,
        duplicate_count: int | None = None,
        max_allowed_duplicates: int | None = None,
        sample_count: int | None = None,
        duration_ms: int | None = None,
        error_type: str | None = None,
    ) -> dict[str, Any]:
        """Build a JSON-safe, sanitized logging ``extra`` payload."""
        raw_extra: dict[str, Any] = {
            UniqueConstraintLogField.CHECK_NAME.value: self.name,
            UniqueConstraintLogField.RELATION.value: context.virtual_table_identifier,
            UniqueConstraintLogField.DIALECT.value: context.dialect,
        }
        if columns is not None:
            raw_extra[UniqueConstraintLogField.COLUMNS.value] = list(columns)
        if total_rows is not None:
            raw_extra[UniqueConstraintLogField.TOTAL_ROWS.value] = total_rows
        if distinct_rows is not None:
            raw_extra[UniqueConstraintLogField.DISTINCT_ROWS.value] = distinct_rows
        if duplicate_count is not None:
            raw_extra[UniqueConstraintLogField.DUPLICATE_COUNT.value] = duplicate_count
        if max_allowed_duplicates is not None:
            raw_extra[UniqueConstraintLogField.MAX_ALLOWED_DUPLICATES.value] = (
                max_allowed_duplicates
            )
        if sample_count is not None:
            raw_extra[UniqueConstraintLogField.SAMPLE_COUNT.value] = sample_count
        if duration_ms is not None:
            raw_extra[UniqueConstraintLogField.DURATION_MS.value] = duration_ms
        if error_type is not None:
            raw_extra[UniqueConstraintLogField.ERROR_TYPE.value] = error_type

        return {
            sanitize_text(str(key), max_len=256): to_json_value(value)
            for key, value in raw_extra.items()
        }

    def _log_query_failed(
        self,
        context: QualityGateExecutionContext,
        start_time: float,
        error_cls: type[BaseException],
    ) -> None:
        """Emit a structured query failure event without exposing raw data."""
        elapsed_ms = max(0, round((time.perf_counter() - start_time) * 1000))
        logger.error(
            UniqueConstraintEvent.QUERY_FAILED.value,
            extra=self._build_log_extra(
                context,
                columns=self.columns,
                duration_ms=elapsed_ms,
                error_type=error_cls.__name__,
            ),
        )

    @staticmethod
    def _validate_identifier(identifier: str) -> str:
        """Validate that a column/identifier matches the shared DataPulse identifier pattern.

        Args:
            identifier: Candidate identifier string.

        Returns:
            The validated identifier string.

        Raises:
            ValueError: If ``identifier`` is empty or contains disallowed characters.
        """
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("SQL identifier must be a non-empty string.")
        if not IDENTIFIER_PATTERN.fullmatch(identifier):
            raise ValueError(
                sanitize_text(
                    f"Invalid SQL identifier: '{identifier}'. "
                    "Only alphanumeric characters and underscores are permitted."
                )
            )
        return identifier
