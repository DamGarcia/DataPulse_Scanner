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
from datapulse.core.common import CheckStatus, ColumnName, ReasonCode, Severity
from datapulse.core.events import UniqueConstraintEvent, UniqueConstraintLogField
from datapulse.core.sql_utils import quote_column, validate_identifier
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import CheckSpec, UniqueCheckSpec

logger = logging.getLogger(__name__)

_MAX_DUPLICATE_SAMPLES: int = 5


def _validate_columns(columns: Sequence[Any]) -> list[str]:
    """Validate each column with the shared strict rule, surfacing failures as ValueError.

    This check's public contract is ValueError for bad column names, while the
    shared sql_utils helper raises CheckConfigurationError; convert at the boundary.
    """
    try:
        return [validate_identifier(col, kind="column") for col in columns]
    except CheckConfigurationError as exc:
        raise ValueError(sanitize_text(str(exc))) from exc


class SqlUniqueCheck(BaseCheck):
    """Evaluates that target columns or column combinations satisfy uniqueness thresholds."""

    def __init__(
        self,
        columns: Sequence[ColumnName],
        severity: Severity = Severity.CRITICAL,
        name: str = "unique_constraint_check",
        max_allowed_duplicates: int = 0,
    ) -> None:
        super().__init__(name=name, severity=severity)
        if not columns:
            raise ValueError(
                "At least one column must be supplied for uniqueness evaluation."
            )

        validated_columns = _validate_columns(columns)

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
        """Validate target relation, column names, and required column presence."""
        logger.debug(
            UniqueConstraintEvent.EVALUATION_STARTED.value,
            extra=self._build_log_extra(
                context,
                columns=self.columns,
            ),
        )

        context.format_relation()

        # Re-validate: self.columns is a mutable list and may change after __init__.
        _validate_columns(self.columns)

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
        """Execute uniqueness evaluation against the target SQL relation."""
        start_time = time.perf_counter()
        relation_sql = context.format_relation()
        quote_char = "`" if context.dialect == "databricks" else '"'
        quoted_columns = [
            quote_column(col, strict_naming=False, quote_char=quote_char)
            for col in self.columns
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
                error_type=error_type_name(error_cls),
            ),
        )


def error_type_name(error_cls: type[BaseException]) -> str:
    return getattr(error_cls, "__name__", str(error_cls))
