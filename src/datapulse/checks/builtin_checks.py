"""Built-in structural validation checks (`UniqueCountCheck`, `RowCountCheck`)."""

from __future__ import annotations

from typing import Any, Self

from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.check_result import CheckResult
from datapulse.core.check_validation import (
    validate_non_negative_int,
    validate_row_bounds,
)
from datapulse.core.common import CheckStatus, ColumnName, ReasonCode, Severity
from datapulse.core.sql_utils import (
    quote_char_for_dialect,
    quote_column,
    validate_sql_identifier,
)
from datapulse.spec.specifications import CheckSpec, RowCountCheckSpec, UniqueCheckSpec


class UniqueCountCheck(BaseCheck):
    """Validates duplicate row counts across target columns against a threshold."""

    def __init__(
        self,
        name: str,
        columns: tuple[ColumnName, ...],
        severity: Severity = Severity.WARNING,
        max_allowed_duplicates: int = 0,
    ) -> None:
        super().__init__(name, severity)

        if not columns:
            raise CheckConfigurationError("Column list must not be empty.")

        cleaned: list[str] = []

        for col in columns:
            validate_sql_identifier(col)
            normalized = col.strip()

            # Enforce conventional SQL identifier naming.
            quote_column(normalized, strict_naming=True)

            cleaned.append(normalized)

        try:
            validate_non_negative_int(
                max_allowed_duplicates,
                field_name="max_allowed_duplicates",
            )
        except ValueError as exc:
            raise CheckConfigurationError(str(exc)) from exc

        self.columns: tuple[str, ...] = tuple(cleaned)
        self.max_allowed_duplicates: int = max_allowed_duplicates

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        if not isinstance(spec, UniqueCheckSpec):
            raise TypeError(
                f"{cls.__name__} requires UniqueCheckSpec, got {type(spec).__name__}."
            )

        cls._validate_runtime_deps(runtime_deps)

        return cls(
            name=spec.name,
            severity=spec.severity,
            columns=spec.columns,
            max_allowed_duplicates=spec.max_allowed_duplicates,
        )

    def _validated_columns(
        self,
        quote_char: str | None = None,
    ) -> tuple[str, ...]:
        """Validate the current column configuration and return normalized names."""
        if not self.columns:
            raise CheckConfigurationError("Column list must not be empty.")

        validated: list[str] = []

        for col in self.columns:
            validate_sql_identifier(col)
            normalized = col.strip()

            quote_column(
                normalized,
                strict_naming=True,
                **({"quote_char": quote_char} if quote_char is not None else {}),
            )

            validated.append(normalized)

        return tuple(validated)

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        try:
            validate_non_negative_int(
                self.max_allowed_duplicates,
                field_name="max_allowed_duplicates",
            )
        except ValueError as exc:
            raise CheckConfigurationError(str(exc)) from exc

        relation_sql = context.format_relation()
        quote_char = quote_char_for_dialect(context.dialect)

        columns = self._validated_columns(quote_char)

        # Ensure the target relation can be inspected.
        _ = relation_sql
        available_columns = context.get_table_columns()

        for col in columns:
            if col not in available_columns:
                raise CheckValidationError(
                    f"{ReasonCode.COLUMN_MISSING}: Column '{col}' "
                    f"does not exist in dataset view '{context.view_name}'."
                )

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        try:
            validate_non_negative_int(
                self.max_allowed_duplicates,
                field_name="max_allowed_duplicates",
            )
        except ValueError as exc:
            raise CheckConfigurationError(str(exc)) from exc

        relation_sql = context.format_relation()
        quote_char = quote_char_for_dialect(context.dialect)

        columns = self._validated_columns(quote_char)

        cols_quoted = ", ".join(
            quote_column(
                col,
                strict_naming=True,
                quote_char=quote_char,
            )
            for col in columns
        )

        query = (
            f"SELECT (SELECT COUNT(*) FROM {relation_sql}) - "
            f"(SELECT COUNT(*) FROM "
            f"(SELECT DISTINCT {cols_quoted} FROM {relation_sql}))"
        )

        try:
            query_result = context.con.execute(query).fetchone()

            if (
                query_result is None
                or not isinstance(query_result[0], int)
                or isinstance(query_result[0], bool)
                or query_result[0] < 0
            ):
                raise CheckExecutionError(
                    "Duplicate count query returned an invalid result."
                )

            duplicate_count = query_result[0]

        except CheckExecutionError:
            raise
        except Exception as exc:
            raise CheckExecutionError(
                "Failed to execute duplicate count query."
            ) from exc

        passed = duplicate_count <= self.max_allowed_duplicates

        status = CheckStatus.PASSED if passed else CheckStatus.FAILED
        reason = None if passed else ReasonCode.DUPLICATES_FOUND

        message = (
            f"Dataset has {duplicate_count} duplicate rows across "
            f"columns {columns} "
            f"(maximum allowed: {self.max_allowed_duplicates})."
        )

        metrics = {
            "duplicate_count": duplicate_count,
            "max_allowed_duplicates": self.max_allowed_duplicates,
            "columns": list(columns),
        }

        return status, reason, message, metrics

    def post_check(
        self,
        context: QualityGateExecutionContext,
        result: CheckResult,
    ) -> CheckResult:
        enriched_metrics = dict(result.metrics)
        enriched_metrics["checked_column_count"] = len(self.columns)
        enriched_metrics["dialect"] = context.dialect

        return result.model_copy(update={"metrics": enriched_metrics})


class RowCountCheck(BaseCheck):
    """Validates that total dataset row count falls within configured bounds."""

    def __init__(
        self,
        name: str,
        severity: Severity = Severity.CRITICAL,
        min_rows: int | None = None,
        max_rows: int | None = None,
    ) -> None:
        super().__init__(name, severity)
        try:
            validate_row_bounds(min_rows, max_rows)
        except ValueError as exc:
            raise CheckConfigurationError(str(exc)) from exc
        self.min_rows = min_rows
        self.max_rows = max_rows

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        if not isinstance(spec, RowCountCheckSpec):
            raise TypeError(
                f"{cls.__name__} requires RowCountCheckSpec, got {type(spec).__name__}."
            )
        cls._validate_runtime_deps(runtime_deps)
        return cls(
            name=spec.name,
            severity=spec.severity,
            min_rows=spec.min_rows,
            max_rows=spec.max_rows,
        )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        try:
            validate_row_bounds(self.min_rows, self.max_rows)
        except ValueError as exc:
            raise CheckConfigurationError(str(exc)) from exc
        context.format_relation()
        context.get_table_columns()

    def run_check(
        self, context: QualityGateExecutionContext
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        try:
            validate_row_bounds(self.min_rows, self.max_rows)
        except ValueError as exc:
            raise CheckConfigurationError(str(exc)) from exc

        relation_sql = context.format_relation()
        query = f"SELECT COUNT(*) FROM {relation_sql}"

        try:
            query_result = context.con.execute(query).fetchone()
            if (
                query_result is None
                or not isinstance(query_result[0], int)
                or isinstance(query_result[0], bool)
            ):
                raise CheckExecutionError("Row count query returned an invalid result.")
            row_count = query_result[0]
        except CheckExecutionError:
            raise
        except Exception as exc:
            raise CheckExecutionError("Failed to execute row count query.") from exc

        below_min = self.min_rows is not None and row_count < self.min_rows
        above_max = self.max_rows is not None and row_count > self.max_rows
        passed = not below_min and not above_max

        status = CheckStatus.PASSED if passed else CheckStatus.FAILED
        reason = ReasonCode.ROW_COUNT_OUT_OF_BOUNDS if not passed else None
        low = str(self.min_rows) if self.min_rows is not None else "-"
        hi = str(self.max_rows) if self.max_rows is not None else "-"
        message = f"Dataset has {row_count} rows (acceptable range: [{low}, {hi}])."
        metrics = {
            "row_count": row_count,
            "min_rows": self.min_rows,
            "max_rows": self.max_rows,
        }
        return status, reason, message, metrics
