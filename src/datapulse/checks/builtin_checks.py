"""Built-in validation checks for DataPulse.

Provides concrete implementations of foundational structural checks adhering
to the canonical BaseCheck lifecycle contract (from_spec -> pre_check -> run_check -> post_check).
"""

from __future__ import annotations

from typing import Annotated, Any, Self

from pydantic import Field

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
from datapulse.core.common import (
    CheckStatus,
    ColumnName,
    ReasonCode,
    Severity,
)
from datapulse.core.sql_utils import (
    quote_column,
    quote_relation,
)
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import (
    CheckSpec,
    RowCountCheckSpec,
    UniqueCheckSpec,
)


class UniqueCountCheck(BaseCheck):
    """Validates that duplicate values across specified columns do not exceed a threshold."""

    def __init__(
        self,
        name: str,
        severity: Severity,
        columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)],
        max_allowed_duplicates: int = 0,
    ) -> None:
        super().__init__(name, severity)
        if not columns:
            raise CheckConfigurationError("column list must not be empty.")

        cleaned_columns: list[str] = []

        for col in columns:
            if not col or not col.strip():
                raise CheckConfigurationError(
                    "Column names within list must not be empty."
                )
            cleaned_columns.append(col.strip())

        try:
            validate_non_negative_int(
                max_allowed_duplicates,
                field_name="max_allowed_duplicates",
            )
        except ValueError as exc:
            raise CheckConfigurationError(str(exc)) from exc

        if max_allowed_duplicates < 0:
            raise CheckConfigurationError(
                "max_allowed_duplicates must be non-negative."
            )

        self.columns = tuple(cleaned_columns)
        self.max_allowed_duplicates = max_allowed_duplicates

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        """Bind a strongly typed UniqueCheckSpec into a UniqueCountCheck instance."""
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

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        """Stage 1: Validate all target identifiers and verify columns exist in catalog."""
        try:
            validate_non_negative_int(
                self.max_allowed_duplicates,
                field_name="max_allowed_duplicates",
            )
        except ValueError as exc:
            raise CheckConfigurationError(str(exc)) from exc

        for col in self.columns:
            quote_column(col)

        available_columns = context.get_table_columns()
        for col in self.columns:
            if col not in available_columns:
                raise CheckValidationError(
                    f"{ReasonCode.COLUMN_MISSING}: Column '{col}' "
                    f"does not exist in dataset view '{context.view_name}'."
                )

    def run_check(
        self, context: QualityGateExecutionContext
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Stage 2: Execute duplicate-count query and return raw outcome tuple."""
        try:
            validate_non_negative_int(
                self.max_allowed_duplicates,
                field_name="max_allowed_duplicates",
            )
        except ValueError as exc:
            raise CheckConfigurationError(str(exc)) from exc

        relation_sql = quote_relation(context.view_name)
        cols_quoted = ", ".join(quote_column(col) for col in self.columns)
        query = (
            f"SELECT (SELECT COUNT(*) FROM {relation_sql}) - "
            f"(SELECT COUNT(*) FROM (SELECT DISTINCT {cols_quoted} FROM {relation_sql}))"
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
        except Exception as exc:
            if isinstance(exc, CheckExecutionError):
                raise
            raise CheckExecutionError(
                "Failed to execute duplicate count query."
            ) from exc

        passed = duplicate_count <= self.max_allowed_duplicates
        status = CheckStatus.PASSED if passed else CheckStatus.FAILED
        failure_reason = None if passed else ReasonCode.DUPLICATES_FOUND
        result_message = (
            f"Dataset has {duplicate_count} duplicate rows across columns {self.columns} "
            f"(maximum allowed: {self.max_allowed_duplicates})."
        )
        metrics = {
            "duplicate_count": duplicate_count,
            "max_allowed_duplicates": self.max_allowed_duplicates,
            "columns": list(self.columns),
        }

        return status, failure_reason, result_message, metrics

    def post_check(
        self,
        context: QualityGateExecutionContext,
        result: CheckResult,
    ) -> CheckResult:
        """Stage 3: Enrich uniqueness result with target metadata and execution context."""
        enriched_metrics = dict(result.metrics)
        enriched_metrics["checked_column_count"] = len(self.columns)
        enriched_metrics["dialect"] = context.dialect
        return result.model_copy(update={"metrics": enriched_metrics})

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

        try:
            validate_row_bounds(min_rows, max_rows)
        except ValueError as exc:
            raise CheckConfigurationError(str(exc)) from exc

        self.min_rows = min_rows
        self.max_rows = max_rows

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        """Bind a strongly typed RowCountCheckSpec into a RowCountCheck instance."""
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
        """Stage 1: Verify view identifier safety and confirm view exists in DuckDB catalog."""
        try:
            validate_row_bounds(self.min_rows, self.max_rows)
        except ValueError as exc:
            raise CheckConfigurationError(str(exc)) from exc
        context.get_table_columns()

    def run_check(
        self, context: QualityGateExecutionContext
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Stage 2: Execute row count query and return raw outcome tuple."""
        try:
            validate_row_bounds(self.min_rows, self.max_rows)
        except ValueError as exc:
            raise CheckConfigurationError(str(exc)) from exc

        relation_sql = quote_relation(context.view_name)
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
        except Exception as exc:
            if isinstance(exc, CheckExecutionError):
                raise
            raise CheckExecutionError("Failed to execute row count query.") from exc

        below_minimum = self.min_rows is not None and row_count < self.min_rows
        above_maximum = self.max_rows is not None and row_count > self.max_rows
        passed = not below_minimum and not above_maximum

        status = CheckStatus.PASSED if passed else CheckStatus.FAILED
        if below_minimum:
            failure_reason = ReasonCode.ROW_COUNT_OUT_OF_BOUNDS
        elif above_maximum:
            failure_reason = ReasonCode.ROW_COUNT_OUT_OF_BOUNDS
        else:
            failure_reason = None

        bounds = f"[{self.min_rows if self.min_rows is not None else '-'}, "
        bounds += f"{self.max_rows if self.max_rows is not None else '-'}]"
        result_message = f"Dataset has {row_count} rows (acceptable range: {bounds})."
        metrics = {
            "row_count": row_count,
            "min_rows": self.min_rows,
            "max_rows": self.max_rows,
        }

        return status, failure_reason, result_message, metrics
