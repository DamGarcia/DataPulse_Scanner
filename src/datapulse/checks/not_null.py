"""SQL-based quality gate validating column null ratios against a threshold."""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from typing import Any, Self

from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
)
from datapulse.core.check_validation import normalize_column_selection
from datapulse.core.common import CheckStatus, ColumnName, ReasonCode, Severity
from datapulse.core.sql_utils import (
    quote_char_for_dialect,
    quote_column,
    validate_identifier,
)
from datapulse.spec.specifications import CheckSpec, NotNullCheckSpec


def _is_strict_int(value: Any) -> bool:
    # numbers.Integral covers int and numpy integers (registered ABC) without
    # trusting class names; bool subclasses int, so it is excluded explicitly.
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _validate_threshold(max_null_ratio: Any) -> float:
    message = "max_null_ratio must be a finite numeric value between 0.0 and 1.0."
    if isinstance(max_null_ratio, bool) or not isinstance(max_null_ratio, (int, float)):
        raise CheckConfigurationError(message)
    try:
        value = float(max_null_ratio)
    except OverflowError as exc:  # e.g. 10**400 is a valid int but not a valid float
        raise CheckConfigurationError(message) from exc
    if not math.isfinite(value):
        raise CheckConfigurationError(message)
    if not 0.0 <= value <= 1.0:
        raise CheckConfigurationError("max_null_ratio must be between 0.0 and 1.0.")
    return value


def _normalize_columns(columns: ColumnName | Sequence[ColumnName]) -> tuple[str, ...]:
    if isinstance(columns, str):
        raw_cols: list[Any] = [columns]
    elif isinstance(columns, Sequence) and not isinstance(columns, (bytes, bytearray)):
        raw_cols = list(columns)
    else:
        raise CheckConfigurationError(
            "columns must be a column name string or a sequence of column name strings."
        )

    if not raw_cols:
        raise CheckConfigurationError(
            "At least one column must be supplied for not-null evaluation."
        )

    cleaned: list[str] = []
    for col in raw_cols:
        if not isinstance(col, str):
            raise CheckConfigurationError(
                f"Column names must be strings, got {type(col).__name__}."
            )
        stripped = col.strip()
        # Strict naming is a security boundary: names are interpolated into SQL,
        # so only [A-Za-z_][A-Za-z0-9_]* may pass.
        validate_identifier(stripped, kind="column", strict_naming=True)
        cleaned.append(stripped)

    return tuple(dict.fromkeys(cleaned))


def _coerce_strict_int(value: Any, *, field_name: str) -> int:
    if value is None or not _is_strict_int(value):
        raise CheckExecutionError(
            f"Invalid aggregate value for '{field_name}': "
            f"expected integer, got {type(value).__name__}."
        )
    return int(value)


def _extract_single_row(cursor: Any, expected_columns: list[str]) -> dict[str, Any]:
    if cursor is None:
        raise CheckExecutionError("Aggregate query returned no result.")

    if hasattr(cursor, "df"):
        df = cursor.df()
        if df is None or getattr(df, "empty", True):
            raise CheckExecutionError("Aggregate query returned no result.")
        if len(df) != 1:
            raise CheckExecutionError(
                f"Aggregate query returned {len(df)} rows; expected exactly 1 row."
            )
        missing_cols = [col for col in expected_columns if col not in df.columns]
        if missing_cols:
            raise CheckExecutionError(
                f"Aggregate query result missing expected columns: {missing_cols}."
            )
        row = df.iloc[0]
        return {col: row[col] for col in expected_columns}

    if not hasattr(cursor, "fetchall"):
        raise CheckExecutionError(
            "Query result object does not support .df() or .fetchall()."
        )

    rows = cursor.fetchall()
    if not rows:
        raise CheckExecutionError("Aggregate query returned no result.")
    if len(rows) != 1:
        raise CheckExecutionError(
            f"Aggregate query returned {len(rows)} rows; expected exactly 1 row."
        )

    row_values = rows[0]
    if not isinstance(row_values, Sequence) or isinstance(
        row_values, (str, bytes, bytearray)
    ):
        raise CheckExecutionError("Aggregate query row is not a sequence of values.")

    description = getattr(cursor, "description", None)
    if description:
        col_names = [desc[0] for desc in description]
        missing_cols = [col for col in expected_columns if col not in col_names]
        if missing_cols:
            raise CheckExecutionError(
                f"Aggregate query result missing expected columns: {missing_cols}."
            )
        row_map = dict(zip(col_names, row_values))
        return {col: row_map[col] for col in expected_columns}

    if len(row_values) != len(expected_columns):
        raise CheckExecutionError(
            f"Aggregate query returned {len(row_values)} columns; expected {len(expected_columns)}."
        )
    return dict(zip(expected_columns, row_values, strict=True))


class NotNullCheck(BaseCheck):
    """Validates column null ratios against a configured threshold via SQL."""

    def __init__(
        self,
        name: str = "not_null_aggregate_check",
        severity: Severity = Severity.CRITICAL,
        *,
        columns: ColumnName | Sequence[ColumnName] | None = None,
        max_null_ratio: float = 0.0,
        exclude_columns: Sequence[ColumnName] = (),
    ) -> None:
        super().__init__(name=name, severity=severity)
        self.columns = None if columns is None else _normalize_columns(columns)
        self.exclude_columns = normalize_column_selection(exclude_columns)
        self.max_null_ratio: float = _validate_threshold(max_null_ratio)
        self._validate_configuration()

    def _validate_configuration(self, quote_char: str = '"') -> None:
        if self.columns is not None:
            self.columns = _normalize_columns(self.columns)
        self.exclude_columns = normalize_column_selection(self.exclude_columns)
        self.max_null_ratio = _validate_threshold(self.max_null_ratio)
        for col in self.columns or ():
            quote_column(col, strict_naming=True, quote_char=quote_char)

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        cls._validate_runtime_deps(runtime_deps, allowed_keys=frozenset())
        if not isinstance(spec, NotNullCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects NotNullCheckSpec, got {type(spec).__name__}."
            )
        return cls(
            name=spec.name,
            severity=spec.severity,
            columns=spec.columns,
            max_null_ratio=spec.max_null_ratio,
            exclude_columns=spec.exclude_columns,
        )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        quote_char = quote_char_for_dialect(context.dialect)
        self._validate_configuration(quote_char=quote_char)
        context.format_relation()
        context.with_column_selection(self.columns, self.exclude_columns)

    def run_check(
        self, context: QualityGateExecutionContext
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        quote_char = quote_char_for_dialect(context.dialect)
        self._validate_configuration(quote_char=quote_char)
        threshold = self.max_null_ratio
        table_identifier = context.format_relation()
        columns = context.with_column_selection(
            self.columns, self.exclude_columns
        ).selected_columns
        validated_columns = [
            quote_column(
                col, strict_naming=self.columns is not None, quote_char=quote_char
            )
            for col in columns
        ]

        expected_null_aliases = [
            f"null_count_{index}" for index in range(1, len(validated_columns) + 1)
        ]
        aggregate_expressions: list[str] = ["COUNT(*) AS total_row_count"]
        for col_id, alias in zip(validated_columns, expected_null_aliases, strict=True):
            aggregate_expressions.append(f"COUNT(*) - COUNT({col_id}) AS {alias}")

        aggregate_query = (
            f"SELECT {', '.join(aggregate_expressions)} FROM {table_identifier}"
        )

        try:
            cursor = context.con.execute(aggregate_query)
            row = _extract_single_row(
                cursor, ["total_row_count", *expected_null_aliases]
            )
        except CheckExecutionError:
            raise
        except Exception as exc:
            raise CheckExecutionError(
                "Failed to execute not-null quality evaluation query."
            ) from exc

        total_row_count = _coerce_strict_int(
            row["total_row_count"], field_name="total_row_count"
        )
        if total_row_count < 0:
            raise CheckExecutionError(
                f"Invalid total_row_count ({total_row_count}): must be non-negative."
            )

        null_counts: dict[str, int] = {}
        for column_name, alias in zip(columns, expected_null_aliases, strict=True):
            null_count = _coerce_strict_int(row[alias], field_name=alias)
            if null_count < 0 or null_count > total_row_count:
                raise CheckExecutionError(
                    f"Invalid null count ({null_count}) for column '{column_name}': "
                    f"must be between 0 and total_row_count ({total_row_count})."
                )
            null_counts[column_name] = null_count

        if total_row_count == 0:
            return (
                CheckStatus.PASSED,
                None,
                "Dataset contains zero rows; not-null evaluation skipped.",
                {
                    "total_rows": 0,
                    "evaluated_columns": columns,
                },
            )

        threshold_violations: dict[str, dict[str, Any]] = {}
        for column_name in columns:
            null_count = null_counts[column_name]
            null_ratio = null_count / total_row_count
            if null_ratio > threshold:
                threshold_violations[column_name] = {
                    "null_count": null_count,
                    "null_ratio": null_ratio,
                    "allowed_threshold": threshold,
                }

        if not threshold_violations:
            return (
                CheckStatus.PASSED,
                None,
                (
                    f"All evaluated columns comply with the configured "
                    f"null-ratio threshold ({threshold})."
                ),
                {
                    "total_rows": total_row_count,
                    "evaluated_columns": columns,
                    "max_null_ratio": threshold,
                },
            )

        metrics: dict[str, Any] = {
            "total_rows": total_row_count,
            "max_null_ratio": threshold,
            "failing_columns_count": len(threshold_violations),
            "failing_columns": threshold_violations,
        }
        return (
            CheckStatus.FAILED,
            ReasonCode.NULL_THRESHOLD_EXCEEDED,
            (
                f"{len(threshold_violations)} column(s) exceeded "
                f"the maximum null ratio of {threshold}."
            ),
            metrics,
        )
