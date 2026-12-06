"""Detects typographical near-matches against reference values via Levenshtein distance."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Self

from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.check_telemetry import sanitize_text
from datapulse.core.check_validation import validate_non_negative_int
from datapulse.core.common import CheckStatus, ColumnName, ReasonCode, Severity
from datapulse.core.events import LevenshteinNearMatchEvent
from datapulse.core.sql_utils import (
    quote_char_for_dialect,
    quote_column,
    validate_sql_identifier,
)
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import CheckSpec, LevenshteinNearMatchCheckSpec

_NUMERIC_TOKENS_RE = re.compile(r"\d+")


def lev_distance(left: str, right: str) -> int:
    """Calculate exact Levenshtein edit distance using rolling rows."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    if len(left) < len(right):
        left, right = right, left

    previous_row: list[int] = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current_row: list[int] = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            insertion_cost = current_row[right_index - 1] + 1
            deletion_cost = previous_row[right_index] + 1
            substitution_cost = previous_row[right_index - 1] + (
                left_char != right_char
            )
            current_row.append(min(insertion_cost, deletion_cost, substitution_cost))
        previous_row = current_row

    return previous_row[-1]


class LevenshteinNearMatchCheck(BaseCheck):
    """Detects typographical near-matches against reference values in a column."""

    MAX_VALUE_LENGTH: int = 256
    MAX_REPORTED_PAIRS: int = 20

    def __init__(
        self,
        name: str = "levenshtein_near_match_check",
        severity: Severity = Severity.CRITICAL,
        column: ColumnName = "value",
        reference_values: Sequence[str] = (),
        max_distance: int = 2,
        max_violation_ratio: float = 0.0,
        max_distinct_threshold: int = 2000,
    ) -> None:
        super().__init__(name=name, severity=severity)
        validate_sql_identifier(column)
        self.column: str = column.strip()
        self.reference_values: tuple[str, ...] = tuple(
            str(value).strip() for value in reference_values if str(value).strip()
        )
        self.max_distance = max_distance
        self.max_violation_ratio = max_violation_ratio
        self.max_distinct_threshold = max_distinct_threshold

    def _is_numeric_variant(self, left_value: str, right_value: str) -> bool:
        left_numeric_tokens = "".join(_NUMERIC_TOKENS_RE.findall(left_value))
        right_numeric_tokens = "".join(_NUMERIC_TOKENS_RE.findall(right_value))
        left_non_numeric = _NUMERIC_TOKENS_RE.sub("", left_value)
        right_non_numeric = _NUMERIC_TOKENS_RE.sub("", right_value)
        return (
            left_non_numeric == right_non_numeric
            and left_numeric_tokens != right_numeric_tokens
        )

    def _validate_configuration(self, quote_char: str = '"') -> None:
        validate_sql_identifier(self.column)
        quote_column(self.column, strict_naming=False, quote_char=quote_char)

        if not self.reference_values:
            self.logger.warning(
                LevenshteinNearMatchEvent.CONFIGURATION_INVALID,
                extra={
                    "check_name": self.name,
                    "column": self.column,
                    "parameter": "reference_values",
                },
            )
            raise CheckConfigurationError(
                "reference_values must contain at least one non-empty value."
            )

        if (
            isinstance(self.max_distance, bool)
            or not isinstance(self.max_distance, int)
            or self.max_distance < 1
        ):
            self.logger.warning(
                LevenshteinNearMatchEvent.CONFIGURATION_INVALID,
                extra={
                    "check_name": self.name,
                    "column": self.column,
                    "parameter": "max_distance",
                    "value": self.max_distance,
                },
            )
            raise CheckConfigurationError("max_distance must be a positive integer.")

        if (
            isinstance(self.max_violation_ratio, bool)
            or not isinstance(self.max_violation_ratio, (int, float))
            or not (0.0 <= float(self.max_violation_ratio) <= 1.0)
        ):
            self.logger.warning(
                LevenshteinNearMatchEvent.CONFIGURATION_INVALID,
                extra={
                    "check_name": self.name,
                    "column": self.column,
                    "parameter": "max_violation_ratio",
                    "value": self.max_violation_ratio,
                },
            )
            raise CheckConfigurationError(
                "max_violation_ratio must be between 0.0 and 1.0."
            )

        try:
            validate_non_negative_int(
                self.max_distinct_threshold,
                field_name="max_distinct_threshold",
            )
        except ValueError as exc:
            self.logger.warning(
                LevenshteinNearMatchEvent.CONFIGURATION_INVALID,
                extra={
                    "check_name": self.name,
                    "column": self.column,
                    "parameter": "max_distinct_threshold",
                    "value": self.max_distinct_threshold,
                },
            )
            raise CheckConfigurationError(str(exc)) from exc

        if self.max_distinct_threshold < 2:
            self.logger.warning(
                LevenshteinNearMatchEvent.CONFIGURATION_INVALID,
                extra={
                    "check_name": self.name,
                    "column": self.column,
                    "parameter": "max_distinct_threshold",
                    "value": self.max_distinct_threshold,
                },
            )
            raise CheckConfigurationError(
                "max_distinct_threshold must be greater than 1."
            )

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        if not isinstance(spec, LevenshteinNearMatchCheckSpec):
            raise TypeError(
                f"{cls.__name__} requires LevenshteinNearMatchCheckSpec, "
                f"got {type(spec).__name__}."
            )
        cls._validate_runtime_deps(runtime_deps)
        return cls(
            name=spec.name,
            severity=spec.severity,
            column=spec.column,
            reference_values=spec.reference_values,
            max_distance=spec.max_distance,
            max_violation_ratio=spec.max_violation_ratio,
        )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        quote_char = quote_char_for_dialect(context.dialect)
        self._validate_configuration(quote_char=quote_char)
        context.format_relation()

        available_columns = context.get_table_columns()
        if self.column not in available_columns:
            self.logger.warning(
                LevenshteinNearMatchEvent.COLUMN_NOT_FOUND,
                extra={"check_name": self.name, "column": self.column},
            )
            raise CheckValidationError(
                f"{ReasonCode.COLUMN_MISSING}: Column '{self.column}' "
                f"does not exist in dataset view '{context.view_name}'."
            )

    def run_check(
        self, context: QualityGateExecutionContext
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        quote_char = quote_char_for_dialect(context.dialect)
        self._validate_configuration(quote_char=quote_char)
        self.logger.info(
            LevenshteinNearMatchEvent.EVALUATION_STARTED,
            extra={
                "check_name": self.name,
                "column": self.column,
                "max_distance": self.max_distance,
                "max_violation_ratio": self.max_violation_ratio,
                "max_distinct_threshold": self.max_distinct_threshold,
            },
        )

        relation_sql = context.format_relation()
        column_sql = quote_column(
            self.column, strict_naming=False, quote_char=quote_char
        )
        cast_type = "STRING" if context.dialect == "databricks" else "VARCHAR"
        query = (
            f"SELECT DISTINCT CAST({column_sql} AS {cast_type}) AS val "
            f"FROM {relation_sql} "
            f"WHERE {column_sql} IS NOT NULL "
            f"AND TRIM(CAST({column_sql} AS {cast_type})) <> ''"
        )

        try:
            rows = context.con.execute(query).fetchall()
        except Exception as exc:
            raise CheckExecutionError(
                "Failed to execute distinct values query for Levenshtein check."
            ) from exc

        unique_values: list[str] = sorted(
            {
                str(row[0]).strip()
                for row in rows
                if row and row[0] is not None and str(row[0]).strip()
            }
        )
        distinct_count: int = len(unique_values)

        if distinct_count > self.max_distinct_threshold:
            self.logger.warning(
                LevenshteinNearMatchEvent.CARDINALITY_THRESHOLD_EXCEEDED,
                extra={
                    "check_name": self.name,
                    "column": self.column,
                    "distinct_count": distinct_count,
                    "threshold": self.max_distinct_threshold,
                },
            )
            raise CheckExecutionError(
                f"Cardinality ({distinct_count}) exceeds "
                f"limit ({self.max_distinct_threshold}) for evaluation."
            )

        near_match_pairs: list[dict[str, Any]] = []
        violating_values: set[str] = set()
        comparisons_performed: int = 0
        skipped_length: int = 0
        skipped_numeric: int = 0

        valid_references = [
            ref for ref in self.reference_values if len(ref) <= self.MAX_VALUE_LENGTH
        ]
        skipped_length += len(self.reference_values) - len(valid_references)

        for candidate in unique_values:
            if len(candidate) > self.MAX_VALUE_LENGTH:
                skipped_length += 1
                continue

            for reference in valid_references:
                if abs(len(candidate) - len(reference)) > self.max_distance:
                    skipped_length += 1
                    continue

                if self._is_numeric_variant(candidate, reference):
                    skipped_numeric += 1
                    continue

                comparisons_performed += 1
                edit_distance: int = lev_distance(candidate, reference)

                if 0 < edit_distance <= self.max_distance:
                    violating_values.add(candidate)
                    near_match_pairs.append(
                        {
                            "source": sanitize_text(
                                candidate, max_len=self.MAX_VALUE_LENGTH
                            ),
                            "target": sanitize_text(
                                reference, max_len=self.MAX_VALUE_LENGTH
                            ),
                            "edit_distance": edit_distance,
                        }
                    )

        violation_ratio: float = (
            len(violating_values) / distinct_count if distinct_count > 0 else 0.0
        )

        self.logger.info(
            LevenshteinNearMatchEvent.EVALUATION_COMPLETED,
            extra={
                "check_name": self.name,
                "column": self.column,
                "distinct_count": distinct_count,
                "comparisons_performed": comparisons_performed,
                "near_match_count": len(near_match_pairs),
                "violating_value_count": len(violating_values),
                "violation_ratio": round(violation_ratio, 4),
                "skipped_length": skipped_length,
                "skipped_numeric": skipped_numeric,
            },
        )

        metrics: dict[str, Any] = {
            "distinct_count": distinct_count,
            "pair_count": len(near_match_pairs),
            "violating_value_count": len(violating_values),
            "violation_ratio": round(violation_ratio, 4),
            "max_violation_ratio": self.max_violation_ratio,
            "comparisons_performed": comparisons_performed,
            "skipped_length": skipped_length,
            "skipped_numeric": skipped_numeric,
            "pairs": near_match_pairs[: self.MAX_REPORTED_PAIRS],
        }

        if violation_ratio > self.max_violation_ratio:
            return (
                CheckStatus.FAILED,
                ReasonCode.TYPOGRAPHICAL_NEAR_MATCH,
                (
                    f"Detected {len(near_match_pairs)} near-match pair(s) across "
                    f"{len(violating_values)} distinct value(s) in column '{self.column}' "
                    f"(violation_ratio={violation_ratio:.4f} > {self.max_violation_ratio})."
                ),
                metrics,
            )

        return (
            CheckStatus.PASSED,
            None,
            (
                f"Near-match violation ratio within threshold for column '{self.column}' "
                f"(violation_ratio={violation_ratio:.4f} <= {self.max_violation_ratio})."
            ),
            metrics,
        )
