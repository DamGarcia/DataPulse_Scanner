"""Detects near-match pairs among distinct values in configured columns."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Collection, Sequence
from difflib import SequenceMatcher
from typing import Any, Self

from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.check_telemetry import sanitize_text
from datapulse.core.check_validation import (
    normalize_column_selection,
    validate_non_negative_int,
)
from datapulse.core.common import CheckStatus, ColumnName, ReasonCode, Severity
from datapulse.core.events import LevenshteinNearMatchEvent
from datapulse.core.sql_utils import (
    quote_char_for_dialect,
    quote_column,
    validate_sql_identifier,
)
from datapulse.spec.specifications import CheckSpec, LevenshteinNearMatchCheckSpec

LEV_EXCLUDE_FIELDS: frozenset[str] = frozenset(
    {
        "acceptance_criteria",
        "timepoint",
        "timepoint_name",
        "batch_number",
        "subbatch_number",
        "mkv_number",
        "uom",
        "unit_of_measure_for_recorded_value",
    }
)
_NON_LETTERS_RE = re.compile(r"[^a-zA-Z]")
_COMMON_NUMERIC_SUFFIX_MIN_ROWS = 50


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


def _lev_distance_with_limit(left: str, right: str, limit: int) -> int | None:
    """Return the exact distance when it is within `limit`, otherwise None."""
    if abs(len(left) - len(right)) > limit:
        return None
    if len(left) < len(right):
        left, right = right, left

    right_length = len(right)
    beyond_limit = limit + 1
    previous_row = [
        index if index <= limit else beyond_limit
        for index in range(right_length + 1)
    ]

    for left_index, left_char in enumerate(left, start=1):
        current_row = [beyond_limit] * (right_length + 1)
        if left_index <= limit:
            current_row[0] = left_index

        start = max(1, left_index - limit)
        end = min(right_length, left_index + limit)
        for right_index in range(start, end + 1):
            insertion_cost = current_row[right_index - 1] + 1
            deletion_cost = previous_row[right_index] + 1
            substitution_cost = previous_row[right_index - 1] + (
                left_char != right[right_index - 1]
            )
            current_row[right_index] = min(
                insertion_cost, deletion_cost, substitution_cost
            )
        previous_row = current_row

    distance = previous_row[-1]
    return distance if distance <= limit else None


def _classify_difference(left: str, right: str) -> str:
    if left.lower().strip() == right.lower().strip():
        return "CASE/WHITESPACE"
    if _NON_LETTERS_RE.sub("", left) == _NON_LETTERS_RE.sub("", right):
        return "NUMERIC SUFFIX"
    if SequenceMatcher(None, left, right).ratio() >= 0.9:
        return "SINGLE CHAR DIFF"
    return "NEAR MATCH"


def _sql_string_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _normalize_columns(columns: ColumnName | Sequence[ColumnName]) -> tuple[str, ...]:
    raw_columns = [columns] if isinstance(columns, str) else list(columns)
    if not raw_columns:
        raise CheckConfigurationError("At least one target column must be specified.")

    normalized: list[str] = []
    for column in raw_columns:
        validate_sql_identifier(column)
        normalized.append(column.strip())
    return tuple(dict.fromkeys(normalized))


class LevenshteinNearMatchCheck(BaseCheck):
    """Finds close pairs among observed values in eligible configured columns."""

    MAX_REPORTED_PAIRS: int = 20

    def __init__(
        self,
        columns: ColumnName | Sequence[ColumnName] | None = None,
        name: str = "levenshtein_near_match_check",
        severity: Severity = Severity.CRITICAL,
        max_distance: int = 3,
        max_pct_difference: float = 30.0,
        max_distinct_threshold: int = 500,
        exclude_columns: Sequence[ColumnName] = (),
    ) -> None:
        super().__init__(name=name, severity=severity)
        try:
            self.columns = None if columns is None else _normalize_columns(columns)
            self.exclude_columns = normalize_column_selection(exclude_columns)
        except CheckConfigurationError:
            self._log_configuration_error("columns", columns)
            raise
        self.max_distance = max_distance
        self.max_pct_difference = max_pct_difference
        self.max_distinct_threshold = max_distinct_threshold

    def _log_configuration_error(self, parameter: str, value: Any) -> None:
        self.logger.warning(
            LevenshteinNearMatchEvent.CONFIGURATION_INVALID,
            extra={
                "check_name": self.name,
                "parameter": parameter,
                "value": value,
            },
        )

    def _validate_configuration(self, quote_char: str = '"') -> None:
        try:
            if self.columns is not None:
                self.columns = _normalize_columns(self.columns)
            self.exclude_columns = normalize_column_selection(self.exclude_columns)
        except CheckConfigurationError:
            self._log_configuration_error("columns", self.columns)
            raise
        for column in self.columns or ():
            quote_column(column, strict_naming=False, quote_char=quote_char)

        if (
            isinstance(self.max_distance, bool)
            or not isinstance(self.max_distance, int)
            or self.max_distance < 1
        ):
            self._log_configuration_error("max_distance", self.max_distance)
            raise CheckConfigurationError("max_distance must be a positive integer.")

        if (
            isinstance(self.max_pct_difference, bool)
            or not isinstance(self.max_pct_difference, (int, float))
            or not (0.0 <= float(self.max_pct_difference) <= 100.0)
        ):
            self._log_configuration_error(
                "max_pct_difference", self.max_pct_difference
            )
            raise CheckConfigurationError(
                "max_pct_difference must be between 0.0 and 100.0."
            )

        try:
            validate_non_negative_int(
                self.max_distinct_threshold,
                field_name="max_distinct_threshold",
            )
        except ValueError as exc:
            self._log_configuration_error(
                "max_distinct_threshold", self.max_distinct_threshold
            )
            raise CheckConfigurationError(str(exc)) from exc

        if self.max_distinct_threshold < 2:
            self._log_configuration_error(
                "max_distinct_threshold", self.max_distinct_threshold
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
            columns=spec.columns,
            exclude_columns=spec.exclude_columns,
            max_distance=spec.max_distance,
            max_pct_difference=spec.max_pct_difference,
            max_distinct_threshold=spec.max_distinct_threshold,
        )

    def _configured_column_state(
        self, available_columns: Collection[str]
    ) -> tuple[list[str], dict[str, str]]:
        available = set(available_columns)
        columns_to_check: list[str] = []
        skipped_columns: dict[str, str] = {}

        configured = self.columns if self.columns is not None else sorted(available)
        for column in configured:
            if column in LEV_EXCLUDE_FIELDS or column in self.exclude_columns:
                skipped_columns[column] = "excluded_by_check_policy"
            elif column not in available:
                skipped_columns[column] = "column_not_found"
            else:
                columns_to_check.append(column)
        return columns_to_check, skipped_columns

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        quote_char = quote_char_for_dialect(context.dialect)
        self._validate_configuration(quote_char=quote_char)
        context.format_relation()

        available_columns = context.get_table_columns()
        columns_to_check, skipped_columns = self._configured_column_state(
            available_columns
        )
        for column, reason in skipped_columns.items():
            if reason == "column_not_found":
                self.logger.warning(
                    LevenshteinNearMatchEvent.COLUMN_NOT_FOUND,
                    extra={"check_name": self.name, "column": column},
                )

        context.require_columns(
            tuple(
                column
                for column in self.columns or ()
                if column not in LEV_EXCLUDE_FIELDS and column not in self.exclude_columns
            ),
            available_columns=available_columns,
        )
        if not columns_to_check:
            raise CheckConfigurationError("No columns remain after exclusions.")

    def run_check(
        self, context: QualityGateExecutionContext
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        quote_char = quote_char_for_dialect(context.dialect)
        self._validate_configuration(quote_char=quote_char)
        relation_sql = context.format_relation()
        available_columns = context.get_table_columns()
        columns_to_check, skipped_columns = self._configured_column_state(
            available_columns
        )
        if not columns_to_check:
            raise CheckValidationError(
                "No configured Levenshtein columns are available for evaluation."
            )

        self.logger.info(
            LevenshteinNearMatchEvent.EVALUATION_STARTED,
            extra={
                "check_name": self.name,
                "columns": columns_to_check,
                "max_distance": self.max_distance,
                "max_pct_difference": self.max_pct_difference,
                "max_distinct_threshold": self.max_distinct_threshold,
            },
        )

        cast_type = "STRING" if context.dialect == "databricks" else "VARCHAR"
        all_pairs: list[dict[str, Any]] = []
        raw_pair_values: list[tuple[str, str, str]] = []
        violating_values: set[tuple[str, str]] = set()
        evaluated_columns: list[str] = []
        per_column: dict[str, dict[str, Any]] = {}
        candidate_pair_count = 0
        comparisons_performed = 0
        skipped_length = 0
        filtered_numeric_suffix_pairs = 0
        distinct_value_count = 0

        for column in columns_to_check:
            column_sql = quote_column(
                column, strict_naming=False, quote_char=quote_char
            )
            normalized_value = f"TRIM(CAST({column_sql} AS {cast_type}))"
            query = (
                f"SELECT {normalized_value} AS val, COUNT(*) AS cnt "
                f"FROM {relation_sql} "
                f"WHERE {column_sql} IS NOT NULL "
                f"GROUP BY {normalized_value} "
                f"LIMIT {self.max_distinct_threshold + 1}"
            )

            try:
                rows = context.con.execute(query).fetchall()
            except Exception as exc:
                raise CheckExecutionError(
                    "Failed to execute grouped distinct-values query for "
                    f"Levenshtein check on column '{column}'."
                ) from exc

            if len(rows) > self.max_distinct_threshold:
                self.logger.warning(
                    LevenshteinNearMatchEvent.CARDINALITY_THRESHOLD_EXCEEDED,
                    extra={
                        "check_name": self.name,
                        "column": column,
                        "distinct_count_at_least": len(rows),
                        "threshold": self.max_distinct_threshold,
                    },
                )
                raise CheckExecutionError(
                    f"Column '{column}' exceeds max_distinct_threshold "
                    f"({self.max_distinct_threshold}); evaluation is incomplete.",
                    details={
                        "column": column,
                        "max_distinct_threshold": self.max_distinct_threshold,
                        "distinct_count_at_least": len(rows),
                        "columns_evaluated": evaluated_columns,
                        "pair_count": len(all_pairs),
                        "pairs": all_pairs[: self.MAX_REPORTED_PAIRS],
                        "pairs_truncated": len(all_pairs) > self.MAX_REPORTED_PAIRS,
                    },
                )

            value_counts: dict[str, int] = defaultdict(int)
            for row in rows:
                if row and row[0] is not None:
                    value_counts[str(row[0]).strip()] += int(row[1])

            distinct_count = len(value_counts)

            evaluated_columns.append(column)
            distinct_value_count += distinct_count
            values = sorted(value_counts)
            column_pairs: list[dict[str, Any]] = []
            candidate_pair_count += distinct_count * (distinct_count - 1) // 2

            for left_index, value_a in enumerate(values):
                for value_b in values[left_index + 1 :]:
                    if abs(len(value_a) - len(value_b)) > self.max_distance:
                        skipped_length += 1
                        continue

                    comparisons_performed += 1
                    distance = _lev_distance_with_limit(
                        value_a, value_b, self.max_distance
                    )
                    if distance is None:
                        continue

                    max_length = max(len(value_a), len(value_b))
                    if max_length == 0:
                        continue
                    pct_difference = distance * 100.0 / max_length
                    if pct_difference > self.max_pct_difference:
                        continue

                    issue_type = _classify_difference(value_a, value_b)
                    if (
                        issue_type == "NUMERIC SUFFIX"
                        and value_counts[value_a] > _COMMON_NUMERIC_SUFFIX_MIN_ROWS
                        and value_counts[value_b] > _COMMON_NUMERIC_SUFFIX_MIN_ROWS
                    ):
                        filtered_numeric_suffix_pairs += 1
                        continue

                    pair = {
                        "field": column,
                        "value_a": sanitize_text(value_a),
                        "value_b": sanitize_text(value_b),
                        "rows_a": value_counts[value_a],
                        "rows_b": value_counts[value_b],
                        "edit_distance": distance,
                        "pct_difference": round(pct_difference, 1),
                        "issue_type": issue_type,
                    }
                    all_pairs.append(pair)
                    raw_pair_values.append((column, value_a, value_b))
                    column_pairs.append(pair)
                    violating_values.add((column, value_a))
                    violating_values.add((column, value_b))

            per_column[column] = {
                "distinct_count": distinct_count,
                "pair_count": len(column_pairs),
            }

        violation_ratio = (
            len(violating_values) / distinct_value_count
            if distinct_value_count
            else 0.0
        )
        reported_pairs = all_pairs[: self.MAX_REPORTED_PAIRS]
        if "request_id" in available_columns:
            request_id_sql = quote_column(
                "request_id", strict_naming=False, quote_char=quote_char
            )
            for pair, (column, value_a, value_b) in zip(
                reported_pairs, raw_pair_values
            ):
                column_sql = quote_column(
                    column, strict_naming=False, quote_char=quote_char
                )
                normalized_value = f"TRIM(CAST({column_sql} AS {cast_type}))"
                query = (
                    f"SELECT DISTINCT CAST({request_id_sql} AS {cast_type}) AS rid "
                    f"FROM {relation_sql} "
                    f"WHERE {request_id_sql} IS NOT NULL "
                    f"AND {normalized_value} IN "
                    f"({_sql_string_literal(value_a)}, {_sql_string_literal(value_b)}) "
                    "ORDER BY rid LIMIT 30"
                )
                try:
                    request_rows = context.con.execute(query).fetchall()
                except Exception as exc:
                    raise CheckExecutionError(
                        "Failed to fetch request identifiers for Levenshtein "
                        f"near-match pair in column '{column}'."
                    ) from exc
                pair["request_ids"] = sorted(
                    sanitize_text(str(row[0]))
                    for row in request_rows
                    if row and row[0] is not None
                )

        self.logger.info(
            LevenshteinNearMatchEvent.EVALUATION_COMPLETED,
            extra={
                "check_name": self.name,
                "columns_evaluated": len(evaluated_columns),
                "pair_count": len(all_pairs),
                "distinct_value_count": distinct_value_count,
                "skipped_columns": skipped_columns,
                "filtered_numeric_suffix_pairs": filtered_numeric_suffix_pairs,
            },
        )

        metrics: dict[str, Any] = {
            "columns_evaluated": evaluated_columns,
            "skipped_columns": skipped_columns,
            "per_column": per_column,
            "distinct_value_count": distinct_value_count,
            "candidate_pair_count": candidate_pair_count,
            "comparisons_performed": comparisons_performed,
            "skipped_length": skipped_length,
            "filtered_numeric_suffix_pair_count": filtered_numeric_suffix_pairs,
            "pair_count": len(all_pairs),
            "violating_value_count": len(violating_values),
            "violation_ratio": round(violation_ratio, 4),
            "pairs": reported_pairs,
            "pairs_truncated": len(all_pairs) > self.MAX_REPORTED_PAIRS,
        }

        if all_pairs:
            return (
                CheckStatus.FAILED,
                ReasonCode.TYPOGRAPHICAL_NEAR_MATCH,
                (
                    f"Detected {len(all_pairs)} near-match pair(s) across "
                    f"{len(violating_values)} distinct value(s) in "
                    f"{len({pair['field'] for pair in all_pairs})} column(s)."
                ),
                metrics,
            )

        skipped_summary = (
            f" {len(skipped_columns)} column(s) were skipped."
            if skipped_columns
            else ""
        )
        return (
            CheckStatus.PASSED,
            None,
            (
                f"No qualifying near-match pairs detected across "
                f"{len(evaluated_columns)} evaluated column(s).{skipped_summary}"
            ),
            metrics,
        )
