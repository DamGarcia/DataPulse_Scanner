"""Validates target dataset columns against a baseline table via SQL pushdown.

Architectural Role:
Enforces cross-table parity, null/empty baseline transition tracking, and
environment-aware quality checks using the unified BaseCheck lifecycle.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from difflib import SequenceMatcher
from typing import Any, Self

from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.common import (
    CheckStatus,
    ReasonCode,
    Severity,
)
from datapulse.core.schema_baseline import SchemaBaseline
from datapulse.core.sql_utils import quote_column, quote_relation
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import (
    CheckSpec,
    CrossTableComparisonCheckSpec,
    TargetEnvironment,
)

MAX_DIAGNOSTIC_VALUES = 50
MAX_FUZZY_REFERENCE_SIZE = 10_000


def _int_or_zero(value: Any) -> int:
    """Convert an aggregate value to int, treating null and NaN as zero."""
    if value is None:
        return 0
    try:
        if math.isnan(value):
            return 0
    except TypeError:
        pass
    return int(value)


def normalize_domain_value(
    value: Any, *, treat_blank_as_null: bool = True
) -> str | None:
    """Normalize values for comparison, optionally treating blank/whitespace strings as None."""
    if value is None:
        return None
    text = str(value).strip()
    if treat_blank_as_null and text == "":
        return None
    return text.casefold()


def find_best_match(
    value: str,
    candidates: Iterable[str],
) -> tuple[str | None, float]:
    """Find the most similar candidate string using SequenceMatcher ratio."""
    best_match: str | None = None
    best_score = 0.0
    normalized_value = value.casefold()

    for candidate in candidates:
        score = SequenceMatcher(
            None,
            normalized_value,
            candidate.casefold(),
        ).ratio()

        if score > best_score:
            best_score = score
            best_match = candidate

    return best_match, best_score


def _quote_for_dialect(identifier: str, dialect: str, *, kind: str = "column") -> str:
    """Validate and quote an identifier for the active SQL dialect."""
    quote_char = "`" if dialect == "databricks" else '"'
    if kind == "relation":
        return quote_relation(identifier, quote_char=quote_char)
    return quote_column(identifier, strict_naming=False, quote_char=quote_char)


class CrossTableComparisonCheck(BaseCheck):
    """Validates target dataset columns against a baseline table with SQL pushdown.

    Responsibilities:
    - Stage 1 (pre_check): Validate configuration bounds, join/compare columns, and
      relation/column availability across target and baseline relations.
    - Stage 2 (run_check): Execute SQL parity and baseline-aware null/empty transition
      checks, compute mismatch ratios, and attach bounded fuzzy diagnostics.
    """

    def __init__(
        self,
        name: str = "cross_table_comparison",
        severity: Severity = Severity.CRITICAL,
        *,
        baseline_table: str,
        join_keys: Iterable[str],
        compare_columns: Iterable[str],
        max_mismatch_ratio: float = 0.0,
        schema_baseline: SchemaBaseline | None = None,
        target_environment: TargetEnvironment | None = None,
        fuzzy_tolerance: float = 0.85,
        include_value_samples: bool = False,
        max_sample_values: int = 10,
        treat_blank_as_null: bool = True,
    ) -> None:
        """Initialize the cross-table comparison check with parity and baseline rules."""
        super().__init__(name=name, severity=severity)
        self.baseline_table = (
            baseline_table.strip() if isinstance(baseline_table, str) else ""
        )
        self.join_keys: tuple[str, ...] = tuple(str(k) for k in join_keys)
        self.compare_columns: tuple[str, ...] = tuple(str(c) for c in compare_columns)
        self.max_mismatch_ratio = max_mismatch_ratio
        self.schema_baseline = schema_baseline
        self.target_environment = target_environment
        self.fuzzy_tolerance = fuzzy_tolerance
        self.include_value_samples = include_value_samples
        self.max_sample_values = max_sample_values
        self.treat_blank_as_null = treat_blank_as_null

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        """Instantiate CrossTableComparisonCheck from CrossTableComparisonCheckSpec."""
        if not isinstance(spec, CrossTableComparisonCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects CrossTableComparisonCheckSpec, got {type(spec).__name__}."
            )
        cls._validate_runtime_deps(
            runtime_deps,
            allowed_keys=frozenset({"schema_baseline"}),
        )
        raw_baseline = runtime_deps.get("schema_baseline")
        if raw_baseline is not None and not isinstance(raw_baseline, SchemaBaseline):
            raise TypeError(
                f"{cls.__name__} expects 'schema_baseline' to be SchemaBaseline or None, "
                f"got {type(raw_baseline).__name__}."
            )

        return cls(
            name=spec.name,
            severity=spec.severity,
            baseline_table=spec.baseline_table,
            join_keys=spec.join_keys,
            compare_columns=spec.compare_columns,
            max_mismatch_ratio=spec.max_mismatch_ratio,
            schema_baseline=raw_baseline,
            target_environment=spec.target_environment,
            fuzzy_tolerance=spec.fuzzy_tolerance,
            include_value_samples=spec.include_value_samples,
            max_sample_values=spec.max_sample_values,
            treat_blank_as_null=spec.treat_blank_as_null,
        )

    def _validate_config(self) -> None:
        """Validate check parameters and threshold ranges."""
        if not self.baseline_table:
            raise CheckConfigurationError("baseline_table cannot be empty.")

        if not self.join_keys:
            raise CheckConfigurationError("join_keys must contain at least one column.")

        if not self.compare_columns:
            raise CheckConfigurationError(
                "compare_columns must contain at least one column."
            )

        for col in (*self.join_keys, *self.compare_columns):
            if not isinstance(col, str) or not col.strip():
                raise CheckConfigurationError("Column identifiers cannot be empty.")

        if (
            isinstance(self.max_mismatch_ratio, bool)
            or not isinstance(self.max_mismatch_ratio, (int, float))
            or not (0.0 <= float(self.max_mismatch_ratio) <= 1.0)
        ):
            raise CheckConfigurationError(
                "max_mismatch_ratio must be between 0.0 and 1.0."
            )

        if (
            isinstance(self.fuzzy_tolerance, bool)
            or not isinstance(self.fuzzy_tolerance, (int, float))
            or not (0.0 <= float(self.fuzzy_tolerance) <= 1.0)
        ):
            raise CheckConfigurationError(
                "fuzzy_tolerance must be between 0.0 and 1.0."
            )

        if (
            isinstance(self.max_sample_values, bool)
            or not isinstance(self.max_sample_values, int)
            or not (1 <= self.max_sample_values <= 100)
        ):
            raise CheckConfigurationError(
                "max_sample_values must be between 1 and 100."
            )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        """Stage 1: Validate configuration and verify target/baseline relations and columns."""
        self._validate_config()

        target_rel = context.format_relation()
        baseline_rel = _quote_for_dialect(
            self.baseline_table,
            context.dialect,
            kind="relation",
        )

        target_columns = context.get_table_columns()

        try:
            baseline_rows = context.engine.execute(
                f"DESCRIBE {baseline_rel}"
            ).fetchall()
        except CheckConfigurationError:
            raise
        except Exception as exc:
            raise CheckConfigurationError(
                f"Baseline relation '{self.baseline_table}' could not be inspected: {exc}"
            ) from exc

        baseline_columns = {
            str(row[0]).strip()
            for row in baseline_rows
            if row and row[0] and not str(row[0]).startswith("#")
        }
        if not baseline_columns:
            raise CheckConfigurationError(
                f"Baseline relation '{self.baseline_table}' does not exist or has no columns."
            )

        required_cols = (*self.join_keys, *self.compare_columns)
        for col in required_cols:
            _quote_for_dialect(col, context.dialect, kind="column")
            if col not in target_columns:
                raise CheckValidationError(
                    f"Column '{col}' does not exist in target relation '{target_rel}'."
                )
            if col not in baseline_columns:
                raise CheckValidationError(
                    f"Column '{col}' does not exist in baseline relation '{baseline_rel}'."
                )

    def _sql_empty_or_null_expr(self, sql_expr: str, dialect: str) -> str:
        """Return a SQL boolean predicate testing null (and optionally blank) values."""
        if not self.treat_blank_as_null:
            return f"({sql_expr} IS NULL)"
        casted = (
            f"CAST({sql_expr} AS {'STRING' if dialect == 'databricks' else 'VARCHAR'})"
        )
        return f"({sql_expr} IS NULL OR TRIM({casted}) = '')"

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Stage 2: Execute SQL parity and baseline-aware null/empty evaluation."""
        self._validate_config()

        target_rel = context.format_relation()
        baseline_rel = _quote_for_dialect(
            self.baseline_table,
            context.dialect,
            kind="relation",
        )

        join_predicates = " AND ".join(
            f"t.{_quote_for_dialect(key, context.dialect)} = b.{_quote_for_dialect(key, context.dialect)}"
            for key in self.join_keys
        )

        has_schema_baseline = self.schema_baseline is not None
        select_parts: list[str] = ["COUNT(*) AS total_joined_rows"]
        mismatch_conditions: list[str] = []

        for idx, col in enumerate(self.compare_columns):
            q_col = _quote_for_dialect(col, context.dialect)
            t_expr = f"t.{q_col}"
            b_expr = f"b.{q_col}"

            t_empty = self._sql_empty_or_null_expr(t_expr, context.dialect)
            b_empty = self._sql_empty_or_null_expr(b_expr, context.dialect)

            # Both null/blank: approved when schema_baseline is absent; otherwise equal empty states
            both_empty = f"({t_empty} AND {b_empty})"
            # Bidirectional null/empty transition: one side null/blank and the other populated
            null_transition = (
                f"(({t_empty} AND NOT {b_empty}) OR (NOT {t_empty} AND {b_empty}))"
            )
            # Populated on both sides but different values
            value_diff = (
                f"(NOT {t_empty} AND NOT {b_empty} AND "
                f"{context.sql_cast_string(t_expr)} <> "
                f"{context.sql_cast_string(b_expr)})"
            )

            if has_schema_baseline:
                col_mismatch_expr = (
                    f"CASE WHEN ({null_transition} OR {value_diff}) THEN 1 ELSE 0 END"
                )
            else:
                # Initial run without schema_baseline: null/blank values are approved
                col_mismatch_expr = f"CASE WHEN ({value_diff} OR (NOT {t_empty} AND {b_empty})) THEN 1 ELSE 0 END"

            col_null_trans_expr = (
                f"CASE WHEN {null_transition} THEN 1 ELSE 0 END"
                if has_schema_baseline
                else "0"
            )
            col_approved_empty_expr = (
                f"CASE WHEN {both_empty} THEN 1 ELSE 0 END"
                if not has_schema_baseline
                else "0"
            )

            mismatch_conditions.append(f"({col_mismatch_expr}) = 1")
            select_parts.append(f"SUM({col_mismatch_expr}) AS col_mismatch_{idx}")
            select_parts.append(f"SUM({col_null_trans_expr}) AS col_null_trans_{idx}")
            select_parts.append(
                f"SUM({col_approved_empty_expr}) AS col_approved_empty_{idx}"
            )

        any_mismatch_sql = " OR ".join(mismatch_conditions)
        select_parts.append(
            f"SUM(CASE WHEN ({any_mismatch_sql}) THEN 1 ELSE 0 END) AS mismatched_rows"
        )

        query = (
            f"SELECT {', '.join(select_parts)} "
            f"FROM {target_rel} AS t "
            f"INNER JOIN {baseline_rel} AS b "
            f"ON {join_predicates}"
        )

        try:
            df_agg = context.execute_sql_query(query)
        except CheckExecutionError:
            raise
        except Exception as exc:
            raise CheckExecutionError(
                f"Cross-table comparison query failed for '{self.name}': {exc}"
            ) from exc

        row = df_agg.iloc[0].to_dict() if not df_agg.empty else {}
        total_joined_rows = _int_or_zero(row.get("total_joined_rows"))
        mismatched_rows = _int_or_zero(row.get("mismatched_rows"))

        if total_joined_rows == 0:
            mismatch_ratio = 0.0
        else:
            mismatch_ratio = mismatched_rows / total_joined_rows

        column_breakdown: dict[str, dict[str, int]] = {}
        total_null_transitions = 0
        total_approved_empty = 0

        for idx, col in enumerate(self.compare_columns):
            c_mismatch = _int_or_zero(row.get(f"col_mismatch_{idx}"))
            c_null_trans = _int_or_zero(row.get(f"col_null_trans_{idx}"))
            c_approved_empty = _int_or_zero(row.get(f"col_approved_empty_{idx}"))
            total_null_transitions += c_null_trans
            total_approved_empty += c_approved_empty
            column_breakdown[col] = {
                "mismatched_rows": c_mismatch,
                "null_transition_rows": c_null_trans,
                "approved_empty_rows": c_approved_empty,
            }

        fuzzy_diagnostics: dict[str, dict[str, Any]] = {}
        mismatch_samples: list[dict[str, Any]] = []
        distinct_unapproved_values: list[str] = []

        if mismatched_rows > 0 and (
            self.include_value_samples or self.fuzzy_tolerance > 0.0
        ):
            first_col = self.compare_columns[0]
            q_first = _quote_for_dialect(first_col, context.dialect)
            sample_query = (
                f"SELECT DISTINCT "
                f"{context.sql_cast_string('t.' + q_first)} AS target_val, "
                f"{context.sql_cast_string('b.' + q_first)} AS baseline_val "
                f"FROM {target_rel} AS t "
                f"INNER JOIN {baseline_rel} AS b "
                f"ON {join_predicates} "
                f"WHERE ({any_mismatch_sql}) "
                f"LIMIT {max(MAX_DIAGNOSTIC_VALUES, self.max_sample_values)}"
            )
            try:
                sample_df = context.execute_sql_query(sample_query)
            except Exception as exc:
                raise CheckExecutionError(
                    f"Failed to retrieve mismatch samples for '{self.name}': {exc}"
                ) from exc

            baseline_candidates: list[str] = []
            for _, s_row in sample_df.iterrows():
                t_val = (
                    None
                    if s_row.get("target_val") is None
                    else str(s_row.get("target_val"))
                )
                b_val = (
                    None
                    if s_row.get("baseline_val") is None
                    else str(s_row.get("baseline_val"))
                )

                if (
                    b_val is not None
                    and b_val.strip() != ""
                    and b_val not in baseline_candidates
                ):
                    baseline_candidates.append(b_val)

                norm_t = normalize_domain_value(
                    t_val, treat_blank_as_null=self.treat_blank_as_null
                )
                if norm_t is not None and norm_t not in distinct_unapproved_values:
                    distinct_unapproved_values.append(norm_t)

                if (
                    self.include_value_samples
                    and len(mismatch_samples) < self.max_sample_values
                ):
                    mismatch_samples.append(
                        {
                            "column": first_col,
                            "target_value": t_val,
                            "baseline_value": b_val,
                        }
                    )

            if (
                distinct_unapproved_values
                and baseline_candidates
                and len(baseline_candidates) <= MAX_FUZZY_REFERENCE_SIZE
            ):
                for val in distinct_unapproved_values[:MAX_DIAGNOSTIC_VALUES]:
                    match, score = find_best_match(val, baseline_candidates)
                    if match is not None and score >= self.fuzzy_tolerance:
                        fuzzy_diagnostics[val] = {
                            "suggested_match": match,
                            "similarity": round(score, 3),
                        }

        metrics: dict[str, Any] = {
            "target_environment": self.target_environment,
            "baseline_table": self.baseline_table,
            "baseline_present": has_schema_baseline,
            "baseline_version": self.schema_baseline.version
            if self.schema_baseline is not None
            else None,
            "total_joined_rows": total_joined_rows,
            "matched_rows": max(0, total_joined_rows - mismatched_rows),
            "mismatched_rows": mismatched_rows,
            "mismatch_ratio": round(mismatch_ratio, 4),
            "null_transition_count": total_null_transitions,
            "approved_empty_count": total_approved_empty,
            "column_breakdown": column_breakdown,
            "fuzzy_near_matches": fuzzy_diagnostics,
        }

        if self.include_value_samples:
            metrics["mismatch_samples"] = mismatch_samples[: self.max_sample_values]

        if total_joined_rows == 0:
            return (
                CheckStatus.PASSED,
                None,
                f"Cross-table comparison for '{self.name}' found 0 joined rows.",
                metrics,
            )

        if mismatch_ratio <= self.max_mismatch_ratio:
            return (
                CheckStatus.PASSED,
                None,
                f"Cross-table comparison for '{self.name}' passed within mismatch threshold.",
                metrics,
            )

        return (
            CheckStatus.FAILED,
            ReasonCode.UNAPPROVED_VALUE_FOUND,
            f"Found {mismatched_rows} mismatched row(s) across {total_joined_rows} joined row(s) in '{self.name}'.",
            metrics,
        )
