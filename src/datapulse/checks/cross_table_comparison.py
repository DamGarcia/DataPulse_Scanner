"""Validates target dataset columns against L3 baseline tables across promotion tiers via SQL pushdown."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from difflib import SequenceMatcher
from typing import Any, Self, cast

from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.check_telemetry import sanitize_text
from datapulse.core.common import (
    CheckStatus,
    ColumnName,
    Identifier,
    ReasonCode,
    Severity,
)
from datapulse.core.schema_baseline import SchemaBaseline
from datapulse.core.sql_utils import (
    quote_column,
    quote_relation,
    validate_sql_identifier,
)
from datapulse.spec.specifications import (
    DEFAULT_MAX_OFFENDING_VALUES,
    CheckSpec,
    CrossTableComparisonCheckSpec,
    TargetEnvironment,
    resolve_promotion_environments,
)

MAX_FUZZY_REFERENCE_SIZE = 10_000


def _int_or_zero(value: Any) -> int:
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
    """Normalize a domain value for comparison, optionally treating blanks as null."""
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
    """Return the most similar candidate and its similarity score."""
    best_match: str | None = None
    best_score = 0.0
    normalized_value = value.casefold()
    for candidate in candidates:
        score = SequenceMatcher(None, normalized_value, candidate.casefold()).ratio()
        if score > best_score:
            best_score = score
            best_match = candidate
    return best_match, best_score


def _quote_for_dialect(identifier: str, dialect: str, *, kind: str = "column") -> str:
    quote_char = "`" if dialect == "databricks" else '"'
    if kind == "relation":
        return quote_relation(identifier, quote_char=quote_char)
    return quote_column(identifier, strict_naming=False, quote_char=quote_char)


class CrossTableComparisonCheck(BaseCheck):
    """Validates target columns against L3 baseline relations across environment promotion chains."""

    def __init__(
        self,
        name: str = "cross_table_comparison",
        severity: Severity = Severity.CRITICAL,
        *,
        baseline_table: Identifier,
        dedup_key_fields: Iterable[ColumnName],
        metadata_fields: Iterable[ColumnName],
        compare_columns: Iterable[ColumnName] = (),
        max_mismatch_ratio: float = 0.0,
        schema_baseline: SchemaBaseline | None = None,
        target_environment: TargetEnvironment | None = None,
        environment_catalogs: Mapping[TargetEnvironment, Identifier] | None = None,
        baseline_schema: Identifier | None = None,
        fuzzy_tolerance: float = 0.85,
        include_value_samples: bool = True,
        max_sample_values: int = DEFAULT_MAX_OFFENDING_VALUES,
        treat_blank_as_null: bool = True,
    ) -> None:
        super().__init__(name=name, severity=severity)
        self.baseline_table: str = (
            baseline_table.strip() if isinstance(baseline_table, str) else ""
        )
        self.dedup_key_fields: tuple[str, ...] = tuple(str(k) for k in dedup_key_fields)
        self.metadata_fields: tuple[str, ...] = tuple(str(m) for m in metadata_fields)
        self.compare_columns: tuple[str, ...] = tuple(
            dict.fromkeys(
                (*(str(m) for m in metadata_fields), *(str(c) for c in compare_columns))
            )
        )
        self.max_mismatch_ratio = max_mismatch_ratio
        self.schema_baseline = schema_baseline
        self.target_environment = target_environment
        self.environment_catalogs: dict[TargetEnvironment, str] = (
            {env: str(cat).strip() for env, cat in environment_catalogs.items()}
            if environment_catalogs
            else {}
        )
        self.baseline_schema: str | None = (
            baseline_schema.strip() if isinstance(baseline_schema, str) else None
        )
        self.fuzzy_tolerance = fuzzy_tolerance
        self.include_value_samples = include_value_samples
        self.max_sample_values = max_sample_values
        self.treat_blank_as_null = treat_blank_as_null

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        if not isinstance(spec, CrossTableComparisonCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects CrossTableComparisonCheckSpec, "
                f"got {type(spec).__name__}."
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
            dedup_key_fields=spec.dedup_key_fields,
            metadata_fields=spec.metadata_fields,
            compare_columns=spec.compare_columns,
            max_mismatch_ratio=spec.max_mismatch_ratio,
            schema_baseline=raw_baseline,
            target_environment=spec.target_environment,
            environment_catalogs=spec.environment_catalogs,
            baseline_schema=spec.baseline_schema,
            fuzzy_tolerance=spec.fuzzy_tolerance,
            include_value_samples=spec.include_value_samples,
            max_sample_values=spec.max_sample_values,
            treat_blank_as_null=spec.treat_blank_as_null,
        )

    def _resolve_baseline_targets(
            self, context: QualityGateExecutionContext
        ) -> list[tuple[str, str]]:
            """Resolve ordered `(environment_label, relation_identifier)` targets."""
            target_environment = cast(TargetEnvironment | None, self.target_environment)
            envs = resolve_promotion_environments(target_environment)
            if context.dialect != "databricks" or not envs:
                label = self.target_environment or "LOCAL"
                relation = (
                    f"{self.baseline_schema}.{self.baseline_table}"
                    if self.baseline_schema and "." not in self.baseline_table
                    else self.baseline_table
                )
                return [(label, relation)]

            if "." in self.baseline_table:
                return [(self.target_environment or "DATABRICKS", self.baseline_table)]

            resolved: list[tuple[str, str]] = []
            for env in envs:
                catalog = self.environment_catalogs.get(env)
                if not catalog:
                    raise CheckConfigurationError(
                        f"Missing Unity Catalog mapping in 'environment_catalogs' for environment '{env}'."
                    )
                schema_name = self.baseline_schema or "data_product"
                resolved.append((env, f"{catalog}.{schema_name}.{self.baseline_table}"))
            return resolved

    def _validate_config(self) -> None:
        if not self.baseline_table:
            raise CheckConfigurationError(
                "baseline_table must be a non-empty string identifier."
            )
        try:
            quote_relation(self.baseline_table)
        except CheckConfigurationError as exc:
            raise CheckConfigurationError(f"Invalid baseline_table: {exc}") from exc

        if not self.dedup_key_fields:
            raise CheckConfigurationError(
                "dedup_key_fields must contain at least one column."
            )
        if not self.metadata_fields:
            raise CheckConfigurationError(
                "metadata_fields must contain at least one column."
            )
        if not self.compare_columns:
            raise CheckConfigurationError(
                "compare_columns must contain at least one column."
            )

        overlap = set(self.dedup_key_fields) & set(self.compare_columns)
        if overlap:
            raise CheckConfigurationError(
                f"dedup_key_fields cannot overlap with compared columns: {sorted(overlap)}"
            )

        for col in (*self.dedup_key_fields, *self.compare_columns):
            try:
                validate_sql_identifier(col)
            except CheckConfigurationError as exc:
                raise CheckConfigurationError(
                    f"dedup_key_fields/compare_columns identifiers are invalid: {exc}"
                ) from exc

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
        self._validate_config()
        target_rel = context.format_relation()
        target_columns = context.get_table_columns()
        baseline_targets = self._resolve_baseline_targets(context)

        for _env_label, relation_name in baseline_targets:
            baseline_rel = _quote_for_dialect(
                relation_name, context.dialect, kind="relation"
            )
            try:
                baseline_rows = context.engine.execute(
                    f"DESCRIBE {baseline_rel}"
                ).fetchall()
            except CheckConfigurationError:
                raise
            except Exception as exc:
                raise CheckConfigurationError(
                    f"Baseline relation '{relation_name}' could not be inspected: {exc}"
                ) from exc

            baseline_columns = {
                str(row[0]).strip()
                for row in baseline_rows
                if row and row[0] and not str(row[0]).startswith("#")
            }
            if not baseline_columns:
                raise CheckConfigurationError(
                    f"Baseline relation '{relation_name}' does not exist or has no columns."
                )

            for col in (*self.dedup_key_fields, *self.compare_columns):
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
        if not self.treat_blank_as_null:
            return f"({sql_expr} IS NULL)"
        casted = (
            f"CAST({sql_expr} AS {'STRING' if dialect == 'databricks' else 'VARCHAR'})"
        )
        return f"({sql_expr} IS NULL OR TRIM({casted}) = '')"

    def _column_mismatch_predicate(
        self,
        col: str,
        dialect: str,
        *,
        has_schema_baseline: bool,
        context: QualityGateExecutionContext,
    ) -> tuple[str, str, str]:
        q_col = _quote_for_dialect(col, dialect)
        t_expr = f"t.{q_col}"
        b_expr = f"b.{q_col}"
        t_empty = self._sql_empty_or_null_expr(t_expr, dialect)
        b_empty = self._sql_empty_or_null_expr(b_expr, dialect)
        both_empty = f"({t_empty} AND {b_empty})"
        null_transition = (
            f"(({t_empty} AND NOT {b_empty}) OR (NOT {t_empty} AND {b_empty}))"
        )
        value_diff = (
            f"(NOT {t_empty} AND NOT {b_empty} AND "
            f"{context.sql_cast_string(t_expr)} <> {context.sql_cast_string(b_expr)})"
        )
        predicate = (
            f"({null_transition} OR {value_diff})"
            if has_schema_baseline
            else f"({value_diff} OR (NOT {t_empty} AND {b_empty}))"
        )
        return predicate, null_transition, both_empty

    def _collect_column_offending_values(
        self,
        context: QualityGateExecutionContext,
        *,
        target_rel: str,
        baseline_rel: str,
        join_predicates: str,
        col: str,
        col_predicate: str,
        env_label: str,
        existing_pairs: dict[tuple[str | None, str | None], dict[str, Any]],
    ) -> int:
        """Fetch distinct unapproved `(value_a, value_b)` pairs for one flagged column."""
        q_col = _quote_for_dialect(col, context.dialect)
        t_cast = context.sql_cast_string(f"t.{q_col}")
        b_cast = context.sql_cast_string(f"b.{q_col}")

        count_query = (
            f"SELECT COUNT(*) AS distinct_cnt FROM ("
            f"SELECT DISTINCT {t_cast} AS value_a, {b_cast} AS value_b "
            f"FROM {target_rel} AS t "
            f"INNER JOIN {baseline_rel} AS b ON {join_predicates} "
            f"WHERE {col_predicate}"
            f") sub"
        )
        sample_query = (
            f"SELECT DISTINCT {t_cast} AS value_a, {b_cast} AS value_b "
            f"FROM {target_rel} AS t "
            f"INNER JOIN {baseline_rel} AS b ON {join_predicates} "
            f"WHERE {col_predicate} "
            f"LIMIT {self.max_sample_values}"
        )
        try:
            count_df = context.execute_sql_query(count_query)
            sample_df = context.execute_sql_query(sample_query)
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to retrieve offending values for column '{col}' in '{self.name}': {exc}"
            ) from exc

        distinct_cnt = (
            _int_or_zero(count_df.iloc[0].to_dict().get("distinct_cnt"))
            if not count_df.empty
            else 0
        )

        baseline_candidates: list[str] = []
        for _, s_row in sample_df.iterrows():
            raw_b = s_row.get("value_b")
            if raw_b is not None:
                b_clean = sanitize_text(str(raw_b), max_len=256)
                if b_clean.strip() and b_clean not in baseline_candidates:
                    baseline_candidates.append(b_clean)

        for _, s_row in sample_df.iterrows():
            raw_a = s_row.get("value_a")
            raw_b = s_row.get("value_b")
            val_a = None if raw_a is None else sanitize_text(str(raw_a), max_len=256)
            val_b = None if raw_b is None else sanitize_text(str(raw_b), max_len=256)
            pair_key = (val_a, val_b)
            if (
                pair_key in existing_pairs
                or len(existing_pairs) >= self.max_sample_values
            ):
                continue

            similarity: float | None = None
            suggested_match: str | None = None
            if val_a is not None and val_b is not None:
                similarity = round(
                    SequenceMatcher(None, val_a.casefold(), val_b.casefold()).ratio(),
                    3,
                )
            elif (
                val_a is not None
                and baseline_candidates
                and len(baseline_candidates) <= MAX_FUZZY_REFERENCE_SIZE
            ):
                match, score = find_best_match(val_a, baseline_candidates)
                if match is not None and score >= self.fuzzy_tolerance:
                    suggested_match = sanitize_text(match, max_len=256)
                    similarity = round(score, 3)

            existing_pairs[pair_key] = {
                "value_a": val_a,
                "value_b": val_b,
                "environment": env_label,
                "similarity": similarity,
                "suggested_match": suggested_match,
            }

        return distinct_cnt

    def run_check(
        self, context: QualityGateExecutionContext
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        self._validate_config()
        target_rel = context.format_relation()
        baseline_targets = self._resolve_baseline_targets(context)
        join_predicates = " AND ".join(
            f"t.{_quote_for_dialect(k, context.dialect)} = b.{_quote_for_dialect(k, context.dialect)}"
            for k in self.dedup_key_fields
        )
        has_schema_baseline = self.schema_baseline is not None
        metadata_set = set(self.metadata_fields)

        column_breakdown: dict[str, dict[str, Any]] = {
            col: {
                "role": "METADATA" if col in metadata_set else "COMPARE",
                "mismatched_rows": 0,
                "null_transition_rows": 0,
                "approved_empty_rows": 0,
                "offending_values": [],
                "total_found": 0,
                "truncated": False,
            }
            for col in self.compare_columns
        }
        per_column_pairs: dict[
            str, dict[tuple[str | None, str | None], dict[str, Any]]
        ] = {col: {} for col in self.compare_columns}

        total_joined_rows = 0
        total_mismatched_rows = 0
        total_null_transitions = 0
        total_approved_empty = 0
        environment_summaries: list[dict[str, Any]] = []

        for env_label, relation_name in baseline_targets:
            baseline_rel = _quote_for_dialect(
                relation_name, context.dialect, kind="relation"
            )
            select_parts: list[str] = ["COUNT(*) AS total_joined_rows"]
            mismatch_conditions: list[str] = []
            col_predicates: dict[str, str] = {}

            for idx, col in enumerate(self.compare_columns):
                predicate, null_transition, both_empty = (
                    self._column_mismatch_predicate(
                        col,
                        context.dialect,
                        has_schema_baseline=has_schema_baseline,
                        context=context,
                    )
                )
                col_predicates[col] = predicate
                col_mismatch_expr = f"CASE WHEN {predicate} THEN 1 ELSE 0 END"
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
                select_parts.extend(
                    [
                        f"SUM({col_mismatch_expr}) AS col_mismatch_{idx}",
                        f"SUM({col_null_trans_expr}) AS col_null_trans_{idx}",
                        f"SUM({col_approved_empty_expr}) AS col_approved_empty_{idx}",
                    ]
                )

            any_mismatch_sql = " OR ".join(mismatch_conditions)
            select_parts.append(
                f"SUM(CASE WHEN ({any_mismatch_sql}) THEN 1 ELSE 0 END) AS mismatched_rows"
            )
            query = (
                f"SELECT {', '.join(select_parts)} "
                f"FROM {target_rel} AS t "
                f"INNER JOIN {baseline_rel} AS b ON {join_predicates}"
            )

            try:
                df_agg = context.execute_sql_query(query)
            except CheckExecutionError:
                raise
            except Exception as exc:
                raise CheckExecutionError(
                    f"Cross-table comparison query failed for '{self.name}' ({env_label}): {exc}"
                ) from exc

            row = df_agg.iloc[0].to_dict() if not df_agg.empty else {}
            env_joined = _int_or_zero(row.get("total_joined_rows"))
            env_mismatched = _int_or_zero(row.get("mismatched_rows"))
            total_joined_rows += env_joined
            total_mismatched_rows += env_mismatched

            environment_summaries.append(
                {
                    "environment": env_label,
                    "baseline_relation": relation_name,
                    "joined_rows": env_joined,
                    "mismatched_rows": env_mismatched,
                    "mismatch_ratio": (
                        0.0
                        if env_joined == 0
                        else round(env_mismatched / env_joined, 4)
                    ),
                }
            )

            for idx, col in enumerate(self.compare_columns):
                c_mismatch = _int_or_zero(row.get(f"col_mismatch_{idx}"))
                c_null_trans = _int_or_zero(row.get(f"col_null_trans_{idx}"))
                c_approved_empty = _int_or_zero(row.get(f"col_approved_empty_{idx}"))

                column_breakdown[col]["mismatched_rows"] += c_mismatch
                column_breakdown[col]["null_transition_rows"] += c_null_trans
                column_breakdown[col]["approved_empty_rows"] += c_approved_empty
                total_null_transitions += c_null_trans
                total_approved_empty += c_approved_empty

                if c_mismatch > 0 and self.include_value_samples:
                    found_in_env = self._collect_column_offending_values(
                        context,
                        target_rel=target_rel,
                        baseline_rel=baseline_rel,
                        join_predicates=join_predicates,
                        col=col,
                        col_predicate=col_predicates[col],
                        env_label=env_label,
                        existing_pairs=per_column_pairs[col],
                    )
                    column_breakdown[col]["total_found"] += found_in_env

        fuzzy_diagnostics: dict[str, dict[str, Any]] = {}
        mismatch_samples: list[dict[str, Any]] = []

        for col in self.compare_columns:
            entries = list(per_column_pairs[col].values())[: self.max_sample_values]
            total_found = max(column_breakdown[col]["total_found"], len(entries))
            column_breakdown[col]["total_found"] = total_found
            column_breakdown[col]["truncated"] = total_found > len(entries)
            column_breakdown[col]["offending_values"] = entries

            for entry in entries:
                if len(mismatch_samples) < self.max_sample_values:
                    mismatch_samples.append(
                        {
                            "column": col,
                            "value_a": entry["value_a"],
                            "value_b": entry["value_b"],
                            "environment": entry["environment"],
                            "similarity": entry["similarity"],
                        }
                    )
                val_a = entry["value_a"]
                suggested = entry["suggested_match"] or entry["value_b"]
                sim = entry["similarity"]
                if (
                    val_a is not None
                    and suggested is not None
                    and sim is not None
                    and sim >= self.fuzzy_tolerance
                    and val_a not in fuzzy_diagnostics
                ):
                    fuzzy_diagnostics[val_a] = {
                        "column": col,
                        "suggested_match": suggested,
                        "similarity": sim,
                    }

        mismatch_ratio = (
            0.0 if total_joined_rows == 0 else total_mismatched_rows / total_joined_rows
        )

        metrics: dict[str, Any] = {
            "target_environment": self.target_environment,
            "environments_evaluated": [env for env, _ in baseline_targets],
            "environment_summaries": environment_summaries,
            "baseline_table": self.baseline_table,
            "dedup_key_fields": list(self.dedup_key_fields),
            "metadata_fields": list(self.metadata_fields),
            "baseline_present": has_schema_baseline,
            "baseline_version": (
                self.schema_baseline.version
                if self.schema_baseline is not None
                else None
            ),
            "total_joined_rows": total_joined_rows,
            "matched_rows": max(0, total_joined_rows - total_mismatched_rows),
            "mismatched_rows": total_mismatched_rows,
            "mismatch_ratio": round(mismatch_ratio, 4),
            "null_transition_count": total_null_transitions,
            "approved_empty_count": total_approved_empty,
            "max_offending_values_per_column": self.max_sample_values,
            "column_breakdown": column_breakdown,
            "fuzzy_near_matches": fuzzy_diagnostics,
        }
        if self.include_value_samples:
            metrics["mismatch_samples"] = mismatch_samples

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
            (
                f"Found {total_mismatched_rows} mismatched row(s) across "
                f"{total_joined_rows} joined row(s) in '{self.name}'."
            ),
            metrics,
        )
