"""Compare distinct target values against approved baseline relations."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import replace
from difflib import SequenceMatcher
from typing import Any, Self

from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
)
from datapulse.core.common import (
    CheckStatus,
    ColumnName,
    Identifier,
    ReasonCode,
    Severity,
)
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


def _quote_for_dialect(identifier: str, dialect: str, *, kind: str = "column") -> str:
    quote_char = "`" if dialect == "databricks" else '"'
    if kind == "relation":
        return quote_relation(identifier, quote_char=quote_char)
    return quote_column(identifier, strict_naming=False, quote_char=quote_char)


class CrossTableComparisonCheck(BaseCheck):
    """Compare distinct target values against baseline relations."""

    def __init__(
        self,
        name: str = "cross_table_comparison",
        severity: Severity = Severity.CRITICAL,
        *,
        baseline_table: Identifier,
        dedup_key_fields: Iterable[ColumnName],
        metadata_fields: Iterable[ColumnName],
        compare_columns: Iterable[ColumnName] = (),
        compare_all_columns: bool = False,
        target_environment: TargetEnvironment | None = None,
        environment_catalogs: Mapping[TargetEnvironment, Identifier] | None = None,
        baseline_schema: Identifier | None = None,
        fuzzy_tolerance: float = 0.8,
        max_sample_values: int = DEFAULT_MAX_OFFENDING_VALUES,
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
        self.max_sample_values = max_sample_values
        self.compare_all_columns = compare_all_columns

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        if not isinstance(spec, CrossTableComparisonCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects CrossTableComparisonCheckSpec, got {type(spec).__name__}."
            )
        cls._validate_runtime_deps(runtime_deps, allowed_keys=frozenset())
        return cls(
            name=spec.name,
            severity=spec.severity,
            baseline_table=spec.baseline_table,
            dedup_key_fields=spec.dedup_key_fields,
            metadata_fields=spec.metadata_fields,
            compare_columns=spec.compare_columns,
            compare_all_columns=spec.compare_all_columns,
            target_environment=spec.target_environment,
            environment_catalogs=spec.environment_catalogs,
            baseline_schema=spec.baseline_schema,
            fuzzy_tolerance=spec.fuzzy_tolerance,
            max_sample_values=spec.max_sample_values,
        )

    def _resolve_baseline_targets(
        self, context: QualityGateExecutionContext
    ) -> list[tuple[str, str]]:
        """Resolve ordered `(environment_label, relation_identifier)` targets."""
        target_environment = self.target_environment
        envs = resolve_promotion_environments(target_environment)
        if context.dialect == "duckdb" and context.approved_relation:
            label = self.target_environment or "LOCAL"
            return [(label, context.approved_relation)]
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
                    f"Missing Unity Catalog mapping in 'environment_catalogs'"
                    f"for environment '{env}'."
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
        context.format_relation()
        required_columns = (
            self.dedup_key_fields
            if self.compare_all_columns
            else (*self.dedup_key_fields, *self.compare_columns)
        )
        if self.compare_all_columns:
            missing = set(required_columns) - context.get_table_columns()
            if missing:
                raise CheckConfigurationError(
                    f"Target dataset is missing required comparison columns: {sorted(missing)}."
                )
        else:
            context.require_columns(required_columns)
        baseline_targets = self._resolve_baseline_targets(context)

        for _, relation_name in baseline_targets:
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
            if self.compare_all_columns:
                missing = set(required_columns) - baseline_columns
                if missing:
                    raise CheckConfigurationError(
                        f"Approved dataset is missing required comparison columns: {sorted(missing)}."
                    )
            else:
                replace(
                    context, virtual_table_identifier=relation_name
                ).require_columns(
                    required_columns,
                    available_columns=baseline_columns,
                )

    def _load_distinct_values(
        self,
        context: QualityGateExecutionContext,
        *,
        relation_sql: str,
        column: str,
        relation_label: str,
    ) -> set[str]:
        column_sql = _quote_for_dialect(column, context.dialect)
        cast_type = "STRING" if context.dialect == "databricks" else "VARCHAR"
        normalized_value = f"TRIM(CAST({column_sql} AS {cast_type}))"
        query = (
            f"SELECT DISTINCT {normalized_value} AS val "
            f"FROM {relation_sql} "
            f"WHERE {column_sql} IS NOT NULL"
        )
        try:
            rows = context.con.execute(query).fetchall()
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to retrieve distinct values for column '{column}' from '{relation_label}'."
            ) from exc
        return {str(row[0]).strip() for row in rows if row and row[0] is not None}

    def _request_ids_for_values(
        self,
        context: QualityGateExecutionContext,
        *,
        target_rel: str,
        column: str,
        values: Iterable[str],
        target_columns: set[str],
    ) -> dict[str, list[str]]:
        requested_values = tuple(dict.fromkeys(values))
        request_id_column = (
            self.dedup_key_fields[0] if self.compare_all_columns else "request_id"
        )
        if not requested_values or request_id_column not in target_columns:
            return {}

        column_sql = _quote_for_dialect(column, context.dialect)
        request_id_sql = _quote_for_dialect(request_id_column, context.dialect)
        cast_type = "STRING" if context.dialect == "databricks" else "VARCHAR"
        normalized_value = f"TRIM(CAST({column_sql} AS {cast_type}))"
        quoted_values = ", ".join(
            "'" + value.replace("'", "''") + "'" for value in requested_values
        )
        distinct_query = (
            f"SELECT DISTINCT {normalized_value} AS val, "
            f"CAST({request_id_sql} AS {cast_type}) AS rid "
            f"FROM {target_rel} "
            f"WHERE {column_sql} IS NOT NULL "
            f"AND {request_id_sql} IS NOT NULL "
            f"AND {normalized_value} IN ({quoted_values})"
        )
        query = (
            "SELECT val, rid FROM ("
            "SELECT val, rid, ROW_NUMBER() OVER (PARTITION BY val ORDER BY rid) AS rn "
            f"FROM ({distinct_query}) AS distinct_request_ids"
            ") AS ranked_request_ids WHERE rn <= 30"
        )
        try:
            rows = context.con.execute(query).fetchall()
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to retrieve request identifiers for column '{column}'."
            ) from exc

        request_ids: dict[str, set[str]] = {}
        for row in rows:
            if not row or row[0] is None or row[1] is None:
                continue
            request_ids.setdefault(str(row[0]).strip(), set()).add(str(row[1]))
        return {
            value: sorted(request_ids.get(value, set())) for value in requested_values
        }

    @staticmethod
    def _standalone_value_issues(value: str) -> list[str]:
        issues: list[str] = []
        if "  " in value:
            issues.append("Contains double space")
        if value != value.strip():
            issues.append("Leading/trailing whitespace")
        if re.search(r"[\u2013\u2014\u2018\u2019\u201c\u201d\u00ae\u00a0]", value):
            issues.append("Special unicode characters")
        if re.search(r"[a-z] [a-z]", value) and len(value) > 20:
            parts = value.split()
            for index in range(len(parts) - 1):
                combined = parts[index] + parts[index + 1]
                if combined.isalpha() and len(combined) > 5:
                    issues.append(
                        f'Possible OCR line-break: "{parts[index]} {parts[index + 1]}"'
                    )
                    break
        if value.endswith("...") or value.endswith("-"):
            issues.append("Value appears truncated")
        return issues

    @staticmethod
    def _diagnose_new_value(value: str, field: str) -> str:
        notes: list[str] = []
        trimmed = value.strip()
        if re.search(r"[a-z] [a-z]", trimmed) and len(trimmed) > 5:
            parts = trimmed.split()
            for index in range(len(parts) - 1):
                combined = parts[index] + parts[index + 1]
                if combined.isalpha() and len(combined) > 5:
                    notes.append(
                        f'OCR line-break: "{parts[index]} {parts[index + 1]}" likely "{combined}"'
                    )
                    break
        if re.search(r"\dpm\b", trimmed) or trimmed.endswith("pm"):
            notes.append('Possible OCR misread: "pm" should be "um" (micrometer)')
        if field == "acceptance_criteria":
            has_operator = bool(re.search(r"[<>=]|NMT|NLT|Not more|Not less", trimmed))
            has_number = bool(re.search(r"\d", trimmed))
            if not has_operator and not has_number and len(trimmed) > 3:
                notes.append(
                    "Likely field swap: value has no numeric limit/operator - may be test name"
                )
            elif has_number and not has_operator and len(trimmed) < 10:
                notes.append("Possible field swap: looks like a test component value")
        if trimmed.endswith("...") or trimmed.endswith("-"):
            notes.append("Value appears truncated")
        if not notes:
            notes.append("New value not found in approved baseline")
        return " | ".join(notes)

    def _run_distinct_value_comparison(
        self, context: QualityGateExecutionContext
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        target_rel = context.format_relation()
        target_columns = set(context.get_table_columns())
        baseline_targets = self._resolve_baseline_targets(context)
        baseline_relations: list[tuple[str, str, set[str]]] = []

        for env_label, relation_name in baseline_targets:
            baseline_rel = _quote_for_dialect(
                relation_name, context.dialect, kind="relation"
            )
            try:
                baseline_rows = context.engine.execute(
                    f"DESCRIBE {baseline_rel}"
                ).fetchall()
            except Exception as exc:
                raise CheckExecutionError(
                    f"Baseline relation '{relation_name}' could not be inspected."
                ) from exc
            baseline_columns = {
                str(row[0]).strip()
                for row in baseline_rows
                if row and row[0] and not str(row[0]).startswith("#")
            }
            if not baseline_columns:
                raise CheckExecutionError(
                    f"Baseline relation '{relation_name}' does not exist or has no columns."
                )
            baseline_relations.append((env_label, relation_name, baseline_columns))

        unmatched_target: list[str] = []
        unmatched_baseline: list[str] = []
        if self.compare_all_columns:
            baseline_columns = set.intersection(
                *(columns for _, _, columns in baseline_relations)
            )
            fields = tuple(sorted(target_columns & baseline_columns))
            unmatched_target = sorted(target_columns - baseline_columns)
            unmatched_baseline = sorted(baseline_columns - target_columns)
            if not fields:
                raise CheckExecutionError(
                    "Target and approved datasets have no shared columns."
                )
        else:
            fields = tuple(
                dict.fromkeys(
                    (
                        *self.dedup_key_fields,
                        *self.metadata_fields,
                        *self.compare_columns,
                    )
                )
            )
        metadata_fields = set(self.metadata_fields)
        field_results: list[dict[str, Any]] = []
        column_breakdown: dict[str, dict[str, Any]] = {}
        fuzzy_near_matches: dict[str, dict[str, Any]] = {}

        for field in fields:
            approved_values: set[str] = set()
            for _, relation_name, baseline_columns in baseline_relations:
                if field not in baseline_columns:
                    continue
                baseline_rel = _quote_for_dialect(
                    relation_name, context.dialect, kind="relation"
                )
                approved_values.update(
                    self._load_distinct_values(
                        context,
                        relation_sql=baseline_rel,
                        column=field,
                        relation_label=relation_name,
                    )
                )

            unapproved_values = (
                self._load_distinct_values(
                    context,
                    relation_sql=target_rel,
                    column=field,
                    relation_label="target",
                )
                if field in target_columns
                else set()
            )
            sorted_approved = sorted(approved_values)
            sorted_unapproved = sorted(unapproved_values)
            field_type = (
                "METADATA"
                if field in metadata_fields
                else "DEDUP KEY"
                if field in self.dedup_key_fields
                else "COMPARE"
            )
            exact_matches: list[str] = []
            fuzzy_matches: list[dict[str, Any]] = []
            new_values: list[dict[str, Any]] = []
            standalone_issues: list[dict[str, Any]] = []

            if not unapproved_values:
                field_status = "SKIP"
            elif not approved_values:
                for value in sorted_unapproved:
                    issues = self._standalone_value_issues(value)
                    if issues:
                        standalone_issues.append(
                            {
                                "unapproved": value,
                                "best_candidate": None,
                                "best_score": 0,
                                "diagnosis": " | ".join(issues),
                            }
                        )
                field_status = "WARN" if standalone_issues else "SKIP"
            else:
                for value in sorted_unapproved:
                    if value in approved_values:
                        exact_matches.append(value)
                        continue

                    best_candidate: str | None = None
                    best_score = 0
                    for approved_value in sorted_approved:
                        score = int(
                            SequenceMatcher(
                                None, value.lower(), approved_value.lower()
                            ).ratio()
                            * 100
                        )
                        if score > best_score:
                            best_score = score
                            best_candidate = approved_value

                    if best_candidate is not None and (
                        best_score / 100.0 >= self.fuzzy_tolerance
                    ):
                        fuzzy_matches.append(
                            {
                                "unapproved": value,
                                "approved_match": best_candidate,
                                "score": best_score,
                            }
                        )
                    else:
                        new_values.append(
                            {
                                "unapproved": value,
                                "best_candidate": None,
                                "best_score": best_score,
                                "diagnosis": self._diagnose_new_value(value, field),
                            }
                        )

                if new_values:
                    field_status = "FAIL"
                elif fuzzy_matches:
                    field_status = "WARN"
                else:
                    field_status = "PASS"

            id_values = [
                item["unapproved"]
                for item in (*fuzzy_matches[:10], *new_values[:10], *standalone_issues)
            ]
            request_ids_by_value = self._request_ids_for_values(
                context,
                target_rel=target_rel,
                column=field,
                values=id_values,
                target_columns=target_columns,
            )

            reported_fuzzy = [
                {
                    **item,
                    "request_ids": request_ids_by_value.get(item["unapproved"], []),
                }
                for item in fuzzy_matches[:10]
            ]
            reported_new = [
                {
                    **item,
                    "request_ids": request_ids_by_value.get(item["unapproved"], []),
                }
                for item in new_values[:10]
            ]
            reported_standalone = [
                {
                    **item,
                    "request_ids": request_ids_by_value.get(item["unapproved"], []),
                }
                for item in standalone_issues
            ]
            field_request_ids = sorted(
                {
                    request_id
                    for ids in request_ids_by_value.values()
                    for request_id in ids
                }
            )
            offending_values = (
                [
                    {
                        "value_a": item["unapproved"],
                        "value_b": item["approved_match"],
                        "environment": None,
                        "similarity": item["score"] / 100.0,
                        "request_ids": item["request_ids"],
                    }
                    for item in reported_fuzzy
                ]
                + [
                    {
                        "value_a": item["unapproved"],
                        "value_b": item["best_candidate"],
                        "environment": None,
                        "similarity": item["best_score"] / 100.0,
                        "request_ids": item["request_ids"],
                    }
                    for item in reported_new
                ]
                + [
                    {
                        "value_a": item["unapproved"],
                        "value_b": None,
                        "environment": None,
                        "similarity": None,
                        "request_ids": item["request_ids"],
                    }
                    for item in reported_standalone
                ]
            )
            details = {
                "exact": exact_matches[:5],
                "fuzzy": reported_fuzzy,
                "new": reported_new or reported_standalone,
            }
            field_result = {
                "field": field,
                "field_type": field_type,
                "approved_distinct": len(approved_values),
                "unapproved_distinct": len(unapproved_values),
                "exact_matches": len(exact_matches),
                "new_values": (
                    len(standalone_issues) if not approved_values else len(new_values)
                ),
                "fuzzy_matches": len(fuzzy_matches),
                "no_match": len(new_values),
                "status": field_status,
                "request_ids": field_request_ids,
                "details": details,
            }
            field_results.append(field_result)
            column_breakdown[field] = {
                "role": field_type,
                "status": field_status,
                "approved_distinct": len(approved_values),
                "unapproved_distinct": len(unapproved_values),
                "exact_matches": len(exact_matches),
                "fuzzy_matches": len(fuzzy_matches),
                "new_values": field_result["new_values"],
                "no_match": len(new_values),
                "offending_values": offending_values[: self.max_sample_values],
                "total_found": len(fuzzy_matches)
                + len(new_values)
                + len(standalone_issues),
                "truncated": (
                    len(fuzzy_matches) + len(new_values) + len(standalone_issues)
                    > min(len(offending_values), self.max_sample_values)
                ),
            }
            for item in reported_fuzzy:
                fuzzy_near_matches[item["unapproved"]] = {
                    "column": field,
                    "suggested_match": item["approved_match"],
                    "similarity": item["score"] / 100.0,
                }

        status_counts = {
            status: sum(1 for result in field_results if result["status"] == status)
            for status in ("PASS", "WARN", "FAIL", "SKIP")
        }
        new_value_count = sum(result["no_match"] for result in field_results)
        fuzzy_match_count = sum(result["fuzzy_matches"] for result in field_results)
        exact_match_count = sum(result["exact_matches"] for result in field_results)
        metrics: dict[str, Any] = {
            "target_environment": self.target_environment,
            "environments_evaluated": [env for env, _, _ in baseline_relations],
            "baseline_table": self.baseline_table,
            "dedup_key_fields": list(self.dedup_key_fields),
            "metadata_fields": list(self.metadata_fields),
            "fuzzy_tolerance": self.fuzzy_tolerance,
            "field_count": len(field_results),
            "status_counts": status_counts,
            "exact_match_count": exact_match_count,
            "fuzzy_match_count": fuzzy_match_count,
            "new_value_count": new_value_count,
            "field_results": field_results,
            "column_breakdown": column_breakdown,
            "fuzzy_near_matches": fuzzy_near_matches,
        }
        if self.compare_all_columns:
            metrics["target_only_columns"] = unmatched_target
            metrics["approved_only_columns"] = unmatched_baseline
            if not any(
                result["approved_distinct"] and result["unapproved_distinct"]
                for result in field_results
            ):
                raise CheckExecutionError(
                    "No shared columns contain comparable non-null values."
                )
        if any(result["status"] == "FAIL" for result in field_results):
            return (
                CheckStatus.FAILED,
                ReasonCode.UNAPPROVED_VALUE_FOUND,
                (
                    f"Found {new_value_count} unapproved value(s) across "
                    f"{status_counts['FAIL']} field(s); "
                    f"{fuzzy_match_count} fuzzy match(es) are warnings."
                ),
                metrics,
            )
        return (
            CheckStatus.PASSED,
            None,
            (
                f"Cross-table value comparison completed: "
                f"{status_counts['WARN']} warning field(s), "
                f"{status_counts['SKIP']} skipped field(s), "
                f"{status_counts['PASS']} passing field(s)."
            ),
            metrics,
        )

    def run_check(
        self, context: QualityGateExecutionContext
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        self._validate_config()
        if self.compare_all_columns:
            row = context.engine.execute(
                f"SELECT 1 FROM {context.format_relation()} LIMIT 1"
            ).fetchone()
            if row is None:
                return (
                    CheckStatus.SKIPPED,
                    ReasonCode.EMPTY_TARGET,
                    "Not assessed because the target scope contains no rows.",
                    {},
                )
        return self._run_distinct_value_comparison(context)
