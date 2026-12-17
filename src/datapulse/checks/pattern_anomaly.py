"""Validate configured pattern rules and domain-specific anomaly families.

Generic pattern rules use SQL pushdown over selected columns. Domain rules scan only
recognized fields and can compare against configured source relations.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

import pandas as pd

from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.common import CheckStatus, ColumnName, ReasonCode, Severity
from datapulse.core.domain_patterns import (
    EMBEDDED_UOM_PATTERN,
    MISSING_UOM_SPACE_PATTERN,
    MULTI_SPACE_PATTERN,
    NUMERIC_VALUE_PATTERN,
    SPECIAL_CHAR_PATTERN,
    SURROUNDING_WHITESPACE_PATTERN,
    is_numeric_sql_type,
)
from datapulse.core.events import PatternComplianceEvent
from datapulse.core.sql_utils import (
    quote_char_for_dialect,
    quote_column,
    quote_relation,
    validate_column_name,
)
from datapulse.spec.specifications import CheckSpec, DataPatternAnomalyCheckSpec

# Each column contributes (conditions + 2) expressions to one SELECT. Batching keeps
# wide tables (hundreds of columns) under engine expression/plan-size limits, at the
# cost of one table scan per batch instead of one per run.
_MAX_COLUMNS_PER_QUERY: int = 50

# Cap on column names echoed into human-readable messages; full detail lives in metrics.
_MESSAGE_NAME_LIMIT: int = 5
_DOMAIN_SAMPLE_LIMIT: int = 100
_WHITESPACE_FIELDS = (
    "recorded_value",
    "recorded_value_text",
    "acceptance_criteria",
    "condition",
    "test_item",
    "test_item_component",
    "manufacturing_stage_node",
    "manufacturing_site_name",
    "formulation",
)
_SPECIAL_CHAR_FIELDS = (
    "condition",
    "acceptance_criteria",
    "manufacturing_site_name",
    "formulation",
    "stability_protocol",
    "specification_number",
)
_DATE_CANDIDATE_FIELDS = (
    "recorded_value",
    "recorded_value_text",
    "acceptance_criteria",
    "condition",
    "stability_protocol",
    "specification_number",
    "template_name",
    "method_number",
)
_DOMAIN_TARGET_FIELDS = tuple(
    dict.fromkeys(
        (
            "request_id",
            *_WHITESPACE_FIELDS,
            *_SPECIAL_CHAR_FIELDS,
            *_DATE_CANDIDATE_FIELDS,
            "test_item_component_key",
            "uom",
            "created_on",
            "approved_on",
        )
    )
)
_SPECIAL_CHAR_RULES = (
    ("\u2013", "en-dash instead of hyphen"),
    ("\u2014", "em-dash instead of hyphen"),
    ("\u2018", "smart single quotes"),
    ("\u2019", "smart single quotes"),
    ("\u201c", "smart double quotes"),
    ("\u201d", "smart double quotes"),
    ("\u00ae", "registered symbol (may cause join mismatch)"),
    ("\u00a0", "non-breaking space"),
)
_DATE_FORMATS = (
    ("YYYY-MM-DD", r"^\d{4}-\d{2}-\d{2}"),
    ("DD/MM/YYYY", r"^\d{2}/\d{2}/\d{4}"),
    ("DD-Mon-YYYY", r"^\d{1,2}-[A-Za-z]{3}-\d{4}"),
    ("DD Mon YYYY", r"^\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}"),
    ("Mon DD, YYYY", r"^[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}"),
    ("YYYYMMDD", r"^[0-9]{8}[^0-9]"),
    ("DD.MM.YYYY", r"^\d{2}\.\d{2}\.\d{4}"),
)
_DATE_LIKE_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}|^\d{2}[/\.]\d{2}[/\.]\d{4}|"
    r"^\d{1,2}-[A-Za-z]{3}-\d{4}|^\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}|"
    r"^[A-Za-z]{3,9}\s+\d{1,2}|^[0-9]{8}[^0-9]"
)
_EMBEDDED_UOM_PATTERN = re.compile(
    r"^[0-9.\-\s]+(mg/[mM][lL]|\s*%\s*$|\s*[pP][hH]$|"
    r"\s*[kK][dD]a|\s*[cC][fF][uU]|\s*[mM][pP][aA]|"
    r"\s*[cC][pP]$)"
)
_ACCEPTANCE_PATTERN = re.compile(r"[\u2265\u2264\u2013]|\d\s+%")
_MIXED_SPACING_PATTERN = re.compile(r"\d\s/\s\d")
_SLASH_PATTERN = re.compile(r"\d\s*/\s*\d")


@dataclass(frozen=True)
class _ColumnResult:
    """Parsed, validated aggregate counts for a single audited column."""

    audited_records: int
    anomalous_records: int
    total_violations: int
    violation_counts: dict[str, int]

    @property
    def anomaly_ratio(self) -> float:
        return (
            self.anomalous_records / self.audited_records
            if self.audited_records
            else 0.0
        )


def _is_strict_int(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return type(value).__name__.startswith(("int", "uint")) and not isinstance(
        value, float
    )


def _coerce_strict_int(value: Any, *, field_name: str) -> int:
    if value is None or not _is_strict_int(value):
        raise CheckExecutionError(
            f"Invalid aggregate value for '{field_name}': expected integer, "
            f"got {type(value).__name__}."
        )
    return int(value)


def _validate_ratio_threshold(value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise CheckConfigurationError(
            "max_anomaly_ratio must be a finite numeric value between 0.0 and 1.0."
        )
    ratio = float(value)
    if not 0.0 <= ratio <= 1.0:
        raise CheckConfigurationError("max_anomaly_ratio must be between 0.0 and 1.0.")
    return ratio


def _normalize_columns(columns: Sequence[str] | None) -> tuple[str, ...] | None:
    """Normalize the `columns` argument; None means 'audit every column'."""
    if columns is None:
        return None
    # A bare string is a Sequence of characters; tuple("abc") would silently audit
    # columns "a", "b", "c".
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise CheckConfigurationError(
            "columns must be None (all columns) or a sequence of column names."
        )
    if len(columns) == 0:
        # An empty sequence must never be reinterpreted as "all columns".
        raise CheckConfigurationError(
            "columns must contain at least one name; pass None to audit every column."
        )
    normalized = tuple(columns)
    duplicates = sorted(name for name, n in Counter(normalized).items() if n > 1)
    if duplicates:
        raise CheckConfigurationError(
            f"Duplicate columns are not permitted: {duplicates}"
        )
    return normalized


def _summarize_names(names: Sequence[str], limit: int = _MESSAGE_NAME_LIMIT) -> str:
    shown = ", ".join(f"'{n}'" for n in names[:limit])
    remaining = len(names) - limit
    return f"{shown} and {remaining} more" if remaining > 0 else shown


def _extract_single_row(cursor: Any, expected_count: int) -> tuple[Any, ...]:
    if cursor is None or not hasattr(cursor, "fetchall"):
        raise CheckExecutionError("Query result object does not support fetchall().")

    rows = cursor.fetchall()
    if not rows:
        raise CheckExecutionError("Pattern compliance query returned no rows.")
    if len(rows) != 1:
        raise CheckExecutionError(
            f"Pattern compliance query returned {len(rows)} rows; expected 1."
        )

    row = rows[0]
    if not isinstance(row, Sequence) or isinstance(row, (str, bytes, bytearray)):
        raise CheckExecutionError(
            "Pattern compliance query row is not a value sequence."
        )
    if len(row) != expected_count:
        raise CheckExecutionError(
            f"Pattern compliance query returned {len(row)} columns; expected {expected_count}."
        )

    return tuple(row)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _text_value(value: Any) -> str | None:
    return None if _is_missing(value) else str(value)


def _values_for_field(
    records: Sequence[Mapping[str, Any]], field: str
) -> list[str]:
    values = []
    for row in records:
        value = _text_value(row.get(field))
        if value is not None:
            values.append(value)
    return values


def _domain_value_issues(
    records: Sequence[Mapping[str, Any]], table_label: str
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    request_id_maps: dict[str, dict[str, list[str]]] = {}

    def add(field: str, value: str, issue: str, detail: str) -> None:
        if field not in request_id_maps:
            ids_by_value: dict[str, set[str]] = {}
            for row in records:
                row_value = _text_value(row.get(field))
                request_id = row.get("request_id")
                if row_value is not None and not _is_missing(request_id):
                    ids_by_value.setdefault(row_value, set()).add(str(request_id))
            request_id_maps[field] = {
                row_value: sorted(ids)[:30] for row_value, ids in ids_by_value.items()
            }
        issues.append(
            {
                "table": table_label,
                "field": field,
                "value": value,
                "issue": issue,
                "detail": detail,
                "request_ids": request_id_maps[field].get(value, []),
            }
        )

    for field in _WHITESPACE_FIELDS:
        counts = Counter(_values_for_field(records, field))
        multi_space_values = {
            value for value in counts if re.search(r"  +", value)
        }
        for value in sorted(multi_space_values):
            add(
                field,
                value,
                "MULTI_SPACE",
                f"Contains {value.count('  ') + 1}+ consecutive spaces",
            )
        for value in sorted(
            value
            for value in counts
            if value != value.strip() and value not in multi_space_values
        ):
            leading = len(value) - len(value.lstrip())
            trailing = len(value) - len(value.rstrip())
            details = []
            if leading:
                details.append(f"{leading} leading")
            if trailing:
                details.append(f"{trailing} trailing")
            add(field, value, "WHITESPACE_PAD", ", ".join(details))

    condition_counts = Counter(_values_for_field(records, "condition"))
    for value, count in condition_counts.items():
        flags = []
        if "+-" in value or "+/-" in value:
            flags.append("non-standard plus-minus (should be +/-)")
        if (
            _SLASH_PATTERN.search(value)
            and _MIXED_SPACING_PATTERN.search(value)
            and re.search(r"\d/\d", value)
        ):
            flags.append("mixed spacing around /")
        if flags:
            add("condition", value, "CONDITION_FORMAT", "; ".join(flags) + f" [{count} rows]")

    for field in _SPECIAL_CHAR_FIELDS:
        counts = Counter(_values_for_field(records, field))
        for value, count in counts.items():
            flags = [
                description
                for char, description in _SPECIAL_CHAR_RULES
                if char in value
            ]
            if flags:
                add(field, value, "SPECIAL_CHAR", "; ".join(dict.fromkeys(flags)) + f" [{count} rows]")

    embedded_counts = Counter(
        value
        for value in _values_for_field(records, "recorded_value")
        if _EMBEDDED_UOM_PATTERN.match(value)
    )
    for value in list(embedded_counts)[:20]:
        add(
            "recorded_value",
            value,
            "EMBEDDED_UOM",
            "Numeric value contains unit text - UOM should be in separate field",
        )

    criteria_counts = Counter(_values_for_field(records, "acceptance_criteria"))
    for value, count in criteria_counts.items():
        if not _ACCEPTANCE_PATTERN.search(value):
            continue
        flags = []
        if "\u2265" in value:
            flags.append("Unicode >= (consider >= for consistency)")
        if "\u2264" in value:
            flags.append("Unicode <= (consider <= for consistency)")
        if re.search(r"\d\s+%", value) and count > 5:
            flags.append("space before % symbol")
        if "\u2013" in value:
            flags.append("en-dash in range (use hyphen for consistency)")
        if flags:
            add(
                "acceptance_criteria",
                value,
                "CRITERIA_FORMAT",
                "; ".join(flags) + f" [{count} rows]",
            )

    for field in _DATE_CANDIDATE_FIELDS:
        counts = Counter(
            value
            for value in _values_for_field(records, field)
            if _DATE_LIKE_PATTERN.search(value)
        )
        formats: dict[str, list[tuple[str, int]]] = {}
        mixed_separators: list[tuple[str, int, set[str]]] = []
        for value, count in counts.items():
            for format_name, pattern in _DATE_FORMATS:
                if re.search(pattern, value.strip()):
                    formats.setdefault(format_name, []).append((value, count))
                    break
            separators = set(re.findall(r"\d([-/\.])\d", value))
            if len(separators) > 1 and len(re.findall(r"\d([-/\.])\d", value)) >= 2:
                mixed_separators.append((value, count, separators))
        if len(formats) > 1:
            examples = [
                f"{format_name}: {entries[0][0]}"
                for format_name, entries in list(formats.items())[:4]
            ]
            total_rows = sum(
                count for entries in formats.values() for _, count in entries
            )
            add(
                field,
                f"{len(formats)} formats detected",
                "DATE_FORMAT_MIX",
                f"{'; '.join(examples)} [{total_rows} rows total]",
            )
        for value, count, separators in mixed_separators:
            add(
                field,
                value,
                "DATE_SEPARATOR_MIX",
                f"Mixed separators: {sorted(separators)} [{count} rows]",
            )

    for field in ("created_on", "approved_on"):
        timestamp_values: list[tuple[Mapping[str, Any], str]] = []
        for row in records:
            timestamp_value = _text_value(row.get(field))
            if timestamp_value is not None:
                timestamp_values.append((row, timestamp_value))
        date_only_ids: set[str] = set()
        date_only_count = has_time_count = 0
        for row, value in timestamp_values:
            parsed = pd.to_datetime(pd.Series([value]), errors="coerce").iloc[0]
            if pd.isna(parsed):
                continue
            if parsed.strftime("%H:%M:%S") == "00:00:00":
                date_only_count += 1
                if not _is_missing(row.get("request_id")):
                    date_only_ids.add(str(row["request_id"]))
            else:
                has_time_count += 1
        if date_only_count and has_time_count:
            issues.append(
                {
                    "table": table_label,
                    "field": field,
                    "value": f"Mixed time precision in {field}",
                    "issue": "TIMESTAMP_PRECISION",
                    "detail": (
                        f"DATE_ONLY: {date_only_count}, HAS_TIME: {has_time_count} "
                        "- some rows have truncated timestamps"
                    ),
                    "request_ids": sorted(date_only_ids)[:30],
                }
            )

    return issues


class PatternAnomalyCheck(BaseCheck):
    """Evaluate generic pattern rules or a fixed set of domain-specific checks.

    Generic rules judge each column against `max_anomaly_ratio`; domain rules fail when
    any configured detector reports an issue.
    """

    def __init__(
        self,
        name: str = "pattern_compliance_check",
        severity: Severity = Severity.WARNING,
        *,
        columns: Sequence[ColumnName] | None = None,
        pattern: str | None = None,
        check_domain_rules: bool = False,
        uom_comparison_table: str | None = None,
        check_whitespace: bool = True,
        check_special_chars: bool = False,
        check_embedded_uom: bool = False,
        check_missing_uom_space: bool = False,
        audit_date_formats: bool = False,
        check_numeric_pattern: bool = False,
        max_anomaly_ratio: float = 0.0,
    ) -> None:
        super().__init__(name=name, severity=severity)
        self.columns: tuple[str, ...] | None = _normalize_columns(columns)
        self.pattern = pattern
        self.check_domain_rules = bool(check_domain_rules)
        self.uom_comparison_table = uom_comparison_table
        self.check_whitespace = bool(check_whitespace)
        self.check_special_chars = bool(check_special_chars)
        self.check_embedded_uom = bool(check_embedded_uom)
        self.check_missing_uom_space = bool(check_missing_uom_space)
        self.audit_date_formats = bool(audit_date_formats)
        self.check_numeric_pattern = bool(check_numeric_pattern)
        self.max_anomaly_ratio = max_anomaly_ratio
        self._validate_configuration()

    def _validate_configuration(self, quote_char: str = '"') -> None:
        # Explicit columns are validated here; in all-columns mode the names come from
        # the engine catalog and are quoted at query-build time.
        for column in self.columns or ():
            if not isinstance(column, str):
                raise CheckConfigurationError(
                    f"Target column must be a string, got {type(column).__name__}."
                )
            validate_column_name(column)
            quote_column(column, strict_naming=False, quote_char=quote_char)
        self.max_anomaly_ratio = _validate_ratio_threshold(self.max_anomaly_ratio)

        pattern = self.pattern
        if pattern is not None and not isinstance(pattern, str):
            raise CheckConfigurationError(
                f"Pattern must be a string or None, got {type(pattern).__name__}."
            )
        if pattern is not None and pattern.strip():
            has_pattern = True
            try:
                re.compile(pattern)
            except re.error as exc:
                raise CheckConfigurationError(
                    "Invalid regex pattern supplied for pattern anomaly check."
                ) from exc
        else:
            has_pattern = False

        if self.check_domain_rules and (
            self.columns is not None
            or has_pattern
            or self.check_whitespace
            or self.check_special_chars
            or self.check_embedded_uom
            or self.check_missing_uom_space
            or self.audit_date_formats
            or self.check_numeric_pattern
        ):
            raise CheckConfigurationError(
                "Domain-specific scans cannot be combined with columns, a pattern, "
                "or generic structural rules."
            )

        has_flag = any(
            (
                self.check_whitespace,
                self.check_special_chars,
                self.check_embedded_uom,
                self.check_missing_uom_space,
                self.audit_date_formats,
                self.check_numeric_pattern,
                self.check_domain_rules,
            )
        )
        if not has_pattern and not has_flag:
            raise CheckConfigurationError(
                "At least one pattern or structural rule must be active."
            )

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        cls._validate_runtime_deps(runtime_deps, allowed_keys=frozenset())
        if not isinstance(spec, DataPatternAnomalyCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects DataPatternAnomalyCheckSpec, "
                f"got {type(spec).__name__}."
            )
        return cls(
            name=spec.name,
            severity=spec.severity,
            columns=spec.columns,
            pattern=spec.pattern,
            check_domain_rules=spec.check_domain_rules,
            uom_comparison_table=spec.uom_comparison_table,
            check_whitespace=spec.check_whitespace,
            check_special_chars=spec.check_special_chars,
            check_embedded_uom=spec.check_embedded_uom,
            check_missing_uom_space=spec.check_missing_uom_space,
            audit_date_formats=spec.audit_date_formats,
            max_anomaly_ratio=spec.max_anomaly_ratio,
        )

    def _inspect_catalog_types(
        self, context: QualityGateExecutionContext
    ) -> dict[str, str]:
        """Return relation column types in catalog order."""
        try:
            # get_column_types() returns an insertion-ordered dict; get_table_columns()
            # returns a set, which would make batching and reports non-deterministic.
            return dict(context.get_column_types())
        except CheckExecutionError:
            raise
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to inspect columns for relation '{context.view_name}'."
            ) from exc

    def _resolve_target_columns_with_types(
        self, context: QualityGateExecutionContext
    ) -> tuple[tuple[str, ...], dict[str, str]]:
        """Return target columns and catalog types, validating explicit names."""
        col_types = self._inspect_catalog_types(context)
        available = tuple(col_types.keys())

        if self.columns is None:
            return available, col_types

        available_set = set(available)
        missing = [c for c in self.columns if c not in available_set]
        if missing:
            self.logger.warning(
                PatternComplianceEvent.COLUMN_NOT_FOUND,
                extra={"check_name": self.name, "column_count": len(missing)},
            )
            raise CheckValidationError(
                f"Column(s) {_summarize_names(missing)} do not exist in target "
                f"relation '{context.view_name}'."
            )
        return self.columns, col_types

    def _resolve_target_columns(
        self, context: QualityGateExecutionContext
    ) -> tuple[str, ...]:
        """Return the columns to audit, in catalog order when auditing all columns."""
        targets, _ = self._resolve_target_columns_with_types(context)
        return targets

    def _failing_columns(self, results: Mapping[str, _ColumnResult]) -> list[str]:
        return [
            column
            for column, result in results.items()
            if result.audited_records > 0
            and result.anomaly_ratio > self.max_anomaly_ratio
        ]

    def _build_metrics(self, results: Mapping[str, _ColumnResult]) -> dict[str, Any]:
        """Aggregate per-column results.

        `audited_records` / `anomalous_records` are cell-level sums across columns.
        `anomaly_ratio` is the WORST column ratio, because that is the value judged
        against `max_anomaly_ratio`. Per-column detail is emitted only for columns
        with anomalies so metrics stay bounded on wide tables.
        """
        audited = {c: r for c, r in results.items() if r.audited_records > 0}
        violation_totals: Counter[str] = Counter()
        for result in audited.values():
            violation_totals.update(result.violation_counts)

        return {
            "columns_scanned": len(results),
            "columns_audited": len(audited),
            "columns_skipped_all_null": len(results) - len(audited),
            "audited_records": sum(r.audited_records for r in audited.values()),
            "anomalous_records": sum(r.anomalous_records for r in audited.values()),
            "anomaly_ratio": max(
                (r.anomaly_ratio for r in audited.values()), default=0.0
            ),
            "max_anomaly_ratio": self.max_anomaly_ratio,
            "total_violations": sum(r.total_violations for r in audited.values()),
            "violation_counts": dict(violation_totals),
            "failing_columns": self._failing_columns(results),
            "column_results": {
                column: {
                    "audited_records": r.audited_records,
                    "anomalous_records": r.anomalous_records,
                    "anomaly_ratio": r.anomaly_ratio,
                    "violation_counts": r.violation_counts,
                }
                for column, r in audited.items()
                if r.anomalous_records > 0
            },
        }

    def _build_conditions(
        self,
        context: QualityGateExecutionContext,
        col_expr: str,
        *,
        is_numeric: bool = False,
    ) -> dict[str, str]:
        """Map each active rule's metric name to its SQL violation predicate."""
        if is_numeric and self.check_numeric_pattern:
            return {
                "numeric_pattern_mismatch_count": (
                    f"NOT ({context.sql_regex_match(col_expr, NUMERIC_VALUE_PATTERN)})"
                )
            }

        conditions: dict[str, str] = {}

        if self.pattern is not None and self.pattern.strip():
            conditions["regex_mismatch_count"] = (
                f"NOT ({context.sql_regex_match(col_expr, self.pattern)})"
            )
        if self.check_whitespace:
            conditions["multi_spacing_count"] = context.sql_regex_match(
                col_expr, MULTI_SPACE_PATTERN
            )
            conditions["surrounding_whitespace_count"] = context.sql_regex_match(
                col_expr, SURROUNDING_WHITESPACE_PATTERN
            )
        if self.check_special_chars:
            conditions["unexpected_special_chars"] = context.sql_regex_match(
                col_expr, SPECIAL_CHAR_PATTERN
            )
        if self.check_embedded_uom:
            conditions["embedded_uom_count"] = context.sql_regex_match(
                col_expr, EMBEDDED_UOM_PATTERN
            )
        if self.check_missing_uom_space:
            conditions["missing_uom_space_count"] = context.sql_regex_match(
                col_expr, MISSING_UOM_SPACE_PATTERN
            )
        if self.audit_date_formats:
            conditions["non_conforming_date_count"] = (
                f"NOT ({context.sql_valid_mdy_date(col_expr)})"
            )

        if not conditions:
            raise CheckConfigurationError("No active pattern conditions configured.")
        return conditions

    def _build_compliance_query(
        self,
        context: QualityGateExecutionContext,
        safe_table: str,
        safe_cols: Sequence[str],
        *,
        column_types: Mapping[str, str] | None = None,
        batch_columns: Sequence[str] | None = None,
    ) -> tuple[str, list[str]]:
        """Build one single-row aggregate query covering a batch of columns.

        Row layout per column block: [audited, *rule_counts, anomalous]. Aliases are
        positional (`c0_...`) because real column names ("Customer ID") are not safe
        to reuse as SQL aliases.
        """
        metric_selects: list[str] = []
        metric_names: list[str] = []
        raw_names = batch_columns or safe_cols

        for idx, (raw_col, safe_col) in enumerate(zip(raw_names, safe_cols)):
            col_is_numeric = bool(
                column_types and is_numeric_sql_type(column_types.get(raw_col))
            )
            col_expr = context.sql_cast_string(safe_col)
            conditions = self._build_conditions(
                context, col_expr, is_numeric=col_is_numeric
            )
            metric_names = list(conditions.keys())

            metric_selects.append(f"COUNT({safe_col}) AS c{idx}_audited_records")
            for metric_name, predicate in conditions.items():
                metric_selects.append(
                    f"COALESCE(SUM(CASE WHEN {safe_col} IS NOT NULL AND ({predicate}) "
                    f"THEN 1 ELSE 0 END), 0) AS c{idx}_{metric_name}"
                )

            combined_predicate = " OR ".join(
                f"({pred})" for pred in conditions.values()
            )
            metric_selects.append(
                f"COALESCE(SUM(CASE WHEN {safe_col} IS NOT NULL AND ({combined_predicate}) "
                f"THEN 1 ELSE 0 END), 0) AS c{idx}_anomalous_records"
            )

        query = f"SELECT {', '.join(metric_selects)} FROM {safe_table}"
        return query, metric_names

    def _parse_compliance_counts(
        self,
        row: tuple[Any, ...],
        metric_names: list[str],
        column: str,
    ) -> _ColumnResult:
        """Parse one column's block of the result row: [audited, *rules, anomalous]."""
        audited_records = _coerce_strict_int(
            row[0], field_name=f"{column}.audited_records"
        )
        if audited_records < 0:
            raise CheckExecutionError(
                f"Invalid audited_records count ({audited_records}) for column "
                f"'{column}': must be non-negative."
            )

        violation_counts: dict[str, int] = {}
        for idx, metric_name in enumerate(metric_names, start=1):
            hits = _coerce_strict_int(row[idx], field_name=f"{column}.{metric_name}")
            if hits < 0 or hits > audited_records:
                raise CheckExecutionError(
                    f"Invalid count ({hits}) for '{metric_name}' in column '{column}': "
                    f"must be between 0 and audited_records ({audited_records})."
                )
            if hits > 0:
                violation_counts[metric_name] = hits

        anomalous_records = _coerce_strict_int(
            row[-1], field_name=f"{column}.anomalous_records"
        )
        if anomalous_records < 0 or anomalous_records > audited_records:
            raise CheckExecutionError(
                f"Invalid anomalous_records count ({anomalous_records}) for column "
                f"'{column}': must be between 0 and audited_records ({audited_records})."
            )

        return _ColumnResult(
            audited_records=audited_records,
            anomalous_records=anomalous_records,
            total_violations=sum(violation_counts.values()),
            violation_counts=violation_counts,
        )

    @staticmethod
    def _quoted_relation(
        context: QualityGateExecutionContext, relation_name: str
    ) -> str:
        quote_char = "`" if context.dialect == "databricks" else '"'
        return quote_relation(relation_name, quote_char=quote_char)

    def _relation_columns(
        self, context: QualityGateExecutionContext, relation_name: str
    ) -> set[str]:
        safe_relation = self._quoted_relation(context, relation_name)
        query = (
            f"DESCRIBE {safe_relation}"
            if context.dialect == "databricks"
            else f"PRAGMA table_info({safe_relation})"
        )
        try:
            rows = context.engine.execute(query).fetchall()
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to inspect pattern source relation '{relation_name}'."
            ) from exc
        if context.dialect == "databricks":
            return {
                str(row[0]).strip()
                for row in rows
                if row and row[0] and not str(row[0]).startswith("#")
            }
        return {
            str(row[1]).strip()
            for row in rows
            if row and len(row) > 1 and row[1] is not None
        }

    def _read_domain_rows(
        self,
        context: QualityGateExecutionContext,
        relation_name: str,
        fields: Sequence[str],
    ) -> tuple[set[str], list[dict[str, Any]]]:
        safe_relation = self._quoted_relation(context, relation_name)
        available = self._relation_columns(context, relation_name)
        selected = [field for field in fields if field in available]
        if not selected:
            return available, []
        quote_char = "`" if context.dialect == "databricks" else '"'
        projections = []
        for field in selected:
            safe_column = quote_column(
                field, strict_naming=False, quote_char=quote_char
            )
            projections.append(
                f"{context.sql_cast_string(safe_column)} AS {safe_column}"
            )
        try:
            frame = context.execute_sql_query(
                f"SELECT {', '.join(projections)} FROM {safe_relation}"
            )
        except CheckExecutionError:
            raise
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to read pattern values from relation '{relation_name}'."
            ) from exc
        return available, [
            {str(key): value for key, value in row.items()}
            for row in frame.to_dict(orient="records")
        ]

    def _uom_domain_issues(
        self,
        context: QualityGateExecutionContext,
        target_records: Sequence[Mapping[str, Any]],
        target_columns: set[str],
    ) -> tuple[list[dict[str, Any]], str]:
        comparison_relation = context.approved_relation or self.uom_comparison_table
        if not comparison_relation:
            return [], "skipped: comparison table is not configured"
        required = {"test_item", "test_item_component", "uom"}
        if not required.issubset(target_columns):
            return [], "skipped: target relation is missing comparison fields"
        baseline_columns = self._relation_columns(context, comparison_relation)
        if not required.issubset(baseline_columns):
            return [], "skipped: comparison relation is missing comparison fields"

        _, baseline_rows = self._read_domain_rows(
            context,
            comparison_relation,
            ("test_item", "test_item_component", "uom"),
        )

        def key_for(row: Mapping[str, Any]) -> tuple[str, str] | None:
            item = _text_value(row.get("test_item"))
            component = _text_value(row.get("test_item_component"))
            if item is None or component is None:
                return None
            return item, component

        baseline_map: dict[tuple[str, str], set[str]] = {}
        for row in baseline_rows:
            key = key_for(row)
            unit = _text_value(row.get("uom"))
            if key is not None and unit is not None:
                baseline_map.setdefault(key, set()).add(unit)

        target_groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
        for target_row in target_records:
            key = key_for(target_row)
            if key is not None and _text_value(target_row.get("uom")) is not None:
                target_groups.setdefault(key, []).append(target_row)

        issues: list[dict[str, Any]] = []
        for (item, component), rows in target_groups.items():
            approved_units = baseline_map.get((item, component), set())
            if not approved_units:
                continue
            target_units = {
                unit
                for row in rows
                if (unit := _text_value(row.get("uom"))) is not None
            }
            different_units = target_units - approved_units
            if not different_units:
                continue
            normalized = {
                re.sub(r"\s+", "", unit.lower())
                for unit in approved_units | target_units
            }
            issue_type = (
                "UOM_FORMAT_VARIANT" if len(normalized) == 1 else "UOM_MISMATCH"
            )
            related_ids = sorted(
                {
                    str(row["request_id"])
                    for row in rows
                    if _text_value(row.get("uom")) in different_units
                    and not _is_missing(row.get("request_id"))
                }
            )[:30]
            issues.append(
                {
                    "table": "target",
                    "field": "uom",
                    "value": f"{item} | {component}",
                    "issue": issue_type,
                    "detail": (
                        f"Comparison: {', '.join(sorted(approved_units))} -> "
                        f"Target: {', '.join(sorted(target_units))} ({len(rows)} rows)"
                    ),
                    "request_ids": related_ids,
                }
            )
        return issues, "ran"

    def _run_domain_rule_scan(
        self, context: QualityGateExecutionContext
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        target_relation = context.virtual_table_identifier
        target_columns, target_records = self._read_domain_rows(
            context, target_relation, _DOMAIN_TARGET_FIELDS
        )
        issues = _domain_value_issues(target_records, "target")

        uom_issues, uom_status = self._uom_domain_issues(
            context, target_records, target_columns
        )
        issues.extend(uom_issues)
        issue_counts = Counter(issue["issue"] for issue in issues)
        metrics = {
            "domain_rule_scan": True,
            "target_fields_scanned": [
                field for field in _DOMAIN_TARGET_FIELDS if field in target_columns
            ],
            "target_rows_scanned": len(target_records),
            "issue_count": len(issues),
            "issue_counts": dict(issue_counts),
            "baseline_check_status": {
                "uom_comparison": uom_status,
            },
            "issues": issues[:_DOMAIN_SAMPLE_LIMIT],
            "issues_truncated": max(0, len(issues) - _DOMAIN_SAMPLE_LIMIT),
        }
        if issues:
            return (
                CheckStatus.FAILED,
                ReasonCode.PATTERN_ANOMALIES_FOUND,
                f"Detected {len(issues)} data pattern anomaly issue(s).",
                metrics,
            )
        return (
            CheckStatus.PASSED,
            None,
            "No configured data pattern anomaly rules found violations.",
            metrics,
        )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        self.logger.debug(
            PatternComplianceEvent.EVALUATION_STARTED,
            extra={
                "check_name": self.name,
                "column_count": len(self.columns) if self.columns else None,
            },
        )
        quote_char = quote_char_for_dialect(context.dialect)
        try:
            self._validate_configuration(quote_char=quote_char)
            context.format_relation()
        except CheckConfigurationError:
            self.logger.warning(
                PatternComplianceEvent.CONFIGURATION_INVALID,
                extra={"check_name": self.name},
            )
            raise

        if self.check_domain_rules:
            context.get_table_columns()
        else:
            # Verifies the relation exists and, for explicit columns, that each is present.
            self._resolve_target_columns(context)

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        if self.check_domain_rules:
            return self._run_domain_rule_scan(context)

        quote_char = quote_char_for_dialect(context.dialect)
        self._validate_configuration(quote_char=quote_char)
        safe_table = context.format_relation()
        # Explicit columns were already verified against the catalog in pre_check, so
        # skip a second metadata round-trip. Only all-columns mode must discover them.
        if self.columns is not None:
            targets = self.columns
            column_types: dict[str, str] = (
                self._inspect_catalog_types(context)
                if self.check_numeric_pattern
                else {}
            )
        else:
            targets, column_types = self._resolve_target_columns_with_types(context)

        results: dict[str, _ColumnResult] = {}
        for start in range(0, len(targets), _MAX_COLUMNS_PER_QUERY):
            batch = targets[start : start + _MAX_COLUMNS_PER_QUERY]
            safe_cols = [
                quote_column(c, strict_naming=False, quote_char=quote_char)
                for c in batch
            ]
            query, metric_names = self._build_compliance_query(
                context,
                safe_table,
                safe_cols,
                column_types=column_types,
                batch_columns=batch,
            )
            block_width = len(metric_names) + 2

            try:
                cursor = context.con.execute(query)
                row = _extract_single_row(
                    cursor, expected_count=block_width * len(batch)
                )
            except CheckExecutionError:
                self.logger.error(
                    PatternComplianceEvent.QUERY_FAILED,
                    extra={"check_name": self.name, "column_count": len(batch)},
                )
                raise
            except Exception as exc:
                self.logger.error(
                    PatternComplianceEvent.QUERY_FAILED,
                    extra={"check_name": self.name, "column_count": len(batch)},
                )
                raise CheckExecutionError(
                    f"Failed to execute pattern compliance query for {len(batch)} "
                    f"column(s) starting at '{batch[0]}'."
                ) from exc

            for offset, column in enumerate(batch):
                block = row[offset * block_width : (offset + 1) * block_width]
                results[column] = self._parse_compliance_counts(
                    block, metric_names, column
                )

        metrics = self._build_metrics(results)
        failing = metrics["failing_columns"]

        if metrics["columns_audited"] == 0:
            self.logger.info(
                PatternComplianceEvent.EVALUATION_COMPLETED,
                extra={
                    "check_name": self.name,
                    "column_count": len(results),
                    "audited_records": 0,
                    "anomalous_records": 0,
                },
            )
            return (
                CheckStatus.PASSED,
                None,
                f"All {len(results)} column(s) contain no non-null values; "
                "pattern audit skipped.",
                metrics,
            )

        if not failing:
            self.logger.info(
                PatternComplianceEvent.EVALUATION_COMPLETED,
                extra={
                    "check_name": self.name,
                    "column_count": len(results),
                    "audited_records": metrics["audited_records"],
                    "anomalous_records": metrics["anomalous_records"],
                },
            )
            return (
                CheckStatus.PASSED,
                None,
                f"All records across {metrics['columns_audited']} audited column(s) "
                "conform to configured pattern requirements.",
                metrics,
            )

        self.logger.info(
            PatternComplianceEvent.ANOMALIES_DETECTED,
            extra={
                "check_name": self.name,
                "column_count": len(results),
                "failing_column_count": len(failing),
                "audited_records": metrics["audited_records"],
                "anomalous_records": metrics["anomalous_records"],
                "total_violations": metrics["total_violations"],
            },
        )
        return (
            CheckStatus.FAILED,
            ReasonCode.PATTERN_ANOMALIES_FOUND,
            (
                f"Detected pattern anomalies exceeding the allowed ratio in "
                f"{len(failing)} of {metrics['columns_audited']} audited column(s): "
                f"{_summarize_names(failing)}."
            ),
            metrics,
        )
