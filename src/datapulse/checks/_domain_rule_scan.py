"""Evaluate domain-specific pattern rules against relation rows."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.core.check_exceptions import CheckExecutionError
from datapulse.core.common import CheckStatus, ReasonCode
from datapulse.core.sql_utils import quote_column, quote_relation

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


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    return False


def _text_value(value: Any) -> str | None:
    return None if _is_missing(value) else str(value)


def _values_for_field(records: Sequence[Mapping[str, Any]], field: str) -> list[str]:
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
        multi_space_values = {value for value in counts if re.search(r"  +", value)}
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
            add(
                "condition",
                value,
                "CONDITION_FORMAT",
                "; ".join(flags) + f" [{count} rows]",
            )

    for field in _SPECIAL_CHAR_FIELDS:
        counts = Counter(_values_for_field(records, field))
        for value, count in counts.items():
            flags = [
                description
                for char, description in _SPECIAL_CHAR_RULES
                if char in value
            ]
            if flags:
                add(
                    field,
                    value,
                    "SPECIAL_CHAR",
                    "; ".join(dict.fromkeys(flags)) + f" [{count} rows]",
                )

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
            parsed: datetime | None = None
            for date_format in (
                "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%d",
            ):
                try:
                    parsed = datetime.strptime(value, date_format)
                    break
                except ValueError:
                    continue
            if parsed is None:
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


def _quoted_relation(context: QualityGateExecutionContext, relation_name: str) -> str:
    quote_char = "`" if context.dialect == "databricks" else '"'
    return quote_relation(relation_name, quote_char=quote_char)


def _relation_columns(
    context: QualityGateExecutionContext, relation_name: str
) -> set[str]:
    safe_relation = _quoted_relation(context, relation_name)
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
    context: QualityGateExecutionContext,
    relation_name: str,
    fields: Sequence[str],
) -> tuple[set[str], list[dict[str, Any]]]:
    safe_relation = _quoted_relation(context, relation_name)
    available = _relation_columns(context, relation_name)
    selected = [field for field in fields if field in available]
    if not selected:
        return available, []
    quote_char = "`" if context.dialect == "databricks" else '"'
    projections = []
    for field in selected:
        safe_column = quote_column(field, strict_naming=False, quote_char=quote_char)
        projections.append(f"{context.sql_cast_string(safe_column)} AS {safe_column}")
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
    return available, [{str(key): value for key, value in row.items()} for row in frame]


def _uom_domain_issues(
    context: QualityGateExecutionContext,
    target_records: Sequence[Mapping[str, Any]],
    target_columns: set[str],
    uom_comparison_table: str | None,
) -> tuple[list[dict[str, Any]], str]:
    comparison_relation = context.approved_relation or uom_comparison_table
    if not comparison_relation:
        return [], "skipped: comparison table is not configured"
    required = {"test_item", "test_item_component", "uom"}
    if not required.issubset(target_columns):
        return [], "skipped: target relation is missing comparison fields"
    baseline_columns = _relation_columns(context, comparison_relation)
    if not required.issubset(baseline_columns):
        return [], "skipped: comparison relation is missing comparison fields"

    _, baseline_rows = _read_domain_rows(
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
            unit for row in rows if (unit := _text_value(row.get("uom"))) is not None
        }
        different_units = target_units - approved_units
        if not different_units:
            continue
        normalized = {
            re.sub(r"\s+", "", unit.lower()) for unit in approved_units | target_units
        }
        issue_type = "UOM_FORMAT_VARIANT" if len(normalized) == 1 else "UOM_MISMATCH"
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


def scan_domain_rules(
    context: QualityGateExecutionContext, uom_comparison_table: str | None
) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
    target_relation = context.virtual_table_identifier
    target_columns, target_records = _read_domain_rows(
        context, target_relation, _DOMAIN_TARGET_FIELDS
    )
    issues = _domain_value_issues(target_records, "target")

    uom_issues, uom_status = _uom_domain_issues(
        context, target_records, target_columns, uom_comparison_table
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
