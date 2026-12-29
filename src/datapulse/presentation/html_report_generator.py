"""Generate HTML reports from Jinja templates and text diffs."""

from __future__ import annotations

import datetime
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from html import escape
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape
from markupsafe import Markup

from datapulse.core.check_result import CheckResult, ScanScope

_TOKEN_SPLIT_RE = re.compile(r"(\s+|[^\w\s]+)")

_CHECK_TYPE_ALIASES = {
    "CrossTableComparisonCheck": "cross_table_comparison",
    "NormalizationClusterCheck": "cluster_detection",
    "LevenshteinNearMatchCheck": "levenshtein_match",
    "PatternAnomalyCheck": "data_pattern_anomaly",
    "DomainRuleScanCheck": "domain_rule_scan",
}


def _check_type(result: CheckResult) -> str:
    return _CHECK_TYPE_ALIASES.get(result.check_type, result.check_type)


@dataclass(frozen=True)
class _IndicatorSpec:
    label: str
    check_type: str
    metrics: tuple[str, ...]
    unit: str
    fields: frozenset[str] = frozenset()
    requires_comparison: bool = False


_INDICATORS = (
    _IndicatorSpec(
        "Cross-Table Integrity",
        "cross_table_comparison",
        ("new_value_count",),
        "values",
    ),
    _IndicatorSpec(
        "Fuzzy Variants", "cross_table_comparison", ("fuzzy_match_count",), "values"
    ),
    _IndicatorSpec(
        "Inconsistency Clusters", "cluster_detection", ("cluster_count",), "clusters"
    ),
    _IndicatorSpec("Near-Match Typos", "levenshtein_match", ("pair_count",), "pairs"),
    _IndicatorSpec(
        "Whitespace Issues",
        "domain_rule_scan",
        ("WHITESPACE_PAD", "MULTI_SPACE"),
        "findings",
        frozenset(
            {
                "recorded_value",
                "recorded_value_text",
                "acceptance_criteria",
                "condition",
                "test_item",
                "test_item_component",
                "manufacturing_stage_node",
                "manufacturing_site_name",
                "formulation",
            }
        ),
    ),
    _IndicatorSpec(
        "UOM Issues",
        "domain_rule_scan",
        ("UOM_FORMAT_VARIANT", "UOM_MISMATCH"),
        "findings",
        requires_comparison=True,
    ),
    _IndicatorSpec(
        "Embedded UOM",
        "domain_rule_scan",
        ("EMBEDDED_UOM",),
        "reported findings",
        frozenset({"recorded_value"}),
    ),
    _IndicatorSpec(
        "Special Characters",
        "domain_rule_scan",
        ("SPECIAL_CHAR",),
        "findings",
        frozenset(
            {
                "condition",
                "acceptance_criteria",
                "manufacturing_site_name",
                "formulation",
                "stability_protocol",
                "specification_number",
            }
        ),
    ),
    _IndicatorSpec(
        "Format Issues",
        "domain_rule_scan",
        ("CRITERIA_FORMAT", "CONDITION_FORMAT"),
        "findings",
        frozenset({"acceptance_criteria", "condition"}),
    ),
    _IndicatorSpec(
        "Date Consistency",
        "domain_rule_scan",
        ("DATE_FORMAT_MIX", "DATE_SEPARATOR_MIX", "TIMESTAMP_PRECISION"),
        "findings",
        frozenset(
            {
                "recorded_value",
                "recorded_value_text",
                "acceptance_criteria",
                "condition",
                "stability_protocol",
                "specification_number",
                "template_name",
                "method_number",
                "created_on",
                "approved_on",
            }
        ),
    ),
)


@dataclass
class _Indicator:
    label: str
    unit: str
    count: int = 0
    assessed: bool = False
    incomplete: bool = False
    checks: list[tuple[int, str]] = field(default_factory=list)

    @property
    def unit_label(self) -> str:
        return (
            self.unit[:-1] if self.count == 1 and self.unit.endswith("s") else self.unit
        )

    @property
    def level(self) -> str:
        if not self.assessed:
            return "unavailable"
        if self.count == 0:
            return "clean"
        if self.count <= 5:
            return "attention"
        if self.count <= 20:
            return "moderate"
        return "critical"


@dataclass(frozen=True)
class _Finding:
    category: str
    check_index: int
    check_name: str
    check_status: str
    check_severity: str
    field: str
    issue: str
    value_a: str
    value_b: str
    detail: str
    request_ids: str


def _finding_rows(results: Sequence[CheckResult]) -> list[_Finding]:
    findings: list[_Finding] = []
    issue_categories = {
        issue: spec.label
        for spec in _INDICATORS
        if spec.check_type == "domain_rule_scan"
        for issue in spec.metrics
    }

    def text(item: Mapping[str, Any], key: str) -> str:
        return _display_text(item[key]) if key in item else "Not reported"

    def add(
        index: int,
        result: CheckResult,
        category: str,
        item: Mapping[str, Any],
        *,
        field: str,
        issue: str,
        value_a: str,
        value_b: str,
        detail: str,
    ) -> None:
        ids = item.get("request_ids")
        findings.append(
            _Finding(
                category=category,
                check_index=index,
                check_name=result.check_name,
                check_status=result.status,
                check_severity=result.severity,
                field=field,
                issue=issue,
                value_a=value_a,
                value_b=value_b,
                detail=detail,
                request_ids=", ".join(str(value) for value in ids)
                if isinstance(ids, list) and ids
                else "Not reported",
            )
        )

    for index, result in enumerate(results, start=1):
        metrics = result.metrics
        check_type = _check_type(result)
        if check_type == "cross_table_comparison":
            fields = metrics.get("field_results")
            if not isinstance(fields, list):
                continue
            for entry in fields:
                if not isinstance(entry, dict):
                    continue
                details = entry.get("details")
                if not isinstance(details, dict):
                    continue
                for key, category in (
                    ("new", "Cross-Table Integrity"),
                    ("fuzzy", "Fuzzy Variants"),
                ):
                    if key == "new" and not entry.get("no_match"):
                        continue
                    samples = details.get(key)
                    if not isinstance(samples, list):
                        continue
                    for sample in samples:
                        if not isinstance(sample, dict):
                            continue
                        is_fuzzy = key == "fuzzy"
                        score = sample.get("score")
                        detail = (
                            f"Similarity: {score}%"
                            if is_fuzzy and score is not None
                            else text(sample, "diagnosis")
                        )
                        add(
                            index,
                            result,
                            category,
                            sample,
                            field=text(entry, "field"),
                            issue="Fuzzy match" if is_fuzzy else "Unmatched value",
                            value_a=text(sample, "unapproved"),
                            value_b=(
                                "No match"
                                if not is_fuzzy and sample.get("best_candidate") is None
                                else text(
                                    sample,
                                    "approved_match" if is_fuzzy else "best_candidate",
                                )
                            ),
                            detail=detail,
                        )
        elif check_type in ("cluster_detection", "levenshtein_match"):
            is_cluster = check_type == "cluster_detection"
            samples = metrics.get("clusters" if is_cluster else "pairs")
            if not isinstance(samples, list):
                continue
            for sample in samples:
                if not isinstance(sample, dict):
                    continue
                variants = sample.get("variants")
                add(
                    index,
                    result,
                    "Inconsistency Clusters" if is_cluster else "Near-Match Typos",
                    sample,
                    field=text(sample, "column" if is_cluster else "field"),
                    issue="Cluster" if is_cluster else text(sample, "issue_type"),
                    value_a=text(
                        sample, "canonical_value" if is_cluster else "value_a"
                    ),
                    value_b=", ".join(str(value) for value in variants)
                    if is_cluster and isinstance(variants, list)
                    else ("Not reported" if is_cluster else text(sample, "value_b")),
                    detail=(
                        f"Variants: {text(sample, 'variant_count')} · "
                        f"Rows: {text(sample, 'total_rows')}"
                        if is_cluster
                        else (
                            f"Edit distance: {text(sample, 'edit_distance')} · "
                            f"Difference: {text(sample, 'pct_difference')}%"
                        )
                    ),
                )
        elif check_type == "domain_rule_scan":
            samples = metrics.get("issues")
            if not isinstance(samples, list):
                continue
            for sample in samples:
                if not isinstance(sample, dict):
                    continue
                issue = sample.get("issue")
                if not isinstance(issue, str) or issue not in issue_categories:
                    continue
                add(
                    index,
                    result,
                    issue_categories[issue],
                    sample,
                    field=text(sample, "field"),
                    issue=issue,
                    value_a=text(sample, "value"),
                    value_b="Not reported",
                    detail=text(sample, "detail"),
                )
    return findings


def _health_indicators(results: Sequence[CheckResult]) -> list[_Indicator]:
    indicators = []
    for spec in _INDICATORS:
        indicator = _Indicator(spec.label, spec.unit)
        for index, result in enumerate(results, start=1):
            if _check_type(result) != spec.check_type:
                continue
            indicator.checks.append((index, result.check_name))
            metrics = result.metrics
            if result.status in ("ERROR", "SKIPPED"):
                indicator.incomplete = True
                continue

            if spec.check_type == "domain_rule_scan":
                fields = metrics.get("target_fields_scanned")
                counts = metrics.get("issue_counts")
                if (
                    metrics.get("domain_rule_scan") is not True
                    or not isinstance(fields, list)
                    or not isinstance(counts, dict)
                ):
                    indicator.incomplete = True
                    continue
                if spec.requires_comparison:
                    comparison = metrics.get("baseline_check_status")
                    supported = (
                        isinstance(comparison, dict)
                        and comparison.get("uom_comparison") == "ran"
                    )
                else:
                    scanned_fields = {
                        value for value in fields if isinstance(value, str)
                    }
                    supported = bool(spec.fields.intersection(scanned_fields))
                    indicator.incomplete |= not spec.fields.issubset(scanned_fields)
                if not supported:
                    indicator.incomplete = True
                    continue
                values = [counts.get(key, 0) for key in spec.metrics]
            else:
                if spec.check_type == "cross_table_comparison":
                    statuses = metrics.get("status_counts")
                    if not isinstance(statuses, dict) or not any(
                        isinstance(value, int)
                        and not isinstance(value, bool)
                        and value > 0
                        for value in (
                            statuses.get(status) for status in ("PASS", "WARN", "FAIL")
                        )
                    ):
                        indicator.incomplete = True
                        continue
                    breakdown = metrics.get("column_breakdown")
                    indicator.incomplete |= bool(
                        statuses.get("SKIP")
                        or metrics.get("target_only_columns")
                        or metrics.get("approved_only_columns")
                        or (
                            isinstance(breakdown, dict)
                            and any(
                                isinstance(column, dict) and column.get("truncated")
                                for column in breakdown.values()
                            )
                        )
                    )
                else:
                    columns = metrics.get("columns_evaluated")
                    if not isinstance(columns, list) or not columns:
                        indicator.incomplete = True
                        continue
                    indicator.incomplete |= bool(
                        metrics.get("columns_skipped") or metrics.get("skipped_columns")
                    )
                values = [metrics.get(key) for key in spec.metrics]

            valid_values = [
                value
                for value in values
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0
            ]
            if len(valid_values) != len(values):
                indicator.incomplete = True
                continue
            indicator.count += sum(valid_values)
            if spec.metrics == ("EMBEDDED_UOM",) and sum(valid_values) >= 20:
                indicator.incomplete = True
            indicator.assessed = True
        indicators.append(indicator)
    return indicators


def _display_text(value: Any) -> str:
    if value is None:
        return "<NULL>"
    text = str(value)
    return "<BLANK>" if text == "" else text


def render_inline_diff(
    value_a: Any,
    value_b: Any,
    *,
    mode: str = "char",
) -> tuple[Markup, Markup]:
    """Build XSS-safe HTML diff Markup pairs for `value_a` (scanned) vs `value_b` (baseline)."""
    str_a = _display_text(value_a)
    str_b = _display_text(value_b)

    seq_a: Sequence[str] = (
        list(str_a)
        if mode == "char"
        else [t for t in _TOKEN_SPLIT_RE.split(str_a) if t]
    )
    seq_b: Sequence[str] = (
        list(str_b)
        if mode == "char"
        else [t for t in _TOKEN_SPLIT_RE.split(str_b) if t]
    )

    matcher = SequenceMatcher(None, seq_a, seq_b)
    parts_a: list[str] = []
    parts_b: list[str] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        seg_a = escape("".join(seq_a[i1:i2]))
        seg_b = escape("".join(seq_b[j1:j2]))

        if tag == "equal":
            parts_a.append(seg_a)
            parts_b.append(seg_b)
        elif tag == "replace":
            if seg_a:
                parts_a.append(f'<mark class="diff-removed">{seg_a}</mark>')
            if seg_b:
                parts_b.append(f'<mark class="diff-added">{seg_b}</mark>')
        elif tag == "delete":
            if seg_a:
                parts_a.append(
                    f'<mark class="diff-removed diff-deleted">{seg_a}</mark>'
                )
        elif tag == "insert":
            if seg_b:
                parts_b.append(f'<mark class="diff-added">{seg_b}</mark>')

    return Markup("".join(parts_a)), Markup("".join(parts_b))


def extract_flagged_columns(result: CheckResult) -> list[dict[str, Any]]:
    """Normalize per-column offending values with precomputed char & word diffs for templates."""
    metrics = result.metrics or {}
    source_map: Any = metrics.get("column_breakdown") or metrics.get("per_column")
    if not isinstance(source_map, Mapping):
        return []

    flagged_columns: list[dict[str, Any]] = []
    for col_name, col_data in source_map.items():
        if not isinstance(col_data, Mapping):
            continue
        raw_entries = col_data.get("offending_values")
        if not isinstance(raw_entries, list) or not raw_entries:
            continue

        total_found = int(col_data.get("total_found", len(raw_entries)))
        truncated = bool(col_data.get("truncated", total_found > len(raw_entries)))
        role = col_data.get("role")

        formatted_rows: list[dict[str, Any]] = []
        for entry in raw_entries:
            if not isinstance(entry, Mapping):
                continue
            val_a = entry.get("value_a")
            val_b = entry.get("value_b")
            char_a, char_b = render_inline_diff(val_a, val_b, mode="char")
            word_a, word_b = render_inline_diff(val_a, val_b, mode="word")
            formatted_rows.append(
                {
                    "value_a_raw": _display_text(val_a),
                    "value_b_raw": _display_text(val_b),
                    "char_a": char_a,
                    "char_b": char_b,
                    "word_a": word_a,
                    "word_b": word_b,
                    "environment": entry.get("environment"),
                    "similarity": entry.get("similarity"),
                    "count": entry.get("count"),
                    "is_outlier": bool(entry.get("is_outlier", False)),
                }
            )

        if formatted_rows:
            flagged_columns.append(
                {
                    "column": str(col_name),
                    "role": role,
                    "total_found": total_found,
                    "displayed_count": len(formatted_rows),
                    "truncated": truncated,
                    "entries": formatted_rows,
                }
            )

    return flagged_columns


class HtmlReportGenerator:
    """Solely responsible for rendering validation suite results into an HTML report string."""

    def __init__(self, suite_name: str, target_path: str) -> None:
        self.suite_name = suite_name
        self.target_path = target_path

        self._jinja_env = Environment(
            loader=PackageLoader("datapulse", "presentation/templates"),
            autoescape=select_autoescape(["html", "xml"]),
        )

    def generate(
        self,
        results: list[CheckResult],
        exit_code: int,
        scan_scope: ScanScope | None = None,
    ) -> str:
        """Loads and renders the health_report.html template with canonical CheckResult metrics."""
        total_duration = sum(r.duration_ms for r in results)
        enriched_results = [
            {
                "result": r,
                "flagged_columns": extract_flagged_columns(r),
            }
            for r in results
        ]

        template = self._jinja_env.get_template("health_report.html")

        return template.render(
            suite_name=self.suite_name,
            target_path=self.target_path,
            exit_code=exit_code,
            results=results,
            enriched_results=enriched_results,
            total_duration_ms=total_duration,
            indicators=_health_indicators(results),
            findings=_finding_rows(results),
            execution_timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
            scan_scope=scan_scope,
        )
