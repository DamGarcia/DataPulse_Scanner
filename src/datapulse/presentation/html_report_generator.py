"""HTML report generator leveraging package-scoped Jinja2 templates with character & word diffing."""

from __future__ import annotations

import datetime
import re
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher
from html import escape
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape
from markupsafe import Markup

from datapulse.core.check_result import CheckResult

_TOKEN_SPLIT_RE = re.compile(r"(\s+|[^\w\s]+)")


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
                parts_a.append(
                    f'<mark class="bg-rose-500/30 text-rose-200 px-0.5 rounded">{seg_a}</mark>'
                )
            if seg_b:
                parts_b.append(
                    f'<mark class="bg-emerald-500/30 text-emerald-200 px-0.5 rounded">{seg_b}</mark>'
                )
        elif tag == "delete":
            if seg_a:
                parts_a.append(
                    f'<mark class="bg-rose-500/30 text-rose-200 px-0.5 rounded line-through">{seg_a}</mark>'
                )
        elif tag == "insert":
            if seg_b:
                parts_b.append(
                    f'<mark class="bg-emerald-500/30 text-emerald-200 px-0.5 rounded">{seg_b}</mark>'
                )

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

    def generate(self, results: list[CheckResult], exit_code: int) -> str:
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
            execution_timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
        )
