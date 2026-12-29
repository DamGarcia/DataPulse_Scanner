from __future__ import annotations

from typing import Any

import pytest

from datapulse.core.check_result import CheckResult
from datapulse.presentation.html_report_generator import (
    HtmlReportGenerator,
    _finding_rows,
    _health_indicators,
)


def _result(
    name: str,
    check_type: str,
    metrics: dict[str, Any],
    *,
    status: str = "PASSED",
    severity: str = "WARNING",
) -> CheckResult:
    reasons = {"FAILED": "PATTERN_ANOMALIES_FOUND", "ERROR": "ENGINE_ERROR"}
    return CheckResult.model_validate(
        {
            "check_name": name,
            "check_type": check_type,
            "severity": severity,
            "status": status,
            "reason_code": reasons.get(status),
            "message": "Check completed",
            "metrics": metrics,
            "duration_ms": 10,
        }
    )


def test_indicators_use_reported_counts_and_show_incomplete_scans() -> None:
    results = [
        _result(
            "compare",
            "cross_table_comparison",
            {
                "status_counts": {"PASS": 1, "WARN": 1, "FAIL": 1, "SKIP": 1},
                "new_value_count": 6,
                "fuzzy_match_count": 2,
            },
        ),
        _result(
            "clusters",
            "cluster_detection",
            {"columns_evaluated": ["x"], "cluster_count": 21},
        ),
        _result(
            "patterns",
            "domain_rule_scan",
            {
                "domain_rule_scan": True,
                "target_fields_scanned": ["recorded_value", "condition"],
                "issue_counts": {
                    "MULTI_SPACE": 3,
                    "WHITESPACE_PAD": 1,
                    "EMBEDDED_UOM": 20,
                },
                "baseline_check_status": {
                    "uom_comparison": "skipped: comparison table is not configured"
                },
            },
        ),
        _result("pattern_error", "domain_rule_scan", {}, status="ERROR"),
    ]
    indicators = {item.label: item for item in _health_indicators(results)}

    assert (
        indicators["Cross-Table Integrity"].count,
        indicators["Cross-Table Integrity"].level,
    ) == (6, "moderate")
    assert indicators["Cross-Table Integrity"].incomplete
    assert indicators["Fuzzy Variants"].count == 2
    assert (
        indicators["Inconsistency Clusters"].count,
        indicators["Inconsistency Clusters"].level,
    ) == (21, "critical")
    assert (
        indicators["Whitespace Issues"].count,
        indicators["Whitespace Issues"].level,
    ) == (4, "attention")
    assert indicators["Whitespace Issues"].incomplete
    assert indicators["Embedded UOM"].incomplete
    assert not indicators["UOM Issues"].assessed
    assert not indicators["Near-Match Typos"].assessed


@pytest.mark.parametrize(
    "count,level",
    [
        (0, "clean"),
        (1, "attention"),
        (5, "attention"),
        (6, "moderate"),
        (20, "moderate"),
        (21, "critical"),
    ],
)
def test_indicator_thresholds(count: int, level: str) -> None:
    result = _result(
        "clusters",
        "cluster_detection",
        {"columns_evaluated": ["x"], "cluster_count": count},
    )
    indicator = next(
        item
        for item in _health_indicators([result])
        if item.label == "Inconsistency Clusters"
    )
    assert indicator.level == level


def test_missing_or_invalid_metrics_are_not_reported_as_clean() -> None:
    results = [
        _result(
            "skipped",
            "cluster_detection",
            {"columns_evaluated": [], "cluster_count": 0},
        ),
        _result(
            "bad_count",
            "cluster_detection",
            {"columns_evaluated": ["x"], "cluster_count": True},
        ),
    ]
    indicator = next(
        item
        for item in _health_indicators(results)
        if item.label == "Inconsistency Clusters"
    )
    assert not indicator.assessed
    assert indicator.level == "unavailable"
    assert indicator.checks == [(1, "skipped"), (2, "bad_count")]


def test_comparison_and_near_match_indicators_use_available_data() -> None:
    results = [
        _result(
            "patterns",
            "domain_rule_scan",
            {
                "domain_rule_scan": True,
                "target_fields_scanned": ["recorded_value"],
                "issue_counts": {"UOM_MISMATCH": 2, "UOM_FORMAT_VARIANT": 1},
                "baseline_check_status": {"uom_comparison": "ran"},
            },
        ),
        _result(
            "typos",
            "levenshtein_match",
            {"columns_evaluated": ["x"], "pair_count": 8, "skipped_columns": ["y"]},
        ),
    ]
    indicators = {item.label: item for item in _health_indicators(results)}
    assert indicators["UOM Issues"].count == 3
    assert indicators["UOM Issues"].assessed
    assert indicators["Near-Match Typos"].count == 8
    assert indicators["Near-Match Typos"].incomplete


def test_report_preserves_details_and_distinguishes_gate_from_failures() -> None:
    result = _result(
        "patterns",
        "data_pattern_anomaly",
        {
            "per_column": {
                "x": {
                    "offending_values": [{"value_a": "<script>", "value_b": "safe"}],
                    "total_found": 1,
                }
            }
        },
        status="FAILED",
    )
    report = HtmlReportGenerator("suite", "target").generate([result], 0)
    assert "Gate passed with non-blocking findings" in report
    assert "Not assessed" in report
    assert 'id="check-1"' in report
    assert 'href="#findings"' in report
    assert "Column: x" in report
    assert "&lt;script&gt;" in report
    assert "overflow-x: auto" in report
    assert "cdn.tailwindcss.com" not in report


def test_report_displays_categorized_samples_and_preserves_escaping() -> None:
    results = [
        _result(
            "compare",
            "cross_table_comparison",
            {
                "field_results": [
                    {
                        "field": "name",
                        "no_match": 1,
                        "details": {
                            "new": [{"unapproved": "<script>", "best_candidate": None}],
                            "fuzzy": [
                                {
                                    "unapproved": "ABC",
                                    "approved_match": "ABD",
                                    "score": 90,
                                }
                            ],
                        },
                    },
                    {
                        "field": "standalone",
                        "no_match": 0,
                        "details": {"new": [{"unapproved": "not a comparison"}]},
                    },
                ]
            },
        ),
        _result(
            "clusters",
            "cluster_detection",
            {
                "clusters": [
                    {
                        "column": "name",
                        "canonical_value": "ABC",
                        "variants": ["ABC", "abc"],
                        "variant_count": 2,
                        "total_rows": 4,
                    }
                ]
            },
        ),
        _result(
            "typos",
            "levenshtein_match",
            {
                "pairs": [
                    {
                        "field": "name",
                        "value_a": "ABC",
                        "value_b": "ABD",
                        "issue_type": "TYPO",
                        "edit_distance": 1,
                        "pct_difference": 33.3,
                        "request_ids": ["123"],
                    }
                ]
            },
        ),
        _result(
            "patterns",
            "domain_rule_scan",
            {
                "issues": [
                    {
                        "field": "name",
                        "issue": "MULTI_SPACE",
                        "value": "a  b",
                        "detail": "Repeated spaces",
                        "request_ids": ["456"],
                    }
                ]
            },
        ),
    ]
    findings = _finding_rows(results)
    assert [finding.category for finding in findings] == [
        "Cross-Table Integrity",
        "Fuzzy Variants",
        "Inconsistency Clusters",
        "Near-Match Typos",
        "Whitespace Issues",
    ]
    assert findings[0].value_b == "No match"
    assert findings[1].detail == "Similarity: 90%"
    assert findings[-1].request_ids == "456"
    report = HtmlReportGenerator("suite", "target").generate(results, 0)
    assert 'data-category="Whitespace Issues"' in report
    assert 'href="#check-4"' in report
    assert "&lt;script&gt;" in report
    assert "<script>" not in report.replace("<script>\n", "")
    assert (
        "not a comparison"
        not in report.split('id="findings"', 1)[1].split('id="results-heading"', 1)[0]
    )


def test_report_exposes_status_and_severity_filters_and_check_details() -> None:
    results = [
        _result(
            "critical_failed",
            "unique_constraint",
            {"duplicate_count": 2},
            status="FAILED",
            severity="CRITICAL",
        ),
        _result(
            "warning_passed",
            "row_count",
            {"row_count": 10},
            status="PASSED",
            severity="WARNING",
        ),
    ]

    report = HtmlReportGenerator("suite", "target").generate(results, 1)

    assert 'id="finding-status"' in report
    assert 'id="finding-severity"' in report
    assert 'data-severity="CRITICAL"' in report
    assert 'data-severity="WARNING"' in report
    assert "<summary>Raw metrics</summary>" in report


def test_empty_report_does_not_claim_success() -> None:
    report = HtmlReportGenerator("suite", "target").generate([], 0)
    assert "No check results available" in report
    assert "Gate passed" not in report


def test_report_recognizes_executed_check_class_names() -> None:
    result = _result(
        "compare",
        "CrossTableComparisonCheck",
        {
            "status_counts": {"PASS": 1, "WARN": 1},
            "new_value_count": 0,
            "fuzzy_match_count": 1,
            "field_results": [
                {
                    "field": "name",
                    "details": {
                        "fuzzy": [{"unapproved": "ABC", "approved_match": "ABD"}]
                    },
                }
            ],
        },
    )
    indicators = {item.label: item for item in _health_indicators([result])}
    assert indicators["Fuzzy Variants"].assessed
    assert indicators["Fuzzy Variants"].count == 1
    assert _finding_rows([result])[0].value_a == "ABC"


def test_report_marks_truncated_samples() -> None:
    result = _result(
        "patterns",
        "PatternAnomalyCheck",
        {"issues": [], "issues_truncated": 3},
    )
    report = HtmlReportGenerator("suite", "target").generate([result], 0)
    assert "Reported samples truncated" in report
