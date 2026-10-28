"""Evaluates format compliance, date conventions, and whitespace anomalies."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from src.datapulse.core.models.results import CheckResult
from src.datapulse.core.patterns import (
    RE_EMBEDDED_UOM,
    RE_MULTI_SPACE,
    RE_SPECIAL_CHAR,
    is_valid_mdy_date,
)
from src.datapulse.engine.evaluators.pandas_base_evaluator import BaseEvaluator


class PatternEvaluator(BaseEvaluator):
    """Check 4: Data formats, date layout audits, and whitespace anomalies."""

    check_name: str = "pattern_audit_check"
    check_type: str = "data_pattern_anomaly"

    def run_check(
        self,
        df: pd.DataFrame,
        column: str,
        *,
        pattern: str | None = None,
        check_whitespace: bool = True,
        check_special_chars: bool = False,
        check_embedded_uom: bool = False,
        audit_date_formats: bool = False,
        max_anomaly_ratio: float = 0.0,
        **kwargs: Any,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        raw_series: pd.Series = df[column].dropna().astype(str)
        total_records: int = len(raw_series)

        if total_records == 0:
            return (
                CheckStatus.PASSED,
                None,
                f"Column '{column}' is empty; pattern audit skipped.",
                {"total_records": 0},
            )

        anomalies: dict[str, int] = {}

        if pattern:
            regex_mismatch: int = int((~raw_series.str.contains(pattern, regex=True)).sum())
            if regex_mismatch > 0:
                anomalies["regex_mismatch_count"] = regex_mismatch

        if check_whitespace:
            multi_space_hits: int = int(raw_series.str.contains(RE_MULTI_SPACE, regex=True).sum())
            trailing_leading: int = int(raw_series.str.contains(r"^\s+|\s+$", regex=True).sum())
            if multi_space_hits > 0:
                anomalies["multi_spacing_count"] = multi_space_hits
            if trailing_leading > 0:
                anomalies["surrounding_whitespace_count"] = trailing_leading

        if check_special_chars:
            special_hits: int = int(raw_series.str.contains(RE_SPECIAL_CHAR, regex=True).sum())
            if special_hits > 0:
                anomalies["unexpected_special_chars"] = special_hits

        if check_embedded_uom:
            uom_hits: int = int(raw_series.str.contains(RE_EMBEDDED_UOM, regex=True).sum())
            if uom_hits > 0:
                anomalies["embedded_uom_count"] = uom_hits

        if audit_date_formats:
            invalid_dates: int = sum(
                1 for val in raw_series.unique() if not is_valid_mdy_date(val)
            )
            if invalid_dates > 0:
                anomalies["non_conforming_date_count"] = invalid_dates

        total_anomalies: int = sum(anomalies.values())
        anomaly_ratio: float = total_anomalies / total_records

        if anomaly_ratio <= max_anomaly_ratio:
            return (
                CheckStatus.PASSED,
                None,
                f"All records in '{column}' conform to pattern specifications.",
                {"audited_rows": total_records, "anomaly_ratio": round(anomaly_ratio, 4)},
            )

        metrics: dict[str, Any] = {
            "total_violations": total_anomalies,
            "anomaly_ratio": round(anomaly_ratio, 4),
            "violation_breakdown": anomalies,
            "audited_rows": total_records,
        }

        return (
            CheckStatus.FAILED,
            ReasonCode.PATTERN_ANOMALIES_FOUND,
            f"Detected {total_anomalies} pattern violation(s) in column '{column}'.",
            metrics,
        )


def evaluate_patterns(
    df: pd.DataFrame,
    column: str,
    severity: Severity = Severity.CRITICAL,
    **kwargs: Any,
) -> CheckResult:
    """Convenience functional wrapper for PatternEvaluator."""
    return PatternEvaluator().evaluate(df=df, column=column, severity=severity, **kwargs)
