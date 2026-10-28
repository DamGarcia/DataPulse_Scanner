"""Evaluates values against an approved baseline list, detecting unapproved categorical entries."""

from __future__ import annotations

from typing import Any, Iterable

import pandas as pd

from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from src.datapulse.core.models.results import CheckResult
from src.datapulse.core.text_utils import find_best_match
from src.datapulse.engine.evaluators.pandas_base_evaluator import BaseEvaluator


class CrossTableEvaluator(BaseEvaluator):
    """Check 1: Audits target column against an approved baseline reference domain."""

    check_name: str = "cross_table_parity_check"
    check_type: str = "cross_table_comparison"

    def run_check(
        self,
        df: pd.DataFrame,
        column: str,
        *,
        approved_values: Iterable[str],
        max_mismatch_ratio: float = 0.0,
        fuzzy_tolerance: float = 0.85,
        **kwargs: Any,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        baseline_set: set[str] = {str(val).strip() for val in approved_values}
        target_series: pd.Series = df[column].dropna().astype(str).str.strip()
        unique_targets: list[str] = list(target_series.unique())

        if not unique_targets:
            return (
                CheckStatus.PASSED,
                None,
                f"Column '{column}' has no non-null records to evaluate.",
                {"total_records": len(df), "unapproved_count": 0},
            )

        unapproved_values: list[str] = [
            val for val in unique_targets if val not in baseline_set
        ]
        mismatch_ratio: float = len(unapproved_values) / len(unique_targets)

        if mismatch_ratio <= max_mismatch_ratio:
            return (
                CheckStatus.PASSED,
                None,
                f"Column '{column}' values comply with the approved baseline.",
                {
                    "unique_checked": len(unique_targets),
                    "unapproved_count": len(unapproved_values),
                    "mismatch_ratio": round(mismatch_ratio, 4),
                },
            )

        fuzzy_diagnostics: dict[str, dict[str, Any]] = {}
        for unapproved in unapproved_values[:50]:
            match, score = find_best_match(unapproved, list(baseline_set))
            if score >= fuzzy_tolerance:
                fuzzy_diagnostics[unapproved] = {
                    "suggested_match": match,
                    "similarity": round(score, 3),
                }

        metrics: dict[str, Any] = {
            "unapproved_count": len(unapproved_values),
            "total_unique": len(unique_targets),
            "mismatch_ratio": round(mismatch_ratio, 4),
            "unapproved_sample": unapproved_values[:10],
            "fuzzy_near_matches": fuzzy_diagnostics,
        }

        return (
            CheckStatus.FAILED,
            ReasonCode.UNAPPROVED_VALUE_FOUND,
            f"Found {len(unapproved_values)} unapproved distinct value(s) in column '{column}'.",
            metrics,
        )


def evaluate_cross_table(
    df: pd.DataFrame,
    column: str,
    approved_values: Iterable[str],
    severity: Severity = Severity.CRITICAL,
    **kwargs: Any,
) -> CheckResult:
    """Convenience functional wrapper for CrossTableEvaluator."""
    return CrossTableEvaluator().evaluate(
        df=df, column=column, severity=severity, approved_values=approved_values, **kwargs
    )
