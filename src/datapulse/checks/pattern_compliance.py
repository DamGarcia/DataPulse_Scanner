"""
Provides column-level data quality validation focused on structural
formatting and pattern compliance checks.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from datapulse.checks.domain_patterns import (
    RE_EMBEDDED_UOM,
    RE_MULTI_SPACE,
    RE_SPECIAL_CHAR,
    is_valid_mdy_date,
)
from datapulse.core.check_contract import BaseCheck
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.core.results import CheckResult
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext


class PatternEvaluator(BaseCheck):
    """Evaluates column-level pattern and formatting compliance.

    Responsibilities:
    - Stage 1 (pre_check): Validate target column identifier safety and presence.
    - Stage 2 (run_check): Execute pattern compliance checks and calculate anomaly ratios.
    - Stage 3 (post_check): Enrich standardized quality-gate results.
    """

    def __init__(
        self,
        name: str = "pattern_audit_check",
        severity: Severity = Severity.CRITICAL,
        *,
        column: str,
        pattern: str | None = None,
        check_whitespace: bool = True,
        check_special_chars: bool = False,
        check_embedded_uom: bool = False,
        audit_date_formats: bool = False,
        max_anomaly_ratio: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """Initialize the pattern evaluator with configuration constraints."""
        super().__init__(name=name, severity=severity)
        self.column = column
        self.pattern = pattern
        self.check_whitespace = check_whitespace
        self.check_special_chars = check_special_chars
        self.check_embedded_uom = check_embedded_uom
        self.audit_date_formats = audit_date_formats
        self.max_anomaly_ratio = max_anomaly_ratio
        self.extra_kwargs = kwargs

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        """Stage 1: Validate structural prerequisites before running core checks.

        Raises:
            ValueError: If the target column is missing from the dataset.
        """
        df = context.get_in_memory_dataframe()
        if not self.column or not self.column.strip():
            raise ValueError("Target column identifier cannot be empty.")

        if self.column not in df.columns:
            # Fail fast to prevent downstream KeyError during metric calculation
            raise ValueError(f"Column '{self.column}' does not exist in the dataframe.")

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Stage 2: Execute core pattern-compliance validation against the dataframe column."""
        df = context.get_in_memory_dataframe()
        raw_series: pd.Series = df[self.column].dropna().astype(str)
        total_records: int = len(raw_series)

        if total_records == 0:
            return (
                CheckStatus.PASSED,
                None,
                f"Column '{self.column}' contains no non-null values; pattern audit skipped.",
                {"total_records": 0},
            )

        anomalies: dict[str, int] = {}
        affected_mask = pd.Series(False, index=raw_series.index)

        if self.pattern:
            try:
                compiled_pattern = re.compile(self.pattern)
            except re.error as exc:
                raise ValueError(
                    f"Invalid regex pattern supplied for column '{self.column}'."
                ) from exc

            mismatch_mask = ~raw_series.str.contains(
                compiled_pattern,
                regex=True,
                na=False,
            )
            regex_mismatch: int = int(mismatch_mask.sum())

            if regex_mismatch > 0:
                anomalies["regex_mismatch_count"] = regex_mismatch
                affected_mask |= mismatch_mask

        if self.check_whitespace:
            multi_space_mask = raw_series.str.contains(
                RE_MULTI_SPACE,
                regex=True,
                na=False,
            )
            surrounding_whitespace_mask = raw_series.str.contains(
                r"^\s+|\s+$",
                regex=True,
                na=False,
            )

            multi_space_hits: int = int(multi_space_mask.sum())
            surrounding_whitespace_hits: int = int(surrounding_whitespace_mask.sum())

            if multi_space_hits > 0:
                anomalies["multi_spacing_count"] = multi_space_hits
                affected_mask |= multi_space_mask

            if surrounding_whitespace_hits > 0:
                anomalies["surrounding_whitespace_count"] = surrounding_whitespace_hits
                affected_mask |= surrounding_whitespace_mask

        if self.check_special_chars:
            special_mask = raw_series.str.contains(
                RE_SPECIAL_CHAR,
                regex=True,
                na=False,
            )
            special_hits: int = int(special_mask.sum())

            if special_hits > 0:
                anomalies["unexpected_special_chars"] = special_hits
                affected_mask |= special_mask

        if self.check_embedded_uom:
            uom_mask = raw_series.str.contains(
                RE_EMBEDDED_UOM,
                regex=True,
                na=False,
            )
            uom_hits: int = int(uom_mask.sum())

            if uom_hits > 0:
                anomalies["embedded_uom_count"] = uom_hits
                affected_mask |= uom_mask

        if self.audit_date_formats:
            invalid_values = {
                value for value in raw_series.unique() if not is_valid_mdy_date(value)
            }
            invalid_dates: int = len(invalid_values)

            if invalid_dates > 0:
                anomalies["non_conforming_date_count"] = invalid_dates
                affected_mask |= raw_series.isin(invalid_values)

        total_violations: int = sum(anomalies.values())
        affected_rows: int = int(affected_mask.sum())
        anomaly_ratio: float = affected_rows / total_records

        if anomaly_ratio <= self.max_anomaly_ratio:
            return (
                CheckStatus.PASSED,
                None,
                f"All records in '{self.column}' conform to configured pattern requirements.",
                {
                    "audited_rows": total_records,
                    "affected_rows": affected_rows,
                    "anomaly_ratio": round(anomaly_ratio, 4),
                },
            )

        metrics: dict[str, Any] = {
            "total_violations": total_violations,
            "affected_rows": affected_rows,
            "anomaly_ratio": round(anomaly_ratio, 4),
            "violation_breakdown": anomalies,
            "audited_rows": total_records,
        }

        return (
            CheckStatus.FAILED,
            ReasonCode.PATTERN_ANOMALIES_FOUND,
            (
                f"Detected pattern anomalies affecting "
                f"{affected_rows} of {total_records} record(s) "
                f"in column '{self.column}'."
            ),
            metrics,
        )


def evaluate_patterns(
    context: QualityGateExecutionContext,
    column: str,
    name: str = "pattern_audit_check",
    severity: Severity = Severity.CRITICAL,
    **kwargs: Any,
) -> CheckResult:
    """Execute pattern validation using the canonical BaseCheck framework.

    Instantiates the PatternEvaluator and delegates execution through the
    protected .evaluate() lifecycle template method.
    """
    evaluator = PatternEvaluator(
        name=name,
        severity=severity,
        column=column,
        **kwargs,
    )
    return evaluator.evaluate(context)
