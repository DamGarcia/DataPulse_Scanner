"""
Provides column-level data quality validation focused on structural
formatting and pattern compliance checks.

Architectural Role:
- Data quality evaluation component within the DataPulse validation engine
- Executes pattern-based validation against pandas DataFrame columns
- Produces standardized evaluation results consumed by reporting and
  quality-monitoring workflows

Supported Audits:
- Regex pattern compliance
- Whitespace anomalies
- Unexpected special characters
- Embedded units of measure (UOM)
- Date-format conformance

Design Notes:
- Null values are excluded from evaluation.
- Empty columns are treated as successfully evaluated.
- A single record may violate multiple rules.
- Failure decisions are based on the ratio of affected rows rather than
  aggregate violation counts to provide a meaningful quality metric.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.datapulse.core.domain_patterns import (
    RE_EMBEDDED_UOM,
    RE_MULTI_SPACE,
    RE_SPECIAL_CHAR,
    is_valid_mdy_date,
)
from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from src.datapulse.core.models.results import CheckResult
from src.datapulse.engine.evaluators.pandas_base_evaluator import BaseEvaluator


class PatternEvaluator(BaseEvaluator):
    """
    Evaluates column-level pattern and formatting compliance.

    Responsibilities:
    - Validate values against caller-supplied regex patterns
    - Detect whitespace anomalies
    - Identify unexpected special characters
    - Detect embedded units of measure
    - Audit date-format consistency

    Business Rule:
    Multiple anomaly types may be detected within the same record.
    The evaluator tracks both total violations and distinct affected
    rows to avoid inflating failure ratios.
    """

    check_name: str = "pattern_audit_check"
    check_type: str = "data_pattern_anomaly"

    def run_check(
        self,
        df: pd.DataFrame,   # Source dataframe containing the target column
        column: str,    # Column to evaluate
        *,
        pattern: str | None = None, # Optional regex pattern that values must satisfy
        check_whitespace: bool = True,  # Detect repeated internal spaces and leading/trailing whitespaces
        check_special_chars: bool = False,  # Detect values matching RE_SPECIAL_CHAR
        check_embedded_uom: bool = False,   # Detect embedded units of measure
        audit_date_formats: bool = False,   # Validate values against supported MDY date formats
        max_anomaly_ratio: float = 0.0, # Max allowed ratio of affected rows before the evaluation fails
        **kwargs: Any,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """
        Execute pattern-compliance validation against a dataframe column.

        Returns:
            Tuple containing:
                - CheckStatus
                - ReasonCode or None
                - Human-readable message
                - Metrics dictionary

        Raises:
            ValueError:
                If the requested column does not exist.
                If the supplied regex pattern is invalid.
        """
        if column not in df.columns:
            raise ValueError(f"Column '{column}' does not exist in the dataframe.")

        raw_series: pd.Series = df[column].dropna().astype(str)
        total_records: int = len(raw_series)

        if total_records == 0:
            return (
                CheckStatus.PASSED,
                None,
                f"Column '{column}' contains no non-null values; pattern audit skipped.",
                {"total_records": 0},
            )

        anomalies: dict[str, int] = {}

        # Tracks distinct rows impacted by at least one anomaly category.
        affected_mask = pd.Series(False, index=raw_series.index)

        if pattern:
            try:
                compiled_pattern = re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    f"Invalid regex pattern supplied for column '{column}'."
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

        if check_whitespace:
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
            surrounding_whitespace_hits: int = int(
                surrounding_whitespace_mask.sum()
            )

            if multi_space_hits > 0:
                anomalies["multi_spacing_count"] = multi_space_hits
                affected_mask |= multi_space_mask

            if surrounding_whitespace_hits > 0:
                anomalies["surrounding_whitespace_count"] = (
                    surrounding_whitespace_hits
                )
                affected_mask |= surrounding_whitespace_mask

        if check_special_chars:
            special_mask = raw_series.str.contains(
                RE_SPECIAL_CHAR,
                regex=True,
                na=False,
            )

            special_hits: int = int(special_mask.sum())

            if special_hits > 0:
                anomalies["unexpected_special_chars"] = special_hits
                affected_mask |= special_mask

        if check_embedded_uom:
            uom_mask = raw_series.str.contains(
                RE_EMBEDDED_UOM,
                regex=True,
                na=False,
            )

            uom_hits: int = int(uom_mask.sum())

            if uom_hits > 0:
                anomalies["embedded_uom_count"] = uom_hits
                affected_mask |= uom_mask

        if audit_date_formats:
            # Date validation is performed against unique values to avoid
            # repeatedly parsing identical strings in large datasets.
            invalid_values = {
                value
                for value in raw_series.unique()
                if not is_valid_mdy_date(value)
            }

            invalid_dates: int = len(invalid_values)

            if invalid_dates > 0:
                anomalies["non_conforming_date_count"] = invalid_dates
                affected_mask |= raw_series.isin(invalid_values)

        total_violations: int = sum(anomalies.values())
        affected_rows: int = int(affected_mask.sum())
        anomaly_ratio: float = affected_rows / total_records

        if anomaly_ratio <= max_anomaly_ratio:
            return (
                CheckStatus.PASSED,
                None,
                f"All records in '{column}' conform to configured pattern requirements.",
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
                f"in column '{column}'."
            ),
            metrics,
        )


def evaluate_patterns(
    df: pd.DataFrame,   # Source dataframe
    column: str,    # Column to evaluate
    severity: Severity = Severity.CRITICAL, # Severity assigned to the resulting check outcome
    **kwargs: Any,  # Additional Evaluator config
) -> CheckResult:
    """
    Execute pattern validation using the standard evaluator framework.
    Replaces instatiating the Evaluator.

    Returns:
        Standardized CheckResult instance.
    """
    return PatternEvaluator().evaluate(
        df=df,
        column=column,
        severity=severity,
        **kwargs,
    )