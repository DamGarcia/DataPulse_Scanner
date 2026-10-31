"""
Validates column values against an approved reference domain.

Architectural Role:
This evaluator enforces domain integrity rules used for reference data
validation, master data governance, and lookup-domain compliance checks.

Validation is performed against distinct non-null values rather than
individual rows. This keeps execution cost proportional to domain
cardinality while still identifying invalid categories.

Fuzzy matching is used only for diagnostics and never influences the
pass/fail outcome.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Iterable

import pandas as pd

from src.datapulse.core.models.common import (
    CheckStatus,
    ReasonCode,
    Severity,
)
from src.datapulse.core.models.results import CheckResult
from src.datapulse.engine.evaluators.pandas_base_evaluator import (
    BaseEvaluator,
)

MAX_DIAGNOSTIC_VALUES = 50
MAX_UNAPPROVED_SAMPLE = 10
MAX_FUZZY_REFERENCE_SIZE = 10_000


def normalize_domain_value(value: Any) -> str:
    """
    Normalizes values for domain comparison.

    Business Rules
    --------------
    - Leading and trailing whitespace is ignored.
    - Comparisons are case-insensitive.
    """
    return str(value).strip().casefold()


def find_best_match(
    value: str, # Value requiring a suggestion
    candidates: Iterable[str],  # Approved reference values
) -> tuple[str | None, float]:
    """
    Finds the most similar candidate value.

    Returns:
    tuple[str | None, float]
        The closest matching value and its similarity score.
    """
    best_match: str | None = None
    best_score = 0.0

    normalized_value = value.casefold()

    for candidate in candidates:
        score = SequenceMatcher(
            None,
            normalized_value,
            candidate.casefold(),
        ).ratio()

        if score > best_score:
            best_score = score
            best_match = candidate

    return best_match, best_score


class ReferenceDomainEvaluator(BaseEvaluator):
    """
    Validates dataset values against an approved reference domain.

    Responsibilities:
    - Detect values outside the approved domain.
    - Calculate the invalid-value ratio.
    - Determine pass/fail status using configurable thresholds.
    - Generate bounded fuzzy-match diagnostics.
    """

    check_name = "reference_domain_validation"
    check_type = "reference_domain"

    def run_check(
        self,
        df: pd.DataFrame,   # Dataset under evaluation
        column: str,    # Column containing values to validate
        *,
        approved_values: Iterable[str], # Authoritative collection of permitted values
        max_mismatch_ratio: float = 0.0,    # Max allowable ratio of invalid distinct values
        fuzzy_tolerance: float = 0.85,  # Min similarity score required before a suggested correction is included in diagnostics
        include_value_samples: bool = False,    # Controls whether invalid values are included in metrics. Disabled by default to reduce accidental data exposure
        **kwargs: Any,
    ) -> tuple[
        CheckStatus,
        ReasonCode | None,
        str,
        dict[str, Any],
    ]:
        """
        Evaluates a column against an approved reference domain.

        Returns:
        tuple
            Standard evaluator response containing status,
            reason code, message, and metrics.
        """
        if column not in df.columns:
            raise ValueError(
                f"Column '{column}' does not exist in the dataset."
            )

        if not 0.0 <= max_mismatch_ratio <= 1.0:
            raise ValueError(
                "max_mismatch_ratio must be between 0.0 and 1.0."
            )

        if not 0.0 <= fuzzy_tolerance <= 1.0:
            raise ValueError(
                "fuzzy_tolerance must be between 0.0 and 1.0."
            )

        approved_lookup = {
            normalize_domain_value(value)
            for value in approved_values
        }

        approved_display_values = [
            str(value).strip()
            for value in approved_values
        ]

        target_values = (
            df[column]
            .dropna()
            .astype(str)
            .str.strip()
        )

        unique_values = list(target_values.unique())

        if not unique_values:
            return (
                CheckStatus.PASSED,
                None,
                f"Column '{column}' contains no non-null values.",
                {
                    "total_records": len(df),
                    "unapproved_count": 0,
                },
            )

        unapproved_values = [
            value
            for value in unique_values
            if normalize_domain_value(value) not in approved_lookup
        ]

        mismatch_ratio = (
            len(unapproved_values) / len(unique_values)
        )

        if mismatch_ratio <= max_mismatch_ratio:
            return (
                CheckStatus.PASSED,
                None,
                (
                    f"Column '{column}' complies with the approved "
                    "reference domain."
                ),
                {
                    "unique_checked": len(unique_values),
                    "unapproved_count": len(unapproved_values),
                    "mismatch_ratio": round(mismatch_ratio, 4),
                },
            )

        fuzzy_diagnostics: dict[str, dict[str, Any]] = {}

        # Bound diagnostic work to prevent excessive execution costs
        # when invalid domains or reference sets become very large.
        if len(approved_display_values) <= MAX_FUZZY_REFERENCE_SIZE:
            for value in unapproved_values[:MAX_DIAGNOSTIC_VALUES]:
                match, score = find_best_match(
                    value,
                    approved_display_values,
                )

                if match and score >= fuzzy_tolerance:
                    fuzzy_diagnostics[value] = {
                        "suggested_match": match,
                        "similarity": round(score, 3),
                    }

        metrics: dict[str, Any] = {
            "unapproved_count": len(unapproved_values),
            "total_unique": len(unique_values),
            "mismatch_ratio": round(mismatch_ratio, 4),
            "fuzzy_near_matches": fuzzy_diagnostics,
        }

        if include_value_samples:
            metrics["unapproved_sample"] = (
                unapproved_values[:MAX_UNAPPROVED_SAMPLE]
            )

        return (
            CheckStatus.FAILED,
            ReasonCode.UNAPPROVED_VALUE_FOUND,
            (
                f"Found {len(unapproved_values)} unapproved distinct "
                f"value(s) in column '{column}'."
            ),
            metrics,
        )


def evaluate_reference_domain(
    df: pd.DataFrame,   # Dataset under evaluation
    column: str,    # Column to validate
    approved_values: Iterable[str], # Authoritative collection of permitted values
    severity: Severity = Severity.CRITICAL, # Severity assigned to validation failures
    **kwargs: Any,
) -> CheckResult:
    """
    Functional entry point for reference-domain validation.
    Replaces instantiating the evaluator

    Returns
    -------
    CheckResult
        Standardized evaluation result.
    """
    return ReferenceDomainEvaluator().evaluate(
        df=df,
        column=column,
        severity=severity,
        approved_values=approved_values,
        **kwargs,
    )