"""
Identifies distinct values within a column that differ by a small
Levenshtein edit distance, which may indicate typographical errors,
data-entry inconsistencies, or unintended duplicates.

Architectural Role:
- Data quality evaluator implementation.
- Performs bounded pairwise similarity analysis against normalized
  distinct column values.
- Produces standardized DataPulse check results and telemetry events.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import pandas as pd

from datapulse.checks.base_evaluator import (
    BaseEvaluator,
)
from datapulse.core.common import (
    CheckStatus,
    ReasonCode,
    Severity,
)
from datapulse.core.events import LevenshteinNearMatchEvent
from datapulse.core.results import CheckResult

logger = logging.getLogger(__name__)


def lev_distance(left: str, right: str) -> int:
    """
    Calculate the exact Levenshtein distance between two strings.

    The distance is the minimum number of single-character insertions,
    deletions, and substitutions required to transform ``left`` into
    ``right``.

    Uses the Wagner-Fischer dynamic programming algorithm with rolling
    rows, reducing auxiliary memory to O(min(len(left), len(right))).

    Args:
        left: First string to compare.
        right: Second string to compare.

    Returns:
        The exact Levenshtein edit distance.
    """
    if left == right:
        return 0

    if not left:
        return len(right)

    if not right:
        return len(left)

    # Keep the shorter string as the DP row to minimize memory usage.
    if len(left) < len(right):
        left, right = right, left

    previous_row: list[int] = list(range(len(right) + 1))

    for left_index, left_char in enumerate(left, start=1):
        current_row: list[int] = [left_index]

        for right_index, right_char in enumerate(right, start=1):
            insertion_cost = current_row[right_index - 1] + 1
            deletion_cost = previous_row[right_index] + 1
            substitution_cost = previous_row[right_index - 1] + (
                left_char != right_char
            )

            current_row.append(min(insertion_cost, deletion_cost, substitution_cost))

        previous_row = current_row

    return previous_row[-1]


class LevenshteinEvaluator(BaseEvaluator):
    """
    Detects typographical near-matches among distinct values in a column.

    Responsibilities:
    - Normalize and deduplicate candidate values.
    - Execute bounded pairwise Levenshtein comparisons.
    - Exclude numeric-only variants.
    - Emit structured operational telemetry.
    - Return standardized evaluation outcomes.
    """

    check_name: str = "pairwise_levenshtein_check"
    check_type: str = "levenshtein_match"

    MAX_VALUE_LENGTH: int = 256

    def _is_numeric_variant(
        self,
        left_value: str,
        right_value: str,
    ) -> bool:
        """
        Determine whether two values differ only in numeric content.

        Examples:
            BATCH-001 vs BATCH-002 -> True
            ITEM1A vs ITEM2A -> True
            APPLE vs APLE -> False

        Returns:
            True when non-numeric portions are identical and numeric
            portions differ.
        """

        left_numeric_tokens: str = "".join(re.findall(r"\d+", left_value))
        right_numeric_tokens: str = "".join(re.findall(r"\d+", right_value))

        left_non_numeric: str = re.sub(r"\d+", "", left_value)
        right_non_numeric: str = re.sub(r"\d+", "", right_value)

        return (
            left_non_numeric == right_non_numeric
            and left_numeric_tokens != right_numeric_tokens
        )

    def run_check(
        self,
        df: pd.DataFrame,  # Source dataframe
        column: str,  # Column under evaluation
        *,
        max_distance: int = 1,  # Max edit distance considered a near-match
        max_distinct_threshold: int = 2000,  # Max permitted cardinality for pairwise analysis
        **kwargs: Any,
    ) -> tuple[
        CheckStatus,
        ReasonCode | None,
        str,
        dict[str, Any],
    ]:
        """
        Evaluate a column for typographical near-matches.

        Business Rules:
        - Exact matches are ignored.
        - Numeric-only variants are excluded.
        - Pairwise analysis is rejected when cardinality exceeds the
          configured threshold.
        - Length-difference pruning avoids unnecessary distance
          calculations.

        Returns:
            Standard DataPulse evaluator result tuple.
        """

        logger.info(
            LevenshteinNearMatchEvent.EVALUATION_STARTED,
            extra={
                "check_name": self.check_name,
                "column": column,
                "max_distance": max_distance,
                "max_distinct_threshold": max_distinct_threshold,
            },
        )

        try:
            if column not in df.columns:
                logger.warning(
                    LevenshteinNearMatchEvent.COLUMN_NOT_FOUND,
                    extra={
                        "check_name": self.check_name,
                        "column": column,
                    },
                )

                return (
                    CheckStatus.ERROR,
                    ReasonCode.COLUMN_MISSING,
                    f"Column '{column}' does not exist in dataframe.",
                    {},
                )

            if not isinstance(max_distance, int) or max_distance < 1:
                logger.warning(
                    LevenshteinNearMatchEvent.CONFIGURATION_INVALID,
                    extra={
                        "check_name": self.check_name,
                        "column": column,
                        "parameter": "max_distance",
                        "value": max_distance,
                    },
                )

                return (
                    CheckStatus.ERROR,
                    ReasonCode.ENGINE_ERROR,
                    "max_distance must be a positive integer.",
                    {},
                )

            if (
                not isinstance(max_distinct_threshold, int)
                or max_distinct_threshold < 2
            ):
                logger.warning(
                    LevenshteinNearMatchEvent.CONFIGURATION_INVALID,
                    extra={
                        "check_name": self.check_name,
                        "column": column,
                        "parameter": "max_distinct_threshold",
                        "value": max_distinct_threshold,
                    },
                )

                return (
                    CheckStatus.ERROR,
                    ReasonCode.ENGINE_ERROR,
                    ("max_distinct_threshold must be greater than 1."),
                    {},
                )

            unique_values: list[str] = sorted(
                {
                    str(value).strip()
                    for value in df[column].dropna().unique()
                    if str(value).strip()
                }
            )

            distinct_count: int = len(unique_values)

            if distinct_count > max_distinct_threshold:
                logger.warning(
                    LevenshteinNearMatchEvent.CARDINALITY_THRESHOLD_EXCEEDED,
                    extra={
                        "check_name": self.check_name,
                        "column": column,
                        "distinct_count": distinct_count,
                        "threshold": max_distinct_threshold,
                    },
                )

                return (
                    CheckStatus.ERROR,
                    ReasonCode.ENGINE_ERROR,
                    (
                        f"Cardinality ({distinct_count}) exceeds "
                        f"limit ({max_distinct_threshold}) for "
                        "pairwise comparison."
                    ),
                    {
                        "distinct_count": distinct_count,
                    },
                )

            near_match_pairs: list[dict[str, Any]] = []

            comparisons_performed: int = 0
            skipped_length: int = 0
            skipped_numeric: int = 0

            for left_index in range(distinct_count):
                for right_index in range(
                    left_index + 1,
                    distinct_count,
                ):
                    left_value: str = unique_values[left_index]
                    right_value: str = unique_values[right_index]

                    # Levenshtein distance cannot be <= max_distance
                    # when string lengths differ by more than the
                    # permitted threshold.
                    if abs(len(left_value) - len(right_value)) > max_distance:
                        skipped_length += 1
                        continue

                    # Extremely long strings can create excessive
                    # computational cost with limited anomaly value.
                    if (
                        len(left_value) > self.MAX_VALUE_LENGTH
                        or len(right_value) > self.MAX_VALUE_LENGTH
                    ):
                        skipped_length += 1
                        continue

                    if self._is_numeric_variant(
                        left_value,
                        right_value,
                    ):
                        skipped_numeric += 1
                        continue

                    comparisons_performed += 1

                    edit_distance: int = lev_distance(
                        left_value,
                        right_value,
                    )

                    if 0 < edit_distance <= max_distance:
                        near_match_pairs.append(
                            {
                                "source": left_value,
                                "target": right_value,
                                "edit_distance": edit_distance,
                            }
                        )

            logger.info(
                LevenshteinNearMatchEvent.EVALUATION_COMPLETED,
                extra={
                    "check_name": self.check_name,
                    "column": column,
                    "distinct_count": distinct_count,
                    "comparisons_performed": comparisons_performed,
                    "near_match_count": len(near_match_pairs),
                    "skipped_length": skipped_length,
                    "skipped_numeric": skipped_numeric,
                },
            )

            if not near_match_pairs:
                return (
                    CheckStatus.PASSED,
                    None,
                    (f"No typographical near-matches found in column '{column}'."),
                    {
                        "distinct_count": distinct_count,
                        "pair_count": 0,
                        "comparisons_performed": comparisons_performed,
                        "skipped_length": skipped_length,
                        "skipped_numeric": skipped_numeric,
                    },
                )

            metrics: dict[str, Any] = {
                "distinct_count": distinct_count,
                "pair_count": len(near_match_pairs),
                "comparisons_performed": comparisons_performed,
                "skipped_length": skipped_length,
                "skipped_numeric": skipped_numeric,
                # Bound payload size to prevent oversized result
                # objects when many anomalies are detected.
                "pairs": near_match_pairs[:20],
            }

            return (
                CheckStatus.FAILED,
                ReasonCode.TYPOGRAPHICAL_NEAR_MATCH,
                (
                    f"Detected {len(near_match_pairs)} "
                    f"typographical near-match anomaly pair(s) "
                    f"in column '{column}'."
                ),
                metrics,
            )

        except Exception:
            logger.exception(
                LevenshteinNearMatchEvent.EVALUATION_FAILED,
                extra={
                    "check_name": self.check_name,
                    "column": column,
                },
            )

            return (
                CheckStatus.ERROR,
                ReasonCode.ENGINE_ERROR,
                ("Unexpected error occurred during Levenshtein near-match evaluation."),
                {},
            )


def evaluate_levenshtein(
    df: pd.DataFrame,  # Source dataframe
    column: str,  # Column to evaluate
    severity: Severity = Severity.CRITICAL,  # Severity assigned to failures
    **kwargs: Any,  # Additional evaluator configuration
) -> CheckResult:
    """
    Execute the Levenshtein near-match evaluator.
    Replace instantiating the evaluator

    Returns:
        Standardized check execution result.
    """

    return LevenshteinEvaluator().evaluate(
        df=df,
        column=column,
        severity=severity,
        **kwargs,
    )
