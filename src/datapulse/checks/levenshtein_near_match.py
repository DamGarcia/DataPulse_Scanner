"""
Identifies distinct values within a column that differ by a small
Levenshtein edit distance, which may indicate typographical errors,
data-entry inconsistencies, or unintended duplicates.

Architectural Role:
- Modernized data quality check implementation conforming to BaseCheck contract.
- Performs bounded pairwise similarity analysis against normalized distinct column values.
- Emits standardized DataPulse check results and operational telemetry events.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import duckdb
import pandas as pd

from datapulse.core.check_contract import BaseCheck
from datapulse.core.common import (
    CheckStatus,
    ReasonCode,
    Severity,
)
from datapulse.core.events import LevenshteinNearMatchEvent
from datapulse.core.results import CheckResult
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import SuiteSpec

logger = logging.getLogger(__name__)


def lev_distance(left: str, right: str) -> int:
    """
    Calculate the exact Levenshtein distance between two strings.

    Uses the Wagner-Fischer dynamic programming algorithm with rolling
    rows, reducing auxiliary memory to O(min(len(left), len(right))).
    """
    if left == right:
        return 0

    if not left:
        return len(right)

    if not right:
        return len(left)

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


class LevenshteinEvaluator(BaseCheck):
    """
    Detects typographical near-matches among distinct values in a column.

    Responsibilities:
    - Stage 1 (pre_check): Validate target column existence and configuration parameters.
    - Stage 2 (run_check): Execute bounded pairwaise Levenshtein distance evaluation and collect near-match pairs.
    - Stage 3 (post_check): Enrich standardized quality-gate results.
    """

    MAX_VALUE_LENGTH: int = 256

    def __init__(
        self,
        name: str = "Levenshtein Near-Match Check",
        severity: Severity = Severity.CRITICAL,
        column: str = "value",
        max_distance: int = 1,
        max_distinct_threshold: int = 2000,
    ) -> None:
        """Initialize check identity, severity, and runtime configurations."""
        super().__init__(name=name, severity=severity)

        if not column or not column.strip():
            # Enforce non-empty column target to prevent runtime index errors
            raise ValueError("Evaluation column name cannot be empty.")

        self.column = column
        self.max_distance = max_distance
        self.max_distinct_threshold = max_distinct_threshold

    def _is_numeric_variant(
        self,
        left_value: str,
        right_value: str,
    ) -> bool:
        """Determine whether two values differ only in numeric content."""
        left_numeric_tokens: str = "".join(re.findall(r"\d+", left_value))
        right_numeric_tokens: str = "".join(re.findall(r"\d+", right_value))

        left_non_numeric: str = re.sub(r"\d+", "", left_value)
        right_non_numeric: str = re.sub(r"\d+", "", right_value)

        return (
            left_non_numeric == right_non_numeric
            and left_numeric_tokens != right_numeric_tokens
        )

    def pre_check(
        self,
        context: QualityGateExecutionContext,  # Standardized runtime execution state
    ) -> None:
        """
        Stage 1: Validate structural prerequisites before heavy execution.

        Raises:
            KeyError: If target column is missing from the dataset.
            ValueError: If configuration parameters are invalid.
        """
        df = context.get_in_memory_dataframe()

        if self.column not in df.columns:
            logger.warning(
                LevenshteinNearMatchEvent.COLUMN_NOT_FOUND,
                extra={"check_name": self.name, "column": self.column},
            )
            # Raise KeyError so BaseCheck.evaluate() cleanly catches and maps to COLUMN_MISSING
            raise KeyError(f"Column '{self.column}' does not exist in dataframe.")

        if not isinstance(self.max_distance, int) or self.max_distance < 1:
            logger.warning(
                LevenshteinNearMatchEvent.CONFIGURATION_INVALID,
                extra={
                    "check_name": self.name,
                    "column": self.column,
                    "parameter": "max_distance",
                    "value": self.max_distance,
                },
            )
            raise ValueError("max_distance must be a positive integer.")

        if (
            not isinstance(self.max_distinct_threshold, int)
            or self.max_distinct_threshold < 2
        ):
            logger.warning(
                LevenshteinNearMatchEvent.CONFIGURATION_INVALID,
                extra={
                    "check_name": self.name,
                    "column": self.column,
                    "parameter": "max_distinct_threshold",
                    "value": self.max_distinct_threshold,
                },
            )
            raise ValueError("max_distinct_threshold must be greater than 1.")

    def run_check(
        self,
        context: QualityGateExecutionContext,  # Standardized runtime execution state
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """
        Stage 2: Execute core Levenshtein near-match evaluation logic.

        Returns:
            Standard DataPulse raw status tuple for canonical result packaging.
        """
        df = context.get_in_memory_dataframe()

        logger.info(
            LevenshteinNearMatchEvent.EVALUATION_STARTED,
            extra={
                "check_name": self.name,
                "column": self.column,
                "max_distance": self.max_distance,
                "max_distinct_threshold": self.max_distinct_threshold,
            },
        )

        unique_values: list[str] = sorted(
            {
                str(value).strip()
                for value in df[self.column].dropna().unique()
                if str(value).strip()
            }
        )

        distinct_count: int = len(unique_values)

        if distinct_count > self.max_distinct_threshold:
            logger.warning(
                LevenshteinNearMatchEvent.CARDINALITY_THRESHOLD_EXCEEDED,
                extra={
                    "check_name": self.name,
                    "column": self.column,
                    "distinct_count": distinct_count,
                    "threshold": self.max_distinct_threshold,
                },
            )

            return (
                CheckStatus.ERROR,
                ReasonCode.ENGINE_ERROR,
                (
                    f"Cardinality ({distinct_count}) exceeds "
                    f"limit ({self.max_distinct_threshold}) for "
                    "pairwise comparison."
                ),
                {"distinct_count": distinct_count},
            )

        near_match_pairs: list[dict[str, Any]] = []
        comparisons_performed: int = 0
        skipped_length: int = 0
        skipped_numeric: int = 0

        for left_index in range(distinct_count):
            for right_index in range(left_index + 1, distinct_count):
                left_value: str = unique_values[left_index]
                right_value: str = unique_values[right_index]

                # Prune pairs where string length variance exceeds allowable threshold
                if abs(len(left_value) - len(right_value)) > self.max_distance:
                    skipped_length += 1
                    continue

                # Prune oversized strings to protect pipeline memory and CPU budgets
                if (
                    len(left_value) > self.MAX_VALUE_LENGTH
                    or len(right_value) > self.MAX_VALUE_LENGTH
                ):
                    skipped_length += 1
                    continue

                if self._is_numeric_variant(left_value, right_value):
                    skipped_numeric += 1
                    continue

                comparisons_performed += 1
                edit_distance: int = lev_distance(left_value, right_value)

                if 0 < edit_distance <= self.max_distance:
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
                "check_name": self.name,
                "column": self.column,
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
                f"No typographical near-matches found in column '{self.column}'.",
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
            # Bound payload size to prevent oversized result objects
            "pairs": near_match_pairs[:20],
        }

        return (
            CheckStatus.FAILED,
            ReasonCode.TYPOGRAPHICAL_NEAR_MATCH,
            f"Detected {len(near_match_pairs)} typographical near-match anomaly pair(s) in column '{self.column}'.",
            metrics,
        )


def evaluate_levenshtein(
    connection: duckdb.DuckDBPyConnection,  # Explicit active DuckDB connection
    spec: SuiteSpec,  # Validated declarative suite specification
    df: pd.DataFrame,  # Source DataFrame for algorithmic evaluation
    column: str,  # Column targeted for Levenshtein distance analysis
    severity: Severity,  # Severity assigned upon validation failure
    **kwargs: Any,  # Additional configuration (e.g., max_distance)
) -> CheckResult:
    """Execute the Levenshtein near-match evaluator via the canonical BaseCheck interface."""

    # Initialize execution context statically using explicit runtime handles instead of unbound 'self' references
    context = QualityGateExecutionContext.initialize_context(
        connection=connection,
        view_name="view_levenshtein_evaluation",
        spec=spec,
        target_path="in_memory_dataset",
        dataframe=df,
    )

    # Instantiate the concrete LevenshteinEvaluator subclass adhering to BaseCheck contract
    evaluator = LevenshteinEvaluator(
        name="levenshtein_near_match_check",
        column=column,
        severity=severity,
        max_distance=kwargs.get("max_distance", 1),
        max_distinct_threshold=kwargs.get("max_distinct_threshold", 2000),
    )

    # Delegate execution to BaseCheck.evaluate() to capture precise duration_ms and normalized exceptions
    return evaluator.evaluate(context)
