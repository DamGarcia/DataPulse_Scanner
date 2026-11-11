"""
Identifies categorical values that normalize to the same canonical
representation after applying formatting normalization rules.

Examples:
    "New York"  -> "new york"
    "NEW YORK"  -> "new york"
    "New-York"  -> "new york"

Architectural Role:
    Data quality evaluator responsible for detecting formatting
    inconsistencies within categorical datasets.

Business Scope:
    - Detects normalization collisions.
    - Does not perform semantic matching.
    - Does not perform fuzzy matching.
    - Produces deterministic results suitable for automated validation.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import defaultdict
from time import perf_counter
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
from datapulse.core.events import (
    ClusterLogEvent,
    ClusterLogField,
)
from datapulse.core.results import CheckResult

logger = logging.getLogger(__name__)


class ClusterEvaluator(BaseEvaluator):
    """
    Evaluates categorical columns for normalization clusters.

    Responsibilities:
        - Generate canonical representations for categorical values.
        - Identify multiple source values that collapse to the same
          normalized representation.
        - Produce deterministic quality findings.
    """

    check_name: str = "categorical_cluster_check"
    check_type: str = "cluster_detection"

    MAX_VALUE_LENGTH: int = 10_000
    MAX_REPORTED_CLUSTERS: int = 20

    def _normalize_key(self, value: str) -> str:
        """
        Produce a canonical grouping key.

        Business Rules:
            - Unicode representations are normalized.
            - Punctuation differences are treated as whitespace separators.
            - Consecutive whitespace is collapsed.
            - Case differences are ignored.
        """
        # Normalize unicode characters to NFKC form
        normalized = unicodedata.normalize("NFKC", value)

        # Replace punctuation and underscores with whitespace instead of stripping
        normalized = re.sub(
            r"[\W_]+",
            " ",
            normalized,
        )

        # Collapse consecutive whitespace blocks into single spaces
        normalized = re.sub(
            r"\s+",
            " ",
            normalized,
        )

        return normalized.casefold().strip()

    def run_check(
        self,
        df: pd.DataFrame,  # Dataset under evaluation
        column: str,  # Target categorical column
        *,
        include_cluster_values: bool = False,  # When enabled, returns raw cluster variants for diagnostics
        **kwargs: Any,
    ) -> tuple[
        CheckStatus,
        ReasonCode | None,
        str,
        dict[str, Any],
    ]:
        """
        Evaluate a categorical column for normalization clusters.

        Business Rules:
            - Only unique non-null values are inspected.
            - Empty values are excluded.
            - Empty normalized keys are ignored.
            - Clusters require at least two distinct source values.

        Returns:
            Standard evaluator response tuple.

        Raises:
            ValueError:
                If the requested column does not exist.
        """
        start_time = perf_counter()

        logger.debug(
            ClusterLogEvent.EVALUATION_STARTED,
            extra={
                ClusterLogField.COLUMN: column,
            },
        )

        if column not in df.columns:
            logger.warning(
                ClusterLogEvent.COLUMN_NOT_FOUND,
                extra={
                    ClusterLogField.COLUMN: column,
                },
            )

            raise ValueError(
                f"Column '{column}' does not exist in the provided DataFrame."
            )

        unique_values: list[str] = []
        skipped_oversized_values = 0

        # Filter and inspect unique non-null values, skipping oversized strings safely
        for value in df[column].dropna().unique():
            string_value = str(value).strip()

            if not string_value:
                continue

            if len(string_value) > self.MAX_VALUE_LENGTH:
                logger.warning(
                    ClusterLogEvent.VALUE_TOO_LONG,
                    extra={
                        ClusterLogField.COLUMN: column,
                        ClusterLogField.ORIGINAL_LENGTH: len(string_value),
                    },
                )

                skipped_oversized_values += 1
                continue

            unique_values.append(string_value)

        normalized_values_by_key: dict[str, set[str]] = defaultdict(set)
        skipped_empty_keys = 0

        for value in unique_values:
            normalized_key = self._normalize_key(value)

            if not normalized_key:
                skipped_empty_keys += 1
                continue

            normalized_values_by_key[normalized_key].add(value)

        detected_clusters: list[dict[str, Any]] = []

        # Sort normalized cluster keys alphabetically before reporting for deterministic output
        for normalized_key, variants in sorted(normalized_values_by_key.items()):
            if len(variants) < 2:
                continue

            cluster = {
                "normalized_key": normalized_key,
                "variant_count": len(variants),
            }

            # Raw values are excluded by default to protect sensitive data.
            if include_cluster_values:
                cluster["variants"] = sorted(variants)

            detected_clusters.append(cluster)

        duration_ms = round(
            (perf_counter() - start_time) * 1000,
            2,
        )

        # Compute aggregate variant statistics and report truncation metadata
        total_variants_in_clusters = sum(c["variant_count"] for c in detected_clusters)
        reported_clusters = detected_clusters[: self.MAX_REPORTED_CLUSTERS]
        truncated_cluster_report = len(detected_clusters) > self.MAX_REPORTED_CLUSTERS

        # Ensure metric schemas remain strictly consistent across both return paths
        base_metrics: dict[str, Any] = {
            "unique_values_inspected": len(unique_values),
            "cluster_count": len(detected_clusters),
            "total_variants_in_clusters": total_variants_in_clusters,
            "reported_cluster_count": len(reported_clusters),
            "truncated_cluster_report": truncated_cluster_report,
            "duration_ms": duration_ms,
            "skipped_empty_keys": skipped_empty_keys,
            "skipped_oversized_values": skipped_oversized_values,
            "clusters": reported_clusters,
        }

        if not detected_clusters:
            logger.info(
                ClusterLogEvent.CLUSTERS_DETECTED,
                extra={
                    ClusterLogField.COLUMN: column,
                    ClusterLogField.CLUSTER_COUNT: 0,
                    ClusterLogField.UNIQUE_VALUES: len(unique_values),
                    ClusterLogField.DURATION_MS: duration_ms,
                },
            )

            # Ensure EVALUATION_COMPLETED is logged on the passing return path using ClusterLogField
            logger.debug(
                ClusterLogEvent.EVALUATION_COMPLETED,
                extra={
                    ClusterLogField.COLUMN: column,
                    ClusterLogField.CLUSTER_COUNT: 0,
                    ClusterLogField.DURATION_MS: duration_ms,
                },
            )

            return (
                CheckStatus.PASSED,
                None,
                f"No normalization clusters detected in column '{column}'.",
                base_metrics,
            )

        logger.info(
            ClusterLogEvent.CLUSTERS_DETECTED,
            extra={
                ClusterLogField.COLUMN: column,
                ClusterLogField.CLUSTER_COUNT: len(detected_clusters),
                ClusterLogField.UNIQUE_VALUES: len(unique_values),
                ClusterLogField.DURATION_MS: duration_ms,
            },
        )

        # Ensure EVALUATION_COMPLETED is logged on the failing return path using ClusterLogField
        logger.debug(
            ClusterLogEvent.EVALUATION_COMPLETED,
            extra={
                ClusterLogField.COLUMN: column,
                ClusterLogField.CLUSTER_COUNT: len(detected_clusters),
                ClusterLogField.DURATION_MS: duration_ms,
            },
        )

        return (
            CheckStatus.FAILED,
            ReasonCode.SPELLING_CLUSTERS_DETECTED,
            (
                f"Detected {len(detected_clusters)} normalization "
                f"cluster(s) in column '{column}', indicating "
                f"potential categorical standardization issues."
            ),
            base_metrics,
        )


def evaluate_cluster(
    df: pd.DataFrame,  # Dataset under evaluation
    column: str,  # Target categorical column
    severity: Severity = Severity.CRITICAL,  # Severity assigned to any resulting finding
    **kwargs: Any,
) -> CheckResult:
    """
    Execute normalization cluster detection.
    Replaces instantiating the evaluator directly.

    Returns:
        Standardized quality check result.
    """
    return ClusterEvaluator().evaluate(
        df=df,
        column=column,
        severity=severity,
        **kwargs,
    )
