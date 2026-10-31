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

from src.datapulse.core.models.common import (
    CheckStatus,
    ReasonCode,
    Severity,
)
from src.datapulse.core.models.results import CheckResult
from src.datapulse.engine.evaluators.pandas_base_evaluator import (
    BaseEvaluator,
)
from src.datapulse.engine.logging.cluster_events import (
    ClusterLogEvent,
)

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

    def _normalize_key(self, value: str # Raw categorical value
                       ) -> str:
        """
        Produce a canonical grouping key.

        Business Rules:
            - Unicode representations are normalized.
            - Punctuation differences are ignored.
            - Consecutive whitespace is collapsed.
            - Case differences are ignored.

        Returns:
            Canonical grouping key.
        """

        normalized = unicodedata.normalize("NFKC", value)

        normalized = re.sub(
            r"[^\w\s]",
            "",
            normalized,
        )

        normalized = re.sub(
            r"\s+",
            " ",
            normalized,
        )

        return normalized.casefold().strip()

    def run_check(
        self,
        df: pd.DataFrame,   # Dataset under evaluation
        column: str,    # Target categorical column
        *,
        include_cluster_values: bool = False,   # When enabled, returns raw cluster variants. Intended for controlled diagnostic scenarios only.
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
                "column": column,
            },
        )

        if column not in df.columns:
            logger.warning(
                ClusterLogEvent.COLUMN_NOT_FOUND,
                extra={
                    "column": column,
                },
            )

            raise ValueError(
                f"Column '{column}' does not exist in the provided DataFrame."
            )

        unique_values: list[str] = []

        for value in df[column].dropna().unique():
            string_value = str(value).strip()

            if not string_value:
                continue

            if len(string_value) > self.MAX_VALUE_LENGTH:
                logger.warning(
                    ClusterLogEvent.VALUE_TRUNCATED,
                    extra={
                        "column": column,
                        "original_length": len(string_value),
                    },
                )

                string_value = string_value[: self.MAX_VALUE_LENGTH]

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

        for normalized_key, variants in (
            normalized_values_by_key.items()
        ):
            if len(variants) < 2:
                continue

            cluster = {
                "normalized_key": normalized_key,
                "variant_count": len(variants),
            }

            # Raw values are excluded by default because they may contain
            # regulated or sensitive data.
            if include_cluster_values:
                cluster["variants"] = sorted(variants)

            detected_clusters.append(cluster)

        duration_ms = round(
            (perf_counter() - start_time) * 1000,
            2,
        )

        if not detected_clusters:
            logger.info(
                ClusterLogEvent.NO_CLUSTERS_DETECTED,
                extra={
                    "column": column,
                    "unique_values": len(unique_values),
                    "duration_ms": duration_ms,
                },
            )

            return (
                CheckStatus.PASSED,
                None,
                (
                    f"No normalization clusters detected in "
                    f"column '{column}'."
                ),
                {
                    "unique_values_inspected": len(unique_values),
                    "cluster_count": 0,
                    "duration_ms": duration_ms,
                    "skipped_empty_keys": skipped_empty_keys,
                },
            )

        metrics: dict[str, Any] = {
            "unique_values_inspected": len(unique_values),
            "cluster_count": len(detected_clusters),
            "duration_ms": duration_ms,
            "skipped_empty_keys": skipped_empty_keys,
            "clusters": detected_clusters[
                : self.MAX_REPORTED_CLUSTERS
            ],
        }

        logger.info(
            ClusterLogEvent.CLUSTERS_DETECTED,
            extra={
                "column": column,
                "cluster_count": len(detected_clusters),
                "unique_values": len(unique_values),
                "duration_ms": duration_ms,
            },
        )

        logger.debug(
            ClusterLogEvent.EVALUATION_COMPLETED,
            extra={
                "column": column,
                "cluster_count": len(detected_clusters),
                "duration_ms": duration_ms,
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
            metrics,
        )


def evaluate_cluster(
    df: pd.DataFrame,   # Dataset under evaluation
    column: str,    # Target categorical column
    severity: Severity = Severity.CRITICAL, # Severity assigned to any resulting finding
    **kwargs: Any,
) -> CheckResult:
    """
    Execute normalization cluster detection.
    Replaces instantiating the evaluator

    Returns:
        Standardized quality check result.
    """

    return ClusterEvaluator().evaluate(
        df=df,
        column=column,
        severity=severity,
        **kwargs,
    )