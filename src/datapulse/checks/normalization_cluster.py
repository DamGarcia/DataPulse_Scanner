"""
Identifies categorical values that normalize to the same standardized
representation after applying formatting normalization rules.

Architectural Role:
    Data quality evaluator responsible for detecting formatting
    inconsistencies within categorical datasets under the canonical
    BaseCheck lifecycle contract.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import defaultdict
from typing import Any, Self

from datapulse.core.check_contract import BaseCheck
from datapulse.core.common import (
    CheckStatus,
    ReasonCode,
    Severity,
)
from datapulse.core.events import (
    ClusterLogEvent,
    ClusterLogField,
)
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import CheckSpec, ClusterDetectionCheckSpec

logger = logging.getLogger(__name__)


class NormalizationClusterCheck(BaseCheck):
    """
    Identifies inconsistent formatting in categorical columns
    by detecting different values that normalize to the same standardized representation.

    Responsibilities:
    - Stage 1 (pre_check): Validate DataFrame presence and column availability.
    - Stage 2 (run_check): Generate normalized keys, detect clusters, and compute metrics.
    - Stage 3 (post_check): Enrich standardized quality-gate results.
    """

    MAX_VALUE_LENGTH: int = 10_000
    MAX_REPORTED_CLUSTERS: int = 20

    def __init__(
        self,
        column: str,  # Target categorical column to evaluate
        name: str = "cluster_detection",  # Human-readable check identifier
        severity: Severity = Severity.CRITICAL,  # Business impact classification
        include_cluster_values: bool = False,  # Whether to include raw variants in metrics
    ) -> None:
        super().__init__(name=name, severity=severity)
        self.column = column
        self.include_cluster_values = include_cluster_values

    def _normalize_key(self, value: str) -> str:
        """
        Produce a canonical grouping key.

        Business Rules:
            - Unicode representations are normalized (NFKC).
            - Punctuation differences are treated as whitespace separators.
            - Consecutive whitespace is collapsed.
            - Case differences are ignored.
        """
        # Normalize unicode characters to NFKC form - Normalization Form Kompatibility Composition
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

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        if not isinstance(spec, ClusterDetectionCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects ClusterDetectionCheckSpec, got {type(spec).__name__}."
            )
        return cls(
            name=spec.name,
            severity=spec.severity,
            column=spec.columns[0],
        )

    def pre_check(
        self,
        context: QualityGateExecutionContext,  # Standardized runtime execution state
    ) -> None:
        """Stage 1: Validate structural prerequisites (column presence)."""
        df = (
            context.get_in_memory_dataframe()
            if hasattr(context, "get_in_memory_dataframe")
            else getattr(context, "df", None)
        )

        if df is None:
            raise ValueError("No valid DataFrame found in execution context.")

        if self.column not in df.columns:
            self.logger.warning(
                ClusterLogEvent.COLUMN_NOT_FOUND,
                extra={
                    ClusterLogField.COLUMN: self.column,
                },
            )
            # Raise ValueError so BaseCheck catches and maps to COLUMN_MISSING safely
            raise ValueError(
                f"Column '{self.column}' does not exist in the provided DataFrame."
            )

    def run_check(
        self,
        context: QualityGateExecutionContext,  # Standardized runtime execution state
    ) -> tuple[
        CheckStatus,
        ReasonCode | None,
        str,
        dict[str, Any],
    ]:
        """Stage 2: Execute core normalization cluster detection logic."""
        df = (
            context.get_in_memory_dataframe()
            if hasattr(context, "get_in_memory_dataframe")
            else getattr(context, "df", None)
        )

        self.logger.debug(
            ClusterLogEvent.EVALUATION_STARTED,
            extra={
                ClusterLogField.COLUMN: self.column,
            },
        )

        unique_values: list[str] = []
        skipped_oversized_values = 0

        if df is None or self.column not in df.columns:
            # This should not occur due to pre_check, but we safeguard against it
            raise ValueError(
                f"Column '{self.column}' is missing from the DataFrame during run_check."
            )

        # Filter and inspect unique non-null values, skipping oversized strings safely
        for value in df[self.column].dropna().unique():
            string_value = str(value).strip()

            if not string_value:
                continue

            if len(string_value) > self.MAX_VALUE_LENGTH:
                self.logger.warning(
                    ClusterLogEvent.VALUE_TOO_LONG,
                    extra={
                        ClusterLogField.COLUMN: self.column,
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
            if self.include_cluster_values:
                cluster["variants"] = sorted(variants)

            detected_clusters.append(cluster)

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
            "skipped_empty_keys": skipped_empty_keys,
            "skipped_oversized_values": skipped_oversized_values,
            "clusters": reported_clusters,
        }

        if not detected_clusters:
            self.logger.info(
                ClusterLogEvent.CLUSTERS_DETECTED,
                extra={
                    ClusterLogField.COLUMN: self.column,
                    ClusterLogField.CLUSTER_COUNT: 0,
                    ClusterLogField.UNIQUE_VALUES: len(unique_values),
                },
            )

            # Ensure EVALUATION_COMPLETED is logged on the passing return path using ClusterLogField
            self.logger.debug(
                ClusterLogEvent.EVALUATION_COMPLETED,
                extra={
                    ClusterLogField.COLUMN: self.column,
                    ClusterLogField.CLUSTER_COUNT: 0,
                },
            )

            return (
                CheckStatus.PASSED,
                None,
                f"No normalization clusters detected in column '{self.column}'.",
                base_metrics,
            )

        self.logger.info(
            ClusterLogEvent.CLUSTERS_DETECTED,
            extra={
                ClusterLogField.COLUMN: self.column,
                ClusterLogField.CLUSTER_COUNT: len(detected_clusters),
                ClusterLogField.UNIQUE_VALUES: len(unique_values),
            },
        )

        # Ensure EVALUATION_COMPLETED is logged on the failing return path using ClusterLogField
        self.logger.debug(
            ClusterLogEvent.EVALUATION_COMPLETED,
            extra={
                ClusterLogField.COLUMN: self.column,
                ClusterLogField.CLUSTER_COUNT: len(detected_clusters),
            },
        )

        return (
            CheckStatus.FAILED,
            ReasonCode.SPELLING_CLUSTERS_DETECTED,
            (
                f"Detected {len(detected_clusters)} normalization "
                f"cluster(s) in column '{self.column}', indicating "
                f"potential categorical standardization issues."
            ),
            base_metrics,
        )
