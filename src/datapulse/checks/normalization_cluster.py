"""Identifies categorical values across target columns that normalize to the same
standardized representation after applying formatting normalization rules.

Provides a concrete validation check implementation conforming to the canonical
BaseCheck lifecycle contract (from_spec -> pre_check -> run_check -> post_check).
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Any, Self

from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.check_validation import validate_non_negative_int
from datapulse.core.common import (
    CheckStatus,
    ReasonCode,
    Severity,
)
from datapulse.core.events import (
    ClusterLogField,
    NormalizationClusterEvent,
)
from datapulse.core.sql_utils import quote_column, quote_relation
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import CheckSpec, ClusterDetectionCheckSpec

CLUSTER_EXCLUDE_FIELDS: frozenset[str] = frozenset(
    {"uom", "timepoint", "batch_number", "subbatch_number"}
)
DEFAULT_MIN_SIMILARITY_RATIO: float = 0.7


def _normalize_columns(columns: str | Sequence[str]) -> tuple[str, ...]:
    """Normalize a single column name or sequence of column names into a tuple."""
    if isinstance(columns, str):
        raw_cols = [columns]
    else:
        raw_cols = list(columns)

    if not raw_cols:
        raise CheckConfigurationError("At least one target column must be specified.")

    cleaned: list[str] = []
    for col in raw_cols:
        if not isinstance(col, str) or not col.strip():
            raise CheckConfigurationError("Target column names cannot be empty.")
        cleaned.append(col.strip())

    return tuple(dict.fromkeys(cleaned))


class NormalizationClusterCheck(BaseCheck):
    """Detects inconsistent formatting in categorical columns by grouping distinct
    values that normalize to the same canonical key across target columns.
    """

    MAX_VALUE_LENGTH: int = 10_000
    MAX_REPORTED_CLUSTERS: int = 20

    def __init__(
        self,
        columns: str | Sequence[str],
        name: str = "cluster_detection",
        severity: Severity = Severity.CRITICAL,
        include_cluster_values: bool = False,
        min_similarity_ratio: float = DEFAULT_MIN_SIMILARITY_RATIO,
        max_distinct_threshold: int = 2000,
    ) -> None:
        super().__init__(name=name, severity=severity)
        self.columns: tuple[str, ...] = _normalize_columns(columns)
        self.include_cluster_values = include_cluster_values
        self.min_similarity_ratio = min_similarity_ratio
        self.max_distinct_threshold = max_distinct_threshold

    def _normalize_key(self, value: str) -> str:
        """Produce a canonical grouping key via NFKC, punctuation-to-space, and casefold."""
        normalized = unicodedata.normalize("NFKC", value)
        normalized = re.sub(r"[\W_]+", " ", normalized)
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized.casefold().strip()

    def _has_low_variant_similarity(self, variants: list[str]) -> bool:
        """Return True if any variant pair falls below the similarity ratio threshold."""
        for i, variant in enumerate(variants):
            left = variant.lower()
            for right_variant in variants[i + 1 :]:
                right = right_variant.lower()
                if (
                    SequenceMatcher(None, left, right).ratio()
                    < self.min_similarity_ratio
                ):
                    return True
        return False

    def _validate_configuration(self) -> None:
        """Validate check parameters and threshold bounds."""
        normalized = _normalize_columns(self.columns)
        self.columns = normalized
        for col in self.columns:
            quote_column(col)

        try:
            validate_non_negative_int(
                self.max_distinct_threshold,
                field_name="max_distinct_threshold",
            )
        except ValueError as exc:
            raise CheckConfigurationError(str(exc)) from exc

        if self.max_distinct_threshold < 2:
            raise CheckConfigurationError(
                "max_distinct_threshold must be an integer greater than 1."
            )

        if (
            isinstance(self.min_similarity_ratio, bool)
            or not isinstance(self.min_similarity_ratio, (int, float))
            or not (0.0 <= float(self.min_similarity_ratio) <= 1.0)
        ):
            raise CheckConfigurationError(
                "min_similarity_ratio must be between 0.0 and 1.0."
            )

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        """Bind a strongly typed ClusterDetectionCheckSpec into a check instance."""
        if not isinstance(spec, ClusterDetectionCheckSpec):
            raise TypeError(
                f"{cls.__name__} requires ClusterDetectionCheckSpec, "
                f"got {type(spec).__name__}."
            )
        cls._validate_runtime_deps(runtime_deps)

        return cls(
            name=spec.name,
            severity=spec.severity,
            columns=spec.columns,
            include_cluster_values=spec.include_cluster_values,
            min_similarity_ratio=spec.min_similarity_ratio,
            max_distinct_threshold=spec.max_distinct_threshold,
        )

    def pre_check(
        self,
        context: QualityGateExecutionContext,
    ) -> None:
        """Stage 1: Validate check configuration and verify all target columns exist."""
        self._validate_configuration()
        quote_relation(context.view_name)

        available_columns = context.get_table_columns()
        missing = [col for col in self.columns if col not in available_columns]
        if missing:
            for col in missing:
                self.logger.warning(
                    NormalizationClusterEvent.COLUMN_NOT_FOUND,
                    extra={ClusterLogField.COLUMN: col},
                )
            raise CheckValidationError(
                f"{ReasonCode.COLUMN_MISSING}: Target column(s) missing from "
                f"dataset view '{context.view_name}': {missing}"
            )

    def _evaluate_column(
        self,
        context: QualityGateExecutionContext,
        column: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Evaluate string-normalization clusters for a single column via SQL."""
        relation_sql = quote_relation(context.view_name)
        column_sql = quote_column(column)
        query = (
            f"SELECT CAST({column_sql} AS VARCHAR) AS val, COUNT(*) AS cnt "
            f"FROM {relation_sql} "
            f"WHERE {column_sql} IS NOT NULL "
            f"AND TRIM(CAST({column_sql} AS VARCHAR)) <> '' "
            f"GROUP BY CAST({column_sql} AS VARCHAR)"
        )

        try:
            rows = context.con.execute(query).fetchall()
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to execute cluster query for column '{column}'."
            ) from exc

        value_counts: dict[str, int] = {}
        skipped_oversized_values = 0

        for row in rows:
            if not row or len(row) < 2 or row[0] is None or row[1] is None:
                continue
            raw_val, raw_cnt = row[0], row[1]
            if isinstance(raw_cnt, bool) or not isinstance(raw_cnt, int):
                raise CheckExecutionError(
                    f"Cluster count query returned invalid count for column '{column}'."
                )
            string_value = str(raw_val).strip()
            if not string_value:
                continue

            if len(string_value) > self.MAX_VALUE_LENGTH:
                self.logger.warning(
                    NormalizationClusterEvent.VALUE_TOO_LONG,
                    extra={
                        ClusterLogField.COLUMN: column,
                        ClusterLogField.ORIGINAL_LENGTH: len(string_value),
                    },
                )
                skipped_oversized_values += 1
                continue

            value_counts[string_value] = value_counts.get(string_value, 0) + raw_cnt

        if len(value_counts) > self.max_distinct_threshold:
            raise CheckExecutionError(
                f"Column '{column}' distinct count ({len(value_counts)}) exceeds "
                f"max_distinct_threshold ({self.max_distinct_threshold})."
            )

        normalized_values_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
        skipped_empty_keys = 0

        for val, cnt in value_counts.items():
            norm_key = self._normalize_key(val)
            if not norm_key:
                skipped_empty_keys += 1
                continue
            normalized_values_by_key[norm_key].append({"value": val, "count": cnt})

        detected_clusters: list[dict[str, Any]] = []
        for norm_key in sorted(normalized_values_by_key):
            group = normalized_values_by_key[norm_key]
            if len(group) < 2:
                continue
            variants = [item["value"] for item in group]
            if self._has_low_variant_similarity(variants):
                continue

            cluster: dict[str, Any] = {
                "column": column,
                "normalized_key": norm_key,
                "variant_count": len(group),
                "total_rows": sum(item["count"] for item in group),
            }
            if self.include_cluster_values:
                cluster["variants"] = sorted(variants)
            detected_clusters.append(cluster)

        total_variants = sum(c["variant_count"] for c in detected_clusters)
        reported = detected_clusters[: self.MAX_REPORTED_CLUSTERS]
        truncated = len(detected_clusters) > self.MAX_REPORTED_CLUSTERS

        col_metrics: dict[str, Any] = {
            "unique_values_inspected": len(value_counts),
            "cluster_count": len(detected_clusters),
            "total_variants_in_clusters": total_variants,
            "reported_cluster_count": len(reported),
            "truncated_cluster_report": truncated,
            "skipped_empty_keys": skipped_empty_keys,
            "skipped_oversized_values": skipped_oversized_values,
            "clusters": reported,
        }
        return detected_clusters, col_metrics

    def run_check(
        self, context: QualityGateExecutionContext
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Stage 2: Evaluate normalization clusters across all configured columns."""
        self._validate_configuration()

        self.logger.debug(
            NormalizationClusterEvent.EVALUATION_STARTED,
            extra={ClusterLogField.COLUMN: ",".join(self.columns)},
        )

        all_clusters: list[dict[str, Any]] = []
        per_column_metrics: dict[str, dict[str, Any]] = {}
        total_unique_inspected = 0
        total_variants = 0
        total_skipped_empty = 0
        total_skipped_oversized = 0

        for col in self.columns:
            if col in CLUSTER_EXCLUDE_FIELDS:
                self.logger.info(
                    "Skipping excluded column '%s' per domain policy.",
                    col,
                    extra={ClusterLogField.COLUMN: col},
                )
                continue

            col_clusters, col_metrics = self._evaluate_column(context, col)
            per_column_metrics[col] = col_metrics
            all_clusters.extend(col_clusters)
            total_unique_inspected += col_metrics["unique_values_inspected"]
            total_variants += col_metrics["total_variants_in_clusters"]
            total_skipped_empty += col_metrics["skipped_empty_keys"]
            total_skipped_oversized += col_metrics["skipped_oversized_values"]

        reported_clusters = all_clusters[: self.MAX_REPORTED_CLUSTERS]
        truncated = len(all_clusters) > self.MAX_REPORTED_CLUSTERS

        metrics: dict[str, Any] = {
            "columns_evaluated": list(self.columns),
            "unique_values_inspected": total_unique_inspected,
            "cluster_count": len(all_clusters),
            "total_variants_in_clusters": total_variants,
            "reported_cluster_count": len(reported_clusters),
            "truncated_cluster_report": truncated,
            "skipped_empty_keys": total_skipped_empty,
            "skipped_oversized_values": total_skipped_oversized,
            "per_column": per_column_metrics,
            "clusters": reported_clusters,
        }

        cluster_count = len(all_clusters)
        self.logger.info(
            NormalizationClusterEvent.CLUSTERS_DETECTED,
            extra={
                ClusterLogField.COLUMN: ",".join(self.columns),
                ClusterLogField.CLUSTER_COUNT: cluster_count,
                ClusterLogField.UNIQUE_VALUES: total_unique_inspected,
            },
        )
        self.logger.debug(
            NormalizationClusterEvent.EVALUATION_COMPLETED,
            extra={
                ClusterLogField.COLUMN: ",".join(self.columns),
                ClusterLogField.CLUSTER_COUNT: cluster_count,
            },
        )

        if not all_clusters:
            return (
                CheckStatus.PASSED,
                None,
                f"No normalization clusters detected across columns {list(self.columns)}.",
                metrics,
            )

        return (
            CheckStatus.FAILED,
            ReasonCode.SPELLING_CLUSTERS_DETECTED,
            (
                f"Detected {cluster_count} normalization cluster(s) across "
                f"columns {list(self.columns)}."
            ),
            metrics,
        )
