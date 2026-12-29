"""Detects categorical values across columns
that normalize to the same canonical key."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from collections.abc import Collection, Sequence
from difflib import SequenceMatcher
from typing import Any, Self

from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
)
from datapulse.core.check_telemetry import sanitize_text
from datapulse.core.check_validation import (
    normalize_column_selection,
    validate_non_negative_int,
)
from datapulse.core.common import CheckStatus, ColumnName, ReasonCode, Severity
from datapulse.core.events import ClusterLogField, NormalizationClusterEvent
from datapulse.core.sql_utils import (
    quote_char_for_dialect,
    quote_column,
    validate_sql_identifier,
)
from datapulse.spec.specifications import (
    DEFAULT_MAX_OFFENDING_VALUES,
    CheckSpec,
    ClusterDetectionCheckSpec,
)

CLUSTER_EXCLUDE_FIELDS: frozenset[str] = frozenset(
    {
        "uom",
        "unit_of_measure_for_recorded_value",
        "timepoint",
        "batch_number",
        "subbatch_number",
    }
)

DEFAULT_MIN_SIMILARITY_RATIO: float = 0.7


def _normalize_columns(columns: ColumnName | Sequence[ColumnName]) -> tuple[str, ...]:
    """Normalize and deduplicate configured target column names."""
    raw_cols = [columns] if isinstance(columns, str) else list(columns)

    if not raw_cols:
        raise CheckConfigurationError("At least one target column must be specified.")

    cleaned: list[str] = []

    for col in raw_cols:
        validate_sql_identifier(col)
        cleaned.append(col.strip())

    return tuple(dict.fromkeys(cleaned))


class NormalizationClusterCheck(BaseCheck):
    """Groups distinct column values that share a normalized representation."""

    MAX_VALUE_LENGTH: int = 10_000
    MAX_REPORTED_CLUSTERS: int = 20

    def __init__(
        self,
        columns: ColumnName | Sequence[ColumnName] | None = None,
        name: str = "cluster_detection",
        severity: Severity = Severity.CRITICAL,
        include_cluster_values: bool = True,
        max_offending_values: int = DEFAULT_MAX_OFFENDING_VALUES,
        min_similarity_ratio: float = DEFAULT_MIN_SIMILARITY_RATIO,
        max_distinct_threshold: int | None = None,
        exclude_columns: Sequence[ColumnName] = (),
    ) -> None:
        super().__init__(name=name, severity=severity)

        try:
            self.columns = None if columns is None else _normalize_columns(columns)
            self.exclude_columns = normalize_column_selection(exclude_columns)
        except CheckConfigurationError:
            self.logger.error(NormalizationClusterEvent.CONFIGURATION_INVALID.value)
            raise

        self.include_cluster_values = include_cluster_values
        self.max_offending_values = max_offending_values
        self.min_similarity_ratio = min_similarity_ratio
        self.max_distinct_threshold = max_distinct_threshold

        self._validate_configuration()

    def _normalize_key(self, value: str) -> str:
        """Produce a canonical comparison key for a categorical value."""
        return re.sub(r"[^a-zA-Z0-9]", "", value).lower()

    def _validate_configuration(self, quote_char: str = '"') -> None:
        """Validate column identifiers and check-specific configuration."""
        try:
            if self.columns is not None:
                self.columns = _normalize_columns(self.columns)
            self.exclude_columns = normalize_column_selection(self.exclude_columns)
        except CheckConfigurationError:
            self.logger.error(NormalizationClusterEvent.CONFIGURATION_INVALID.value)
            raise

        for col in self.columns or ():
            try:
                quote_column(col, strict_naming=False, quote_char=quote_char)
            except Exception:
                self.logger.error(
                    NormalizationClusterEvent.CONFIGURATION_INVALID.value,
                    extra={ClusterLogField.COLUMN.value: col},
                )
                raise

        if self.max_distinct_threshold is not None:
            try:
                validate_non_negative_int(
                    self.max_distinct_threshold,
                    field_name="max_distinct_threshold",
                )
                if self.max_distinct_threshold < 2:
                    raise ValueError(
                        "max_distinct_threshold must be an integer greater than 1."
                    )
            except (TypeError, ValueError) as exc:
                self.logger.error(NormalizationClusterEvent.CONFIGURATION_INVALID.value)
                raise CheckConfigurationError(str(exc)) from exc

        if (
            isinstance(self.max_offending_values, bool)
            or not isinstance(self.max_offending_values, int)
            or not (1 <= self.max_offending_values <= 100)
        ):
            self.logger.error(NormalizationClusterEvent.CONFIGURATION_INVALID.value)
            raise CheckConfigurationError(
                "max_offending_values must be an integer between 1 and 100."
            )

        if (
            isinstance(self.min_similarity_ratio, bool)
            or not isinstance(self.min_similarity_ratio, (int, float))
            or not (0.0 <= float(self.min_similarity_ratio) <= 1.0)
        ):
            self.logger.error(NormalizationClusterEvent.CONFIGURATION_INVALID.value)
            raise CheckConfigurationError(
                "min_similarity_ratio must be between 0.0 and 1.0."
            )

    @classmethod
    def from_spec(
        cls,
        spec: CheckSpec,
        **runtime_deps: Any,
    ) -> Self:
        """Construct a normalization cluster check from its declarative spec."""
        if not isinstance(spec, ClusterDetectionCheckSpec):
            raise TypeError(
                f"{cls.__name__} requires ClusterDetectionCheckSpec, got {type(spec).__name__}."
            )

        cls._validate_runtime_deps(runtime_deps, allowed_keys=frozenset())

        return cls(
            name=spec.name,
            severity=spec.severity,
            columns=spec.columns,
            exclude_columns=spec.exclude_columns,
            include_cluster_values=spec.include_cluster_values,
            max_offending_values=spec.max_offending_values,
            min_similarity_ratio=spec.min_similarity_ratio,
            max_distinct_threshold=spec.max_distinct_threshold,
        )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        """Validate the dataset relation and configured target columns."""
        quote_char = quote_char_for_dialect(context.dialect)
        self._validate_configuration(quote_char=quote_char)
        context.format_relation()

        available_columns = context.get_table_columns()
        self._log_missing_columns(available_columns)
        self._selected_columns(context, available_columns)

    def _selected_columns(
        self, context: QualityGateExecutionContext, available_columns: Collection[str]
    ) -> tuple[str, ...]:
        configured = (
            self.columns if self.columns is not None else sorted(available_columns)
        )
        excluded = CLUSTER_EXCLUDE_FIELDS | set(self.exclude_columns)
        selected = tuple(column for column in configured if column not in excluded)
        if not selected:
            raise CheckConfigurationError("No columns remain after exclusions.")
        context.require_columns(selected, available_columns=available_columns)
        return selected

    def _log_missing_columns(self, available_columns: Collection[str]) -> None:
        for column in self.columns or ():
            if (
                column not in available_columns
                and column not in CLUSTER_EXCLUDE_FIELDS
                and column not in self.exclude_columns
            ):
                self.logger.warning(
                    NormalizationClusterEvent.COLUMN_NOT_FOUND.value,
                    extra={ClusterLogField.COLUMN.value: column},
                )

    def _evaluate_column(
        self,
        context: QualityGateExecutionContext,
        column: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Inspect one column and return its detected
        clusters, offending values, and metrics."""
        relation_sql = context.format_relation()
        quote_char = quote_char_for_dialect(context.dialect)
        column_sql = quote_column(column, strict_naming=False, quote_char=quote_char)
        cast_type = "STRING" if context.dialect == "databricks" else "VARCHAR"

        query = (
            f"SELECT CAST({column_sql} AS {cast_type}) AS val, COUNT(*) AS cnt "
            f"FROM {relation_sql} "
            f"WHERE {column_sql} IS NOT NULL "
            f"AND TRIM(CAST({column_sql} AS {cast_type})) <> '' "
            f"GROUP BY CAST({column_sql} AS {cast_type})"
        )
        if self.max_distinct_threshold is not None:
            query += f" LIMIT {self.max_distinct_threshold + 1}"

        try:
            rows = context.con.execute(query).fetchall()
        except Exception as exc:
            self.logger.exception(
                "cluster_query_failed",
                extra={ClusterLogField.COLUMN.value: column},
            )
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
                    NormalizationClusterEvent.VALUE_TOO_LONG.value,
                    extra={
                        ClusterLogField.COLUMN.value: column,
                        ClusterLogField.ORIGINAL_LENGTH.value: len(string_value),
                    },
                )
                skipped_oversized_values += 1
                continue

            value_counts[string_value] = value_counts.get(string_value, 0) + raw_cnt

        if (
            self.max_distinct_threshold is not None
            and len(rows) > self.max_distinct_threshold
        ):
            raise CheckExecutionError(
                f"Column '{column}' distinct count exceeds "
                f"max_distinct_threshold ({self.max_distinct_threshold})."
            )

        normalized_values_by_key: dict[
            str,
            list[dict[str, Any]],
        ] = defaultdict(list)

        skipped_empty_keys = 0

        for value, count in value_counts.items():
            normalized_key = self._normalize_key(value)

            if not normalized_key:
                skipped_empty_keys += 1
                continue

            normalized_values_by_key[normalized_key].append(
                {"value": value, "count": count}
            )

        detected_clusters: list[dict[str, Any]] = []
        all_offending_values: list[dict[str, Any]] = []

        for normalized_key in sorted(normalized_values_by_key):
            group = normalized_values_by_key[normalized_key]

            if len(group) < 2:
                continue
            if any(
                SequenceMatcher(
                    None,
                    str(group[left]["value"]).lower(),
                    str(group[right]["value"]).lower(),
                ).ratio()
                < self.min_similarity_ratio
                for left in range(len(group))
                for right in range(left + 1, len(group))
            ):
                continue

            # Select canonical variant by highest
            # row count, tie-breaking deterministically.
            ordered_group = sorted(
                group,
                key=lambda item: (-int(item["count"]), str(item["value"])),
            )
            canonical_item = ordered_group[0]
            canonical_value = str(canonical_item["value"])
            non_canonical_items = ordered_group[1:]

            variants = [str(item["value"]) for item in ordered_group]
            safe_canonical = sanitize_text(canonical_value, max_len=256)

            for item in non_canonical_items:
                raw_member = str(item["value"])
                similarity = round(
                    SequenceMatcher(
                        None,
                        raw_member.casefold(),
                        canonical_value.casefold(),
                    ).ratio(),
                    3,
                )
                all_offending_values.append(
                    {
                        "value_a": sanitize_text(raw_member, max_len=256),
                        "value_b": safe_canonical,
                        "count": int(item["count"]),
                        "similarity": similarity,
                        "is_outlier": similarity < self.min_similarity_ratio,
                        "normalized_key": sanitize_text(normalized_key, max_len=256),
                    }
                )

            cluster: dict[str, Any] = {
                "column": column,
                "normalized_key": sanitize_text(
                    normalized_key,
                    max_len=256,
                ),
                "canonical_value": safe_canonical,
                "variant_count": len(group),
                "total_rows": sum(item["count"] for item in group),
            }

            if self.include_cluster_values:
                cluster["variants"] = sorted(
                    sanitize_text(value, max_len=256) for value in variants
                )

            detected_clusters.append(cluster)

        total_variants = sum(cluster["variant_count"] for cluster in detected_clusters)
        reported = detected_clusters[: self.MAX_REPORTED_CLUSTERS]
        truncated = len(detected_clusters) > self.MAX_REPORTED_CLUSTERS

        bounded_offending = all_offending_values[: self.max_offending_values]
        total_found = len(all_offending_values)

        column_metrics: dict[str, Any] = {
            "unique_values_inspected": len(value_counts),
            "cluster_count": len(detected_clusters),
            "total_variants_in_clusters": total_variants,
            "reported_cluster_count": len(reported),
            "truncated_cluster_report": truncated,
            "skipped_empty_keys": skipped_empty_keys,
            "skipped_oversized_values": skipped_oversized_values,
            "offending_values": bounded_offending,
            "total_found": total_found,
            "truncated": total_found > len(bounded_offending),
            "clusters": reported,
        }

        return detected_clusters, column_metrics

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Execute normalization cluster detection across configured columns."""
        start_time = time.perf_counter()
        quote_char = quote_char_for_dialect(context.dialect)
        self._validate_configuration(quote_char=quote_char)

        all_clusters: list[dict[str, Any]] = []
        per_column_metrics: dict[str, dict[str, Any]] = {}

        total_unique_inspected = 0
        total_variants = 0
        total_skipped_empty = 0
        total_skipped_oversized = 0

        available_columns = context.get_table_columns()
        self._log_missing_columns(available_columns)
        columns_to_check = self._selected_columns(context, available_columns)
        columns_label = ",".join(columns_to_check)

        self.logger.debug(
            NormalizationClusterEvent.EVALUATION_STARTED.value,
            extra={ClusterLogField.COLUMN.value: columns_label},
        )

        for column in columns_to_check:
            column_clusters, column_metrics = self._evaluate_column(
                context,
                column,
            )

            per_column_metrics[column] = column_metrics
            all_clusters.extend(column_clusters)

            total_unique_inspected += column_metrics["unique_values_inspected"]
            total_variants += column_metrics["total_variants_in_clusters"]
            total_skipped_empty += column_metrics["skipped_empty_keys"]
            total_skipped_oversized += column_metrics["skipped_oversized_values"]

        reported_clusters = all_clusters[: self.MAX_REPORTED_CLUSTERS]
        truncated = len(all_clusters) > self.MAX_REPORTED_CLUSTERS

        metrics: dict[str, Any] = {
            "columns_evaluated": list(columns_to_check),
            "columns_skipped": {
                column: (
                    "excluded_by_check_policy"
                    if column in CLUSTER_EXCLUDE_FIELDS
                    or column in self.exclude_columns
                    else "column_not_found"
                )
                for column in self.columns or ()
                if column not in columns_to_check
            },
            "unique_values_inspected": total_unique_inspected,
            "cluster_count": len(all_clusters),
            "total_variants_in_clusters": total_variants,
            "reported_cluster_count": len(reported_clusters),
            "truncated_cluster_report": truncated,
            "skipped_empty_keys": total_skipped_empty,
            "skipped_oversized_values": total_skipped_oversized,
            "max_offending_values_per_column": self.max_offending_values,
            "per_column": per_column_metrics,
            "clusters": reported_clusters,
        }

        cluster_count = len(all_clusters)
        duration_ms = round(
            (time.perf_counter() - start_time) * 1000,
            3,
        )

        if cluster_count > 0:
            self.logger.info(
                NormalizationClusterEvent.CLUSTERS_DETECTED.value,
                extra={
                    ClusterLogField.COLUMN.value: columns_label,
                    ClusterLogField.CLUSTER_COUNT.value: cluster_count,
                    ClusterLogField.UNIQUE_VALUES.value: total_unique_inspected,
                },
            )

        self.logger.debug(
            NormalizationClusterEvent.EVALUATION_COMPLETED.value,
            extra={
                ClusterLogField.COLUMN.value: columns_label,
                ClusterLogField.CLUSTER_COUNT.value: cluster_count,
                ClusterLogField.DURATION_MS.value: duration_ms,
                ClusterLogField.SKIPPED_EMPTY_KEYS.value: total_skipped_empty,
                ClusterLogField.SKIPPED_OVERSIZED_VALUES.value: (
                    total_skipped_oversized
                ),
            },
        )

        if not all_clusters:
            return (
                CheckStatus.PASSED,
                None,
                f"No normalization clusters detected across columns {list(columns_to_check)}.",
                metrics,
            )

        return (
            CheckStatus.FAILED,
            ReasonCode.SPELLING_CLUSTERS_DETECTED,
            (
                f"Detected {cluster_count} normalization cluster(s) across "
                f"columns {list(columns_to_check)}."
            ),
            metrics,
        )
