"""
Evaluates runtime numeric column characteristics against a persisted schema
baseline using aggregate statistics computed in DuckDB, aligned with BaseCheck.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Self

from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.core.schema_baseline import SchemaBaseline
from datapulse.core.sql_utils import quote_column, quote_relation
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import CheckSpec, DriftCheckSpec

logger = logging.getLogger(__name__)

class NumericBaselineDriftCheck(BaseCheck):
    """Responsibilities:
    - Stage 1 (pre_check): Validate threshold bounds, column presence, and schema baseline availability.
    - Stage 2 (run_check): Compute runtime aggregation mean stats and evaluate against baseline for drift detection.
    - Stage 3 (post_check): Format drift evaluation metrics and enrich standardized quality-gate results with event data.
    """

    def __init__(
        self,
        name: str = "numerical_drift_check",
        severity: Severity = Severity.CRITICAL,
        columns: Sequence[str] | None = None,
        schema_baseline: SchemaBaseline | None = None,
        threshold: float = 0.15,
    ) -> None:
        super().__init__(name=name, severity=severity)
        self.columns = list(columns) if columns else []
        self.schema_baseline = schema_baseline
        self.threshold = threshold

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        if not isinstance(spec, DriftCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects DriftCheckSpec, got {type(spec).__name__}."
            )
        cls._validate_runtime_deps(
            runtime_deps,
            allowed_keys=frozenset({"schema_baseline"}),
        )
        baseline = runtime_deps.get("schema_baseline")
        if baseline is None:
            raise ValueError(f"{cls.__name__} requires 'schema_baseline' in runtime_deps.")
        return cls(
            name=spec.name,
            severity=spec.severity,
            columns=spec.columns,
            schema_baseline=baseline,
            threshold=spec.threshold,
        )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        """Stage 1: Validate structural prerequisites and schema baseline availability."""
        if self.threshold < 0:
            raise ValueError("threshold must be greater than or equal to zero")
        if not self.columns:
            raise ValueError(
                "At least one column must be supplied for drift evaluation."
            )
        if self.schema_baseline is None:
            raise ValueError("schema_baseline must be provided for drift evaluation.")

        existing_columns = context.get_table_columns()

        for col in self.columns:
            quote_column(col)
            if col not in existing_columns:
                raise CheckConfigurationError(
                    f"Column '{col}' does not exist in dataset view '{context.view_name}'."
                )

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Stage 2: Compute runtime aggregate statistics and evaluate drift metrics."""
        quoted_relation = quote_relation(context.view_name)
        baseline = self.schema_baseline
        if baseline is None:
            raise CheckConfigurationError(
                "schema_baseline must be provided for drift evaluation."
            )

        baseline_stats_by_col = {col.name: col.stats for col in baseline.columns}
        drifted_columns: dict[str, dict[str, Any]] = {}
        columns_without_baseline: list[str] = []
        evaluated_columns: list[str] = []

        for column_name in self.columns:
            quoted_col = quote_column(column_name)
            col_stats = baseline_stats_by_col.get(column_name, {})

            if "mean" not in col_stats:
                columns_without_baseline.append(column_name)
                continue

            mean_query = f"""
                SELECT AVG({quoted_col}) AS observed_mean
                FROM {quoted_relation}
                WHERE {quoted_col} IS NOT NULL
            """

            mean_result = context.duckdb_connection.execute(mean_query).fetchone()
            observed_mean = (
                float(mean_result[0])
                if mean_result and mean_result[0] is not None
                else 0.0
            )

            baseline_mean = float(col_stats["mean"])
            relative_drift = (
                abs(observed_mean - baseline_mean) / abs(baseline_mean)
                if baseline_mean != 0
                else abs(observed_mean)
            )

            evaluated_columns.append(quoted_col)

            if relative_drift > self.threshold:
                drifted_columns[quoted_col] = {
                    "expected_mean": round(baseline_mean, 4),
                    "observed_mean": round(observed_mean, 4),
                    "relative_drift": round(relative_drift, 4),
                    "threshold": self.threshold,
                }

        metrics: dict[str, Any] = {
            "baseline_version": baseline.version,
            "evaluated_columns": evaluated_columns,
            "evaluated_column_count": len(evaluated_columns),
            "drifted_columns": drifted_columns,
            "drifted_column_count": len(drifted_columns),
            "columns_without_baseline": columns_without_baseline,
            "skipped_column_count": len(columns_without_baseline),
        }

        if not drifted_columns:
            return (
                CheckStatus.PASSED,
                None,
                f"Numeric drift remained within threshold ({self.threshold}) across {len(evaluated_columns)} evaluated column(s).",
                metrics,
            )

        return (
            CheckStatus.FAILED,
            ReasonCode.DRIFT_EXCEEDED,
            f"Detected statistical drift in {len(drifted_columns)} of {len(evaluated_columns)} evaluated column(s).",
            metrics,
        )
