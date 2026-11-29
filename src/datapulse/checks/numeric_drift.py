"""
Evaluates runtime numeric column characteristics against a persisted schema
baseline using aggregate statistics computed in DuckDB.

The check distinguishes unavailable baseline statistics from explicitly
recorded NULL means, detects transitions between numeric and NULL states,
and evaluates relative drift for nonzero numeric baselines.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Self

from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import CheckConfigurationError, CheckValidationError
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.core.schema_baseline import SchemaBaseline
from datapulse.core.sql_utils import quote_column, quote_relation
from datapulse.execution.runtime_execution_context import (
    QualityGateExecutionContext,
)
from datapulse.spec.specifications import CheckSpec, DriftCheckSpec


class NumericBaselineDriftCheck(BaseCheck):
    """
    Evaluates runtime numeric column means against persisted baseline means.

    Evaluation policy:
    - Nonzero numeric baselines use relative drift.
    - Exact zero baselines use explicit zero-transition detection.
    - Matching NULL states do not constitute drift.
    - NULL-to-numeric and numeric-to-NULL transitions constitute drift.
    - Missing baseline statistics are skipped and reported.
    - Empty runtime datasets produce execution errors.
    - Configurations with no evaluable baseline columns produce errors.
    - Partial NULL observations are evaluated using available numeric values.

    Relative drift is undefined for zero-baseline and NULL-state comparisons
    and is represented by None in the returned metrics.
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
        """Instantiate the check from its specification and runtime dependencies."""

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
            raise ValueError(
                f"{cls.__name__} requires 'schema_baseline' in runtime_deps."
            )

        return cls(
            name=spec.name,
            severity=spec.severity,
            columns=spec.columns,
            schema_baseline=baseline,
            threshold=spec.threshold,
        )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        """
        Stage 1: Validate configuration, required columns, and baseline.
        """

        if not isinstance(self.threshold, (int, float)):
            raise ValueError("threshold must be numeric.")

        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError(
                "threshold must be a finite value greater than or equal to zero."
            )

        if not self.columns:
            raise ValueError(
                "At least one column must be supplied for drift evaluation."
            )

        if self.schema_baseline is None:
            raise ValueError("schema_baseline must be provided for drift evaluation.")

        existing_columns = context.get_table_columns()

        for column_name in self.columns:
            quote_column(column_name)

            if column_name not in existing_columns:
                raise CheckValidationError(
                    f"Column '{column_name}' does not exist in dataset "
                    f"view '{context.view_name}'."
                )

    @staticmethod
    def _calculate_drift(
        baseline_mean: float | None,
        observed_mean: float | None,
        threshold: float,
    ) -> tuple[float | None, bool, str | None]:
        """
        Evaluate numeric drift and NULL-state transitions.

        Returns:
            relative_drift:
                Calculated relative drift or None when undefined.

            is_drifted:
                Whether the observed state exceeds the drift policy.

            drift_reason:
                Explanation of the detected drift, if applicable.
        """

        # Both baseline and runtime explicitly contain no numeric values.
        if baseline_mean is None and observed_mean is None:
            return None, False, None

        # One side contains numeric data and the other does not.
        if baseline_mean is None or observed_mean is None:
            return None, True, "null_state_transition"

        # Relative drift is undefined for a zero baseline.
        if baseline_mean == 0.0:
            is_drifted = observed_mean != 0.0

            return (
                None,
                is_drifted,
                "zero_baseline_transition" if is_drifted else None,
            )

        # Standard relative drift calculation.
        relative_drift = abs(observed_mean - baseline_mean) / abs(baseline_mean)

        is_drifted = relative_drift > threshold

        return (
            relative_drift,
            is_drifted,
            "relative_threshold_exceeded" if is_drifted else None,
        )

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """
        Stage 2: Calculate runtime means and evaluate baseline drift.

        Raises:
            CheckConfigurationError:
                When the schema baseline is unavailable.

            ValueError:
                When the runtime dataset is empty, no columns have usable
                baseline statistics, or numeric statistics are invalid.
        """

        baseline = self.schema_baseline

        if baseline is None:
            raise CheckConfigurationError(
                "schema_baseline must be provided for drift evaluation."
            )

        quoted_relation = quote_relation(context.view_name)

        # Validate that the runtime dataset contains rows before evaluating
        # baseline availability. This prevents empty datasets from passing
        # when every configured column is skipped.
        total_row_count_result = context.duckdb_connection.execute(
            f"SELECT COUNT(*) FROM {quoted_relation}"
        ).fetchone()

        if total_row_count_result is None:
            raise ValueError("Unable to retrieve runtime dataset row count.")

        total_row_count = total_row_count_result[0]

        if total_row_count == 0:
            raise ValueError(
                "Runtime dataset contains no rows. Numeric drift cannot be evaluated."
            )

        baseline_stats_by_col = {col.name: col.stats for col in baseline.columns}

        drifted_columns: dict[str, dict[str, Any]] = {}
        evaluated_columns: dict[str, dict[str, Any]] = {}
        columns_without_baseline: list[str] = []

        for column_name in self.columns:
            quoted_col = quote_column(column_name)
            col_stats = baseline_stats_by_col.get(column_name, {})

            # Missing mean key means baseline statistics are unavailable.
            # An explicit "mean": None is a known NULL baseline state.
            if "mean" not in col_stats:
                columns_without_baseline.append(column_name)
                continue

            raw_baseline_mean = col_stats["mean"]

            if raw_baseline_mean is None:
                baseline_mean = None
            else:
                try:
                    baseline_mean = float(raw_baseline_mean)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid baseline mean for column '{column_name}'."
                    ) from exc

                if not math.isfinite(baseline_mean):
                    raise ValueError(
                        f"Baseline mean for column '{column_name}' must be finite."
                    )

            mean_query = f"""
                SELECT
                    AVG({quoted_col}) AS observed_mean,
                    COUNT({quoted_col}) AS observation_count
                FROM {quoted_relation}
            """

            mean_result = context.duckdb_connection.execute(mean_query).fetchone()

            if mean_result is None:
                raise ValueError(
                    f"Unable to retrieve runtime statistics for column '{column_name}'."
                )

            raw_observed_mean, observation_count = mean_result

            # COUNT(column) excludes NULL values.
            # A zero count therefore represents an all-NULL column.
            if observation_count == 0:
                observed_mean = None
            else:
                if raw_observed_mean is None:
                    raise ValueError(
                        f"Unable to calculate observed mean for column '{column_name}'."
                    )

                observed_mean = float(raw_observed_mean)

                if not math.isfinite(observed_mean):
                    raise ValueError(
                        f"Observed mean for column '{column_name}' must be finite."
                    )

            relative_drift, is_drifted, drift_reason = self._calculate_drift(
                baseline_mean=baseline_mean,
                observed_mean=observed_mean,
                threshold=self.threshold,
            )

            column_metrics: dict[str, Any] = {
                "expected_mean": baseline_mean,
                "observed_mean": observed_mean,
                "relative_drift": relative_drift,
                "is_drifted": is_drifted,
                "drift_reason": drift_reason,
                "threshold": self.threshold,
                "observation_count": observation_count,
                "total_row_count": total_row_count,
            }

            evaluated_columns[column_name] = column_metrics

            if is_drifted:
                drifted_columns[column_name] = column_metrics

        # A check cannot legitimately pass when no configured column
        # could be evaluated against the baseline.
        if not evaluated_columns:
            raise ValueError(
                "No configured columns have available baseline mean "
                "statistics. Numeric drift cannot be evaluated."
            )

        metrics: dict[str, Any] = {
            "baseline_version": baseline.version,
            "evaluated_columns": list(evaluated_columns),
            "evaluated_column_count": len(evaluated_columns),
            "evaluated_column_metrics": evaluated_columns,
            "drifted_columns": drifted_columns,
            "drifted_column_count": len(drifted_columns),
            "columns_without_baseline": columns_without_baseline,
            "skipped_column_count": len(columns_without_baseline),
            "total_row_count": total_row_count,
        }

        if not drifted_columns:
            return (
                CheckStatus.PASSED,
                None,
                (
                    f"Numeric drift remained within threshold "
                    f"({self.threshold}) across "
                    f"{len(evaluated_columns)} evaluated column(s)."
                ),
                metrics,
            )

        return (
            CheckStatus.FAILED,
            ReasonCode.DRIFT_EXCEEDED,
            (
                f"Detected statistical drift in {len(drifted_columns)} "
                f"of {len(evaluated_columns)} evaluated column(s)."
            ),
            metrics,
        )
