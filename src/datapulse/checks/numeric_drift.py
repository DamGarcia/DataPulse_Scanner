"""Evaluates runtime numeric column means against a persisted schema baseline."""

from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal
from typing import Any, Self

from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
)
from datapulse.core.common import CheckStatus, ColumnName, ReasonCode, Severity
from datapulse.core.schema_baseline import SchemaBaseline
from datapulse.core.sql_utils import (
    quote_char_for_dialect,
    quote_column,
    validate_sql_identifier,
)
from datapulse.spec.specifications import CheckSpec, DriftCheckSpec


class NumericBaselineDriftCheck(BaseCheck):
    """Evaluates numeric column drift against
    baseline stats across pre_check and run_check."""

    def __init__(
        self,
        name: str = "numerical_drift_check",
        severity: Severity = Severity.CRITICAL,
        columns: Sequence[ColumnName] | None = None,
        schema_baseline: SchemaBaseline | None = None,
        threshold: float = 0.15,
    ) -> None:
        super().__init__(name=name, severity=severity)
        validated_columns: list[str] = []
        if columns:
            for col in columns:
                validate_sql_identifier(col)
                validated_columns.append(col.strip())
        self.columns: list[str] = validated_columns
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

    @staticmethod
    def _usable_baseline_mean(raw_mean: Any) -> float | None:
        """Return the baseline mean as a float, or None if it is not a usable number."""
        # bool is an int subclass, so it must be excluded explicitly.
        if (
            raw_mean is None
            or isinstance(raw_mean, bool)
            or not isinstance(raw_mean, (int, float))
            or not math.isfinite(float(raw_mean))
        ):
            return None
        return float(raw_mean)

    def _require_baseline_means(self, baseline: SchemaBaseline) -> dict[str, float]:
        """Map each configured column to its usable baseline mean.

        Columns without a usable mean are omitted (run_check reports them as skipped).
        Raises CheckConfigurationError when no configured column has one, because the
        check could then never evaluate anything. Pure and stateless, so pre_check and
        run_check can both call it without sharing mutable state on the instance.
        """
        stats_by_col = {col.name: col.stats for col in baseline.columns}
        means: dict[str, float] = {}
        for column_name in self.columns:
            mean = self._usable_baseline_mean(
                stats_by_col.get(column_name, {}).get("mean")
            )
            if mean is not None:
                means[column_name] = mean
        if not means:
            raise CheckConfigurationError(
                "No configured columns have available baseline mean "
                "statistics. Numeric drift cannot be evaluated."
            )
        return means

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, (int, float))
            or not math.isfinite(float(self.threshold))
            or float(self.threshold) < 0.0
        ):
            raise CheckConfigurationError(
                "threshold must be a finite number greater than or equal to zero."
            )
        if not self.columns:
            raise CheckConfigurationError(
                "At least one column must be supplied for drift evaluation."
            )
        if self.schema_baseline is None:
            raise CheckConfigurationError(
                "schema_baseline must be provided for drift evaluation."
            )

        context.format_relation()
        quote_char = quote_char_for_dialect(context.dialect)
        for column_name in self.columns:
            validate_sql_identifier(column_name)
            quote_column(column_name, quote_char=quote_char)
        context.require_columns(self.columns)

        # After the dataset-structure checks so a missing column still surfaces as
        # COLUMN_MISSING rather than being masked by a baseline problem.
        self._require_baseline_means(self.schema_baseline)

    @staticmethod
    def _calculate_drift(
        baseline_mean: float | None,
        observed_mean: float | None,
        threshold: float,
    ) -> tuple[float | None, bool, str | None]:
        """Compute (relative_drift, is_drifted, drift_reason) for numeric means."""
        if baseline_mean is None and observed_mean is None:
            return None, False, None
        if baseline_mean is None or observed_mean is None:
            return None, True, "null_state_transition"
        if baseline_mean == 0.0:
            is_drifted = observed_mean != 0.0
            return (
                None,
                is_drifted,
                "zero_baseline_transition" if is_drifted else None,
            )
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
        baseline = self.schema_baseline
        if baseline is None:
            raise CheckConfigurationError(
                "schema_baseline must be provided for drift evaluation."
            )

        baseline_means = self._require_baseline_means(baseline)

        quoted_relation = context.format_relation()
        quote_char = quote_char_for_dialect(context.dialect)

        try:
            total_row_count_result = context.con.execute(
                f"SELECT COUNT(*) FROM {quoted_relation}"
            ).fetchone()
        except CheckExecutionError:
            raise
        except Exception as exc:
            raise CheckExecutionError(
                "Unable to retrieve runtime dataset row count."
            ) from exc

        if (
            total_row_count_result is None
            or not total_row_count_result
            or isinstance(total_row_count_result[0], bool)
            or not isinstance(total_row_count_result[0], int)
        ):
            raise CheckExecutionError("Unable to retrieve runtime dataset row count.")

        total_row_count = total_row_count_result[0]
        if total_row_count == 0:
            raise CheckExecutionError(
                "Runtime dataset contains no rows. Numeric drift cannot be evaluated."
            )

        drifted_columns: dict[str, dict[str, Any]] = {}
        evaluated_columns: dict[str, dict[str, Any]] = {}
        columns_without_baseline: list[str] = []
        unevaluated_columns: dict[str, str] = {}
        drift_events_payload: list[dict[str, Any]] = []

        for column_name in self.columns:
            validate_sql_identifier(column_name)
            quoted_col = quote_column(column_name, quote_char=quote_char)
            baseline_mean = baseline_means.get(column_name)
            if baseline_mean is None:
                columns_without_baseline.append(column_name)
                unevaluated_columns[column_name] = "baseline_mean_unavailable"
                continue

            try:
                mean_result = context.con.execute(
                    f"""
                    SELECT
                        AVG({quoted_col}) AS observed_mean,
                        COUNT({quoted_col}) AS observation_count
                    FROM {quoted_relation}
                    """
                ).fetchone()
            except CheckExecutionError:
                raise
            except Exception as exc:
                raise CheckExecutionError(
                    f"Failed to retrieve runtime statistics for column '{column_name}'."
                ) from exc

            if mean_result is None or len(mean_result) < 2:
                raise CheckExecutionError(
                    f"Unable to retrieve runtime statistics for column '{column_name}'."
                )

            raw_observed_mean, observation_count = mean_result[0], mean_result[1]
            if isinstance(observation_count, bool) or not isinstance(
                observation_count, int
            ):
                raise CheckExecutionError(
                    f"Invalid observation count for column '{column_name}'."
                )

            if observation_count == 0 or raw_observed_mean is None:
                columns_without_baseline.append(column_name)
                unevaluated_columns[column_name] = "runtime_mean_unavailable"
                continue

            if isinstance(raw_observed_mean, bool) or not isinstance(
                raw_observed_mean, (int, float, Decimal)
            ):
                raise CheckExecutionError(
                    f"Invalid observed mean for column '{column_name}'."
                )

            observed_mean = float(raw_observed_mean)
            if not math.isfinite(observed_mean):
                columns_without_baseline.append(column_name)
                unevaluated_columns[column_name] = "runtime_mean_not_finite"
                continue

            relative_drift, is_drifted, drift_reason = self._calculate_drift(
                baseline_mean=baseline_mean,
                observed_mean=observed_mean,
                threshold=float(self.threshold),
            )

            column_metrics: dict[str, Any] = {
                "expected_mean": baseline_mean,
                "observed_mean": observed_mean,
                "relative_drift": relative_drift,
                "is_drifted": is_drifted,
                "drift_reason": drift_reason,
                "threshold": float(self.threshold),
                "observation_count": observation_count,
                "total_row_count": total_row_count,
            }
            evaluated_columns[quoted_col] = column_metrics
            if is_drifted:
                drifted_columns[quoted_col] = column_metrics
                drift_events_payload.append(
                    {
                        "column_name": column_name,
                        "metric": "mean",
                        "observed": observed_mean,
                        "threshold": float(self.threshold),
                        "baseline_version": baseline.version,
                    }
                )

        if not evaluated_columns:
            # Baseline means were validated up front, so reaching here means every
            # baselined column was unobservable at runtime (all-NULL or non-finite).
            # That is a data/execution condition, not a configuration one.
            raise CheckExecutionError(
                "No configured columns have observable runtime values. "
                "Numeric drift cannot be evaluated.",
                details={"unevaluated_columns": unevaluated_columns},
            )

        metrics: dict[str, Any] = {
            "baseline_version": baseline.version,
            "evaluated_columns": list(evaluated_columns),
            "evaluated_column_count": len(evaluated_columns),
            "evaluated_column_metrics": evaluated_columns,
            "drifted_columns": drifted_columns,
            "drifted_column_count": len(drifted_columns),
            "columns_without_baseline": columns_without_baseline,
            "unevaluated_columns": unevaluated_columns,
            "skipped_column_count": len(columns_without_baseline),
            "total_row_count": total_row_count,
            "drift_events": drift_events_payload,
        }

        if unevaluated_columns:
            return (
                CheckStatus.ERROR,
                ReasonCode.ENGINE_ERROR,
                "Numeric drift evaluation was incomplete for required columns: "
                + ", ".join(unevaluated_columns),
                metrics,
            )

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
            ReasonCode.DRIFT_DETECTED,
            (
                f"Detected statistical drift in {len(drifted_columns)} "
                f"of {len(evaluated_columns)} evaluated column(s)."
            ),
            metrics,
        )
