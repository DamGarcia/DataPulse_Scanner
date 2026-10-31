"""
Evaluates runtime numeric column characteristics against a persisted schema
baseline using aggregate statistics computed in DuckDB.

Architectural Role:
- Quality Gate evaluator responsible for numeric drift detection.
- Compares runtime aggregate statistics against persisted schema baselines.
- Produces standardized quality gate results consumed by downstream
  orchestration and reporting components.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Sequence

from src.datapulse.core.execution_context import QualityGateExecutionContext
from src.datapulse.core.logging.events import NumericDriftEvent
from src.datapulse.core.models.common import (
    CheckStatus,
    ReasonCode,
    Severity,
)
from src.datapulse.core.models.results import CheckResult
from src.datapulse.core.models.schema_baseline import SchemaBaseline
from src.datapulse.engine.evaluators.base_sql import BaseSqlEvaluator

logger = logging.getLogger(__name__)

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_sql_identifier(identifier: str    # Column or table identifier
                             ) -> str:
    """
    Validates a SQL identifier before interpolation into a query.

    DuckDB supports parameterization of values but not identifiers such as
    table names and column names. Validation is required to ensure only
    safe identifiers are included in dynamically generated SQL.

    Returns:
        The validated identifier.

    Raises:
        ValueError:
            If the identifier contains unsupported characters.
    """
    if not _IDENTIFIER_PATTERN.fullmatch(identifier):
        raise ValueError(f"Invalid SQL identifier: {identifier!r}")

    return identifier


class NumericBaselineDriftEvaluator(BaseSqlEvaluator):
    """
    Evaluates numeric data drift against a persisted schema baseline.

    Architectural Role:
    - Concrete implementation of BaseSqlEvaluator.
    - Computes runtime aggregate statistics in DuckDB.
    - Compares runtime values against persisted baseline statistics.
    - Produces standardized quality gate results.

    Responsibilities:
    - Compute runtime column means.
    - Compare runtime statistics against baseline statistics.
    - Detect columns exceeding acceptable drift thresholds.
    - Emit structured operational logs for monitoring and troubleshooting.

    Drift Formula:

        abs(observed_mean - baseline_mean) / abs(baseline_mean)

    Business Rule:
    When the baseline mean equals zero, relative drift is undefined.
    In that scenario the evaluator uses the absolute observed mean as a
    practical drift signal rather than treating the column as unevaluable.
    """

    check_name: str = "numerical_drift_check"
    check_type: str = "drift"

    def run_sql_check(
        self,
        context: QualityGateExecutionContext,   # Execution context providing DuckDB access and dataset metadata.
        *,
        columns: Sequence[str], # Numeric columns to evaluate.
        schema_baseline: SchemaBaseline,    # Historical baseline statistics used as the comparison source.
        threshold: float = 0.15,    # Max allowed relative drift before a column is considered drifted.
        **kwargs: Any,  # Additional evaluator-specific arguments.
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """
        Executes numeric drift evaluation against the supplied dataset.

        Returns:
            Tuple containing:
                - Check status
                - Optional reason code
                - Human-readable summary
                - Evaluation metrics

        Raises:
            ValueError:
                When threshold or SQL identifiers are invalid.
            Exception:
                Propagates DuckDB execution failures.
        """
        if threshold < 0:
            raise ValueError(
                "threshold must be greater than or equal to zero"
            )

        dataset_view_name = _validate_sql_identifier(
            context.virtual_table_identifier
        )

        baseline_statistics_by_column_name: dict[str, dict[str, float]] = {
            column.name: column.stats
            for column in schema_baseline.columns
        }

        drifted_columns: dict[str, dict[str, Any]] = {}
        columns_without_baseline: list[str] = []
        evaluated_columns: list[str] = []

        for column_name in columns:
            try:
                validated_column_name = _validate_sql_identifier(column_name)
            except ValueError:
                logger.error(
                    "Column skipped due to invalid SQL identifier.",
                    extra={
                        "event_type": NumericDriftEvent.INVALID_IDENTIFIER,
                        "column_name": column_name,
                        "check_name": self.check_name,
                        "baseline_version": schema_baseline.version,
                    },
                )
                continue

            baseline_column_statistics = (
                baseline_statistics_by_column_name.get(
                    validated_column_name,
                    {},
                )
            )

            if "mean" not in baseline_column_statistics:
                columns_without_baseline.append(validated_column_name)

                logger.warning(
                    "Column skipped because baseline mean statistic is unavailable.",
                    extra={
                        "event_type": NumericDriftEvent.BASELINE_MISSING,
                        "column_name": validated_column_name,
                        "baseline_version": schema_baseline.version,
                        "check_name": self.check_name,
                    },
                )

                continue

            mean_aggregation_query = f"""
                SELECT AVG("{validated_column_name}") AS observed_mean
                FROM "{dataset_view_name}"
                WHERE "{validated_column_name}" IS NOT NULL
            """

            try:
                mean_query_result = (
                    context.duckdb_connection
                    .execute(mean_aggregation_query)
                    .fetchone()
                )
            except Exception:
                logger.exception(
                    "Failed to compute runtime statistics for column.",
                    extra={
                        "event_type": NumericDriftEvent.QUERY_FAILED,
                        "column_name": validated_column_name,
                        "baseline_version": schema_baseline.version,
                        "check_name": self.check_name,
                    },
                )
                raise

            observed_mean = (
                float(mean_query_result[0])
                if mean_query_result and mean_query_result[0] is not None
                else 0.0
            )

            baseline_mean = float(
                baseline_column_statistics["mean"]
            )

            relative_drift = (
                abs(observed_mean - baseline_mean) / abs(baseline_mean)
                if baseline_mean != 0
                else abs(observed_mean)
            )

            evaluated_columns.append(validated_column_name)

            if relative_drift > threshold:
                drifted_columns[validated_column_name] = {
                    "expected_mean": round(baseline_mean, 4),
                    "observed_mean": round(observed_mean, 4),
                    "relative_drift": round(relative_drift, 4),
                    "threshold": threshold,
                }

                logger.warning(
                    "Numeric drift threshold exceeded.",
                    extra={
                        "event_type": NumericDriftEvent.DRIFT_DETECTED,
                        "column_name": validated_column_name,
                        "baseline_mean": baseline_mean,
                        "observed_mean": observed_mean,
                        "relative_drift": relative_drift,
                        "threshold": threshold,
                        "baseline_version": schema_baseline.version,
                        "check_name": self.check_name,
                    },
                )

        metrics: dict[str, Any] = {
            "baseline_version": schema_baseline.version,
            "evaluated_columns": evaluated_columns,
            "evaluated_column_count": len(evaluated_columns),
            "drifted_columns": drifted_columns,
            "drifted_column_count": len(drifted_columns),
            "columns_without_baseline": columns_without_baseline,
            "skipped_column_count": len(columns_without_baseline),
        }

        logger.info(
            "Numeric drift evaluation summary.",
            extra={
                "event_type": NumericDriftEvent.CHECK_SUMMARY,
                "baseline_version": schema_baseline.version,
                "evaluated_columns": evaluated_columns,
                "columns_without_baseline": columns_without_baseline,
                "drifted_columns": list(drifted_columns.keys()),
                "evaluated_column_count": len(evaluated_columns),
                "drifted_column_count": len(drifted_columns),
                "skipped_column_count": len(columns_without_baseline),
                "check_name": self.check_name,
            },
        )

        if not drifted_columns:
            logger.info(
                "Numeric drift evaluation completed successfully.",
                extra={
                    "event_type": NumericDriftEvent.CHECK_COMPLETED,
                    "status": "passed",
                    "evaluated_column_count": len(evaluated_columns),
                    "drifted_column_count": 0,
                    "skipped_column_count": len(columns_without_baseline),
                    "baseline_version": schema_baseline.version,
                    "check_name": self.check_name,
                },
            )

            return (
                CheckStatus.PASSED,
                None,
                (
                    f"Numeric drift remained within threshold "
                    f"({threshold}) across "
                    f"{len(evaluated_columns)} evaluated column(s)."
                ),
                metrics,
            )

        logger.warning(
            "Numeric drift evaluation failed.",
            extra={
                "event_type": NumericDriftEvent.CHECK_COMPLETED,
                "status": "failed",
                "evaluated_column_count": len(evaluated_columns),
                "drifted_column_count": len(drifted_columns),
                "skipped_column_count": len(columns_without_baseline),
                "baseline_version": schema_baseline.version,
                "check_name": self.check_name,
            },
        )

        return (
            CheckStatus.FAILED,
            ReasonCode.DRIFT_EXCEEDED,
            (
                f"Detected statistical drift in "
                f"{len(drifted_columns)} of "
                f"{len(evaluated_columns)} evaluated column(s)."
            ),
            metrics,
        )


def evaluate_numeric_drift(
    context: QualityGateExecutionContext,   # Execution context containing dataset metadata and DuckDB access.
    columns: Sequence[str], # Numeric columns to evaluate.
    schema_baseline: SchemaBaseline,    # Baseline statistics used as the comparison source.
    threshold: float = 0.15,    # Max permitted relative drift.
    severity: Severity = Severity.CRITICAL, # Severity assigned to the resulting quality check.
    **kwargs: Any,  # Additional evaluator-specific arguments.
) -> CheckResult:
    """
    Functional entry point for numeric baseline drift evaluation.
    Replaces instantiating the evaluator.

    Returns:
        Standardized quality check result.
    """
    return NumericBaselineDriftEvaluator().evaluate(
        context=context,
        severity=severity,
        columns=columns,
        schema_baseline=schema_baseline,
        threshold=threshold,
        **kwargs,
    )