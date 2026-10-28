"""Evaluates dataset schema regressions and data-type changes against a baseline."""

from __future__ import annotations

from typing import Any

from src.datapulse.core.execution_context import QualityGateExecutionContext
from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from src.datapulse.core.models.results import CheckResult
from src.datapulse.core.models.schema_baseline import SchemaBaseline
from src.datapulse.engine.evaluators.base_sql import BaseSqlEvaluator


class SqlSchemaRegressionEvaluator(BaseSqlEvaluator):
    """Check: Compares runtime column names and data types against the SchemaBaseline."""

    check_name: str = "schema_regression_audit"
    check_type: str = "schema_regression"

    def run_sql_check(
        self,
        context: QualityGateExecutionContext,
        *,
        schema_baseline: SchemaBaseline,
        allow_added_columns: bool = True,
        **kwargs: Any,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        view_name: str = context.virtual_table_identifier

        # Extract runtime schema via DuckDB metadata pragma
        pragma_query: str = f"PRAGMA table_info('{view_name}');"
        columns_metadata = context.duckdb_connection.execute(pragma_query).fetchall()

        runtime_columns: dict[str, str] = {row[1]: str(row[2]).upper() for row in columns_metadata}
        baseline_columns: dict[str, str] = {c.name: c.dtype.upper() for c in schema_baseline.columns}

        missing_columns: list[str] = [col for col in baseline_columns if col not in runtime_columns]
        type_mismatches: dict[str, dict[str, str]] = {
            col: {"expected": baseline_columns[col], "observed": runtime_columns[col]}
            for col in baseline_columns
            if col in runtime_columns and baseline_columns[col] != runtime_columns[col]
        }
        added_columns: list[str] = [col for col in runtime_columns if col not in baseline_columns]

        is_failed: bool = bool(missing_columns or type_mismatches or (not allow_added_columns and added_columns))

        metrics: dict[str, Any] = {
            "baseline_version": schema_baseline.version,
            "missing_columns": missing_columns,
            "type_mismatches": type_mismatches,
            "added_columns": added_columns,
        }

        if not is_failed:
            return (
                CheckStatus.PASSED,
                None,
                f"Dataset schema matches baseline version {schema_baseline.version}.",
                metrics,
            )

        reason: ReasonCode = ReasonCode.COLUMN_MISSING if missing_columns else ReasonCode.SCHEMA_CHANGED
        return (
            CheckStatus.FAILED,
            reason,
            f"Schema drift detected: {len(missing_columns)} missing column(s), {len(type_mismatches)} type mismatch(es).",
            metrics,
        )


def evaluate_sql_schema_regression(
    context: QualityGateExecutionContext,
    schema_baseline: SchemaBaseline,
    allow_added_columns: bool = True,
    severity: Severity = Severity.CRITICAL,
    **kwargs: Any,
) -> CheckResult:
    """Convenience functional wrapper for SqlSchemaRegressionEvaluator."""
    return SqlSchemaRegressionEvaluator().evaluate(
        context=context,
        severity=severity,
        schema_baseline=schema_baseline,
        allow_added_columns=allow_added_columns,
        **kwargs,
    )
