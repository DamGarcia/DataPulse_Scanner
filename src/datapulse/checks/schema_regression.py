"""
Validates a runtime dataset schema against an approved SchemaBaseline and
detects structural regressions before downstream consumers are impacted.

Architectural Role:
- Quality gate evaluator within the DataPulse validation framework.
- Executes metadata-based schema validation against a DuckDB-backed dataset
  adhering to the canonical BaseCheck lifecycle contract.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from datapulse.core.check_contract import BaseCheck
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.core.results import CheckResult
from datapulse.core.schema_baseline import SchemaBaseline
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext

logger = logging.getLogger(__name__)

# Restrictive identifier validation to prevent SQL injection vulnerabilities
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SqlSchemaRegressionEvaluator(BaseCheck):
    """
    Evaluates schema compatibility between a runtime dataset and an approved
    SchemaBaseline under the canonical BaseCheck execution contract.

    Responsibilities:
    - Stage 1 (pre_check): Validate dataset identifiers and catalog presence.
    - Stage 2 (run_check): Retrieve schema metadata from DuckDB and detect drift.
    - Stage 3 (post_check): Enrich standardized quality-gate results.
    """

    def __init__(
        self,
        schema_baseline: SchemaBaseline,  # Approved schema definition used as comparison source
        allow_added_columns: bool = True,  # When True, newly introduced columns are reported but do not fail validation
        severity: Severity = Severity.CRITICAL,  # Business impact classification for failures
        name: str = "schema_regression_audit",  # Human-readable identifier for reporting
    ) -> None:
        super().__init__(name=name, severity=severity)
        self.schema_baseline = schema_baseline
        self.allow_added_columns = allow_added_columns

    def pre_check(
        self,
        context: QualityGateExecutionContext,  # Standardized runtime execution state
    ) -> None:
        """
        Stage 1: Validate structural prerequisites (identifier safety & catalog visibility).

        Raises:
            ValueError: If the runtime dataset identifier is invalid.
        """
        view_name = context.virtual_table_identifier
        self._validate_identifier(view_name)

    def run_check(
        self,
        context: QualityGateExecutionContext,  # Standardized runtime execution state
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """
        Stage 2: Execute core schema regression validation against the runtime dataset.

        Returns:
            Tuple containing CheckStatus, ReasonCode (or None), message, and metrics payload.
        """
        view_name = context.virtual_table_identifier

        try:
            pragma_query = f"PRAGMA table_info('{view_name}');"
            columns_metadata = context.duckdb_connection.execute(
                pragma_query
            ).fetchall()
        except Exception:
            self.logger.exception(
                "Failed to retrieve runtime schema metadata.",
                extra={
                    "dataset": view_name,
                    "baseline_version": self.schema_baseline.version,
                },
            )
            raise

        runtime_columns = {
            self._normalize_column_name(row[1]): self._normalize_dtype(row[2])
            for row in columns_metadata
        }

        baseline_columns = {
            self._normalize_column_name(column.name): self._normalize_dtype(
                column.dtype
            )
            for column in self.schema_baseline.columns
        }

        self._validate_unique_columns(runtime_columns)

        missing_columns = [
            column for column in baseline_columns if column not in runtime_columns
        ]

        type_mismatches = {
            column: {
                "expected": baseline_columns[column],
                "observed": runtime_columns[column],
            }
            for column in baseline_columns
            if (
                column in runtime_columns
                and baseline_columns[column] != runtime_columns[column]
            )
        }

        added_columns = [
            column for column in runtime_columns if column not in baseline_columns
        ]

        is_failed = bool(
            missing_columns
            or type_mismatches
            or (not self.allow_added_columns and added_columns)
        )

        metrics = {
            "baseline_version": self.schema_baseline.version,
            "missing_columns": missing_columns,
            "type_mismatches": type_mismatches,
            "added_columns": added_columns,
            "missing_column_count": len(missing_columns),
            "type_mismatch_count": len(type_mismatches),
            "added_column_count": len(added_columns),
        }

        self.logger.info(
            "Schema regression validation completed.",
            extra={
                "dataset": view_name,
                "baseline_version": self.schema_baseline.version,
                "missing_column_count": len(missing_columns),
                "type_mismatch_count": len(type_mismatches),
                "added_column_count": len(added_columns),
                "allow_added_columns": self.allow_added_columns,
                "status": (
                    CheckStatus.FAILED.value if is_failed else CheckStatus.PASSED.value
                ),
            },
        )

        if not is_failed:
            return (
                CheckStatus.PASSED,
                None,
                f"Dataset schema matches baseline version {self.schema_baseline.version}.",
                metrics,
            )

        reason = (
            ReasonCode.COLUMN_MISSING if missing_columns else ReasonCode.SCHEMA_CHANGED
        )

        return (
            CheckStatus.FAILED,
            reason,
            (
                "Schema drift detected: "
                f"{len(missing_columns)} missing column(s), "
                f"{len(type_mismatches)} type mismatch(es)."
            ),
            metrics,
        )

    @staticmethod
    def _validate_identifier(identifier: str) -> None:
        """Validate runtime dataset identifiers before constructing metadata queries."""
        if not _IDENTIFIER_PATTERN.fullmatch(identifier):
            raise ValueError(f"Invalid dataset identifier supplied: {identifier!r}")

    @staticmethod
    def _normalize_column_name(name: str) -> str:
        """Normalize column identifiers to avoid case-sensitivity false positives."""
        return str(name).lower()

    @staticmethod
    def _normalize_dtype(dtype: Any) -> str:
        """Normalize data types into canonical platform representations."""
        normalized = str(dtype).upper().strip()

        aliases = {
            "INT": "INTEGER",
            "STRING": "VARCHAR",
            "TEXT": "VARCHAR",
            "NUMERIC": "DECIMAL",
        }

        return aliases.get(normalized, normalized)

    @staticmethod
    def _validate_unique_columns(columns: dict[str, str]) -> None:
        """Ensure no duplicate column names exist in the runtime schema dictionary."""
        if len(columns) != len(set(columns)):
            raise ValueError("Duplicate column names detected in runtime schema.")


def evaluate_sql_schema_regression(
    context: QualityGateExecutionContext,  # Runtime execution context
    schema_baseline: SchemaBaseline,  # Approved schema definition used for comparison
    allow_added_columns: bool = True,  # Controls whether schema expansion is treated as drift
    severity: Severity = Severity.CRITICAL,  # Severity assigned to quality gate outcome
    **kwargs: Any,
) -> CheckResult:
    """
    Functional entry point delegating to the canonical BaseCheck template method (.evaluate).
    """
    evaluator = SqlSchemaRegressionEvaluator(
        schema_baseline=schema_baseline,
        allow_added_columns=allow_added_columns,
        severity=severity,
    )
    return evaluator.evaluate(context)
