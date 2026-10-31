"""
Validates a runtime dataset schema against an approved SchemaBaseline and
detects structural regressions before downstream consumers are impacted.

Architectural Role:
- Quality gate evaluator within the DataPulse validation framework.
- Executes metadata-based schema validation against a DuckDB-backed dataset.
- Produces standardized CheckResult objects consumed by orchestration,
  reporting, and governance workflows.

Validation Rules:
- Baseline columns must exist in the runtime schema.
- Runtime data types must match baseline definitions.
- Additional runtime columns may be allowed or treated as failures based
  on policy configuration.

Design Considerations:
- Validation is metadata-driven and does not scan dataset contents.
- Runtime schema inspection relies on DuckDB catalog metadata.
- Dataset identifiers are validated before use to prevent SQL injection
  through dynamically constructed metadata queries.
- Logs favor counts over raw schema details to reduce accidental exposure
  of sensitive column names in centralized logging systems.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from src.datapulse.core.execution_context import QualityGateExecutionContext
from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from src.datapulse.core.models.results import CheckResult
from src.datapulse.core.models.schema_baseline import SchemaBaseline
from src.datapulse.engine.evaluators.base_sql import BaseSqlEvaluator

logger = logging.getLogger(__name__)

# Restrictive identifier validation. Expand deliberately if the platform
# supports fully qualified names or quoted identifiers.
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SqlSchemaRegressionEvaluator(BaseSqlEvaluator):
    """
    Evaluates schema compatibility between a runtime dataset and an approved
    SchemaBaseline.

    Responsibilities:
    - Retrieve runtime schema metadata from DuckDB.
    - Detect missing baseline columns.
    - Detect data-type regressions.
    - Optionally detect unexpected schema expansion.
    - Produce standardized quality-gate results.
    """

    check_name: str = "schema_regression_audit"
    check_type: str = "schema_regression"

    def run_sql_check(
        self,
        context: QualityGateExecutionContext,   # Execution context containing the DuckDB Connection and runtime dataset identifier
        *,
        schema_baseline: SchemaBaseline,    # Approved schema definition used as the comparison source.
        allow_added_columns: bool = True,   # When True, newly introduced columns are reported but do not fail validation
                                            # When False, additional columns are treated as schema drift
        **kwargs: Any,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """
        Execute schema regression validation against the runtime dataset.

        Returns:
            Tuple containing:
                - CheckStatus
                - ReasonCode (or None)
                - Human-readable result message
                - Structured metrics payload

        Business Rules:
            - Missing baseline columns always fail validation.
            - Data-type changes always fail validation.
            - Additional columns fail validation only when explicitly
              disallowed by configuration.

        Raises:
            ValueError:
                If the runtime dataset identifier is invalid.

            Exception:
                Propagates metadata access failures after logging context.
        """
        view_name = context.virtual_table_identifier

        self._validate_identifier(view_name)

        try:
            pragma_query = f"PRAGMA table_info('{view_name}');"
            columns_metadata = (
                context.duckdb_connection.execute(pragma_query).fetchall()
            )
        except Exception:
            logger.exception(
                "Failed to retrieve runtime schema metadata.",
                extra={
                    "dataset": view_name,
                    "baseline_version": schema_baseline.version,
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
            for column in schema_baseline.columns
        }

        self._validate_unique_columns(runtime_columns)

        missing_columns = [
            column
            for column in baseline_columns
            if column not in runtime_columns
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
            column
            for column in runtime_columns
            if column not in baseline_columns
        ]

        is_failed = bool(
            missing_columns
            or type_mismatches
            or (not allow_added_columns and added_columns)
        )

        metrics = {
            "baseline_version": schema_baseline.version,
            "missing_columns": missing_columns,
            "type_mismatches": type_mismatches,
            "added_columns": added_columns,
            "missing_column_count": len(missing_columns),
            "type_mismatch_count": len(type_mismatches),
            "added_column_count": len(added_columns),
        }

        logger.info(
            "Schema regression validation completed.",
            extra={
                "dataset": view_name,
                "baseline_version": schema_baseline.version,
                "missing_column_count": len(missing_columns),
                "type_mismatch_count": len(type_mismatches),
                "added_column_count": len(added_columns),
                "allow_added_columns": allow_added_columns,
                "status": (
                    CheckStatus.FAILED.value
                    if is_failed
                    else CheckStatus.PASSED.value
                ),
            },
        )

        if not is_failed:
            return (
                CheckStatus.PASSED,
                None,
                (
                    f"Dataset schema matches baseline version "
                    f"{schema_baseline.version}."
                ),
                metrics,
            )

        reason = (
            ReasonCode.COLUMN_MISSING
            if missing_columns
            else ReasonCode.SCHEMA_CHANGED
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
        """
        Validate runtime dataset identifiers before constructing metadata
        queries.

        The evaluator intentionally accepts a conservative identifier format
        because metadata queries are assembled dynamically. Future support
        for fully qualified or quoted identifiers should be introduced
        through explicit parsing rather than relaxed validation.
        """
        if not _IDENTIFIER_PATTERN.fullmatch(identifier):
            raise ValueError(
                f"Invalid dataset identifier supplied: {identifier!r}"
            )

    @staticmethod
    def _normalize_column_name(name: str) -> str:
        """
        Normalize column identifiers to avoid false positives caused by
        source-system casing differences.
        """
        return str(name).lower()

    @staticmethod
    def _normalize_dtype(dtype: Any) -> str:
        """
        Normalize data types into a canonical representation.

        The mapping intentionally captures common logical equivalents used
        across SQL engines. Additional mappings should be added centrally
        as platform support evolves.
        """
        normalized = str(dtype).upper().strip()

        aliases = {
            "INT": "INTEGER",
            "STRING": "VARCHAR",
            "TEXT": "VARCHAR",
            "NUMERIC": "DECIMAL",
        }

        return aliases.get(normalized, normalized)

    @staticmethod
    def _validate_unique_columns(
        columns: dict[str, str],
    ) -> None:
        """
        Defensive validation hook for future schema providers.

        Runtime metadata is currently materialized into a dictionary, which
        naturally collapses duplicate names. This method exists to make the
        uniqueness assumption explicit and provide a centralized location
        for stricter validation if metadata sources change.
        """
        if len(columns) != len(set(columns)):
            raise ValueError(
                "Duplicate column names detected in runtime schema."
            )


def evaluate_sql_schema_regression(
    context: QualityGateExecutionContext,   # Runtime execution context
    schema_baseline: SchemaBaseline,    # Approved schema definition used for comparison
    allow_added_columns: bool = True,   # Controls whether schema expansion is trated as drift
    severity: Severity = Severity.CRITICAL, # Severity assigned to the resulting quality gate outcome
    **kwargs: Any,
) -> CheckResult:
    """
    Functional entry point for schema regression validation.
    Replaces instantiating the Evaluator

    Returns:
        Standardized CheckResult produced by
        SqlSchemaRegressionEvaluator.
    """
    return SqlSchemaRegressionEvaluator().evaluate(
        context=context,
        severity=severity,
        schema_baseline=schema_baseline,
        allow_added_columns=allow_added_columns,
        **kwargs,
    )