"""Evaluates uniqueness constraints using DuckDB distinct aggregate counts."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

from datapulse.core.check_contract import BaseCheck
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.core.results import CheckResult
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext

logger = logging.getLogger(__name__)

# Strict pattern permitting only standard alphanumeric characters and underscores
# to prevent identifier-based SQL injection and malformed query execution.
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SqlUniqueEvaluator(BaseCheck):
    """
    Evaluates that column values or column combinations contain zero duplicate records
    under the canonical BaseCheck execution contract.

    Responsibilities:
    - Stage 1 (pre_check): Validate table and column identifier safety and presence.
    - Stage 2 (run_check): Execute relational uniqueness query and sample duplicates if found.
    - Stage 3 (post_check): Enrich standardized quality-gate results.
    """

    def __init__(
        self,
        columns: Sequence[str],  # Target columns to evaluate for uniqueness
        severity: Severity = Severity.CRITICAL,  # Business impact classification for failures
        name: str = "unique_constraint_check",  # Human-readable identifier for reporting
    ) -> None:
        super().__init__(name=name, severity=severity)
        if not columns:
            raise ValueError(
                "At least one column must be supplied for uniqueness evaluation."
            )
        self.columns = list(columns)

    def pre_check(
        self,
        context: QualityGateExecutionContext,  # Standardized runtime execution state
    ) -> None:
        """
        Stage 1: Validate structural prerequisites (identifier safety & column availability).

        Raises:
            ValueError: If view or column identifiers are empty or contain unsupported characters.
        """
        view_name = context.virtual_table_identifier
        self._validate_identifier(view_name)
        for col in self.columns:
            self._validate_identifier(col)

    def run_check(
        self,
        context: QualityGateExecutionContext,  # Standardized runtime execution state
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """
        Stage 2: Execute core relational uniqueness check against the virtual DuckDB view.

        Returns:
            Tuple containing CheckStatus, ReasonCode (or None), message, and metrics payload.
        """
        # Securely validate and quote the virtual table/view identifier
        view_name: str = self._quote_identifier(context.virtual_table_identifier)

        # Securely validate and quote each target column identifier
        validated_columns = [self._quote_identifier(col) for col in self.columns]
        columns_csv: str = ", ".join(validated_columns)

        # Single-pass query comparing total rows against distinct rows
        query: str = f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT ({columns_csv})) AS distinct_rows
        FROM {view_name};
        """
        result_row = context.duckdb_connection.execute(query).fetchone()
        if result_row is None:
            raise RuntimeError(
                f"DuckDB uniqueness query on view '{context.virtual_table_identifier}' returned no result rows."
            )

        total_rows, distinct_rows = result_row

        duplicate_count: int = total_rows - distinct_rows
        if duplicate_count == 0:
            return (
                CheckStatus.PASSED,
                None,
                f"Columns ({', '.join(self.columns)}) satisfy the unique constraint with 0 duplicates.",
                {"total_rows": total_rows, "distinct_rows": distinct_rows},
            )

        # Retrieve a sample of duplicate occurrences for telemetry
        sample_query: str = f"""
        SELECT {columns_csv}, COUNT(*) AS duplicate_occurrences
        FROM {view_name}
        GROUP BY {columns_csv}
        HAVING COUNT(*) > 1
        LIMIT 5;
        """
        sample_df = context.duckdb_connection.execute(sample_query).df()
        duplicate_samples: list[dict[str, Any]] = sample_df.to_dict(orient="records")

        metrics: dict[str, Any] = {
            "total_rows": total_rows,
            "distinct_rows": distinct_rows,
            "duplicate_count": duplicate_count,
            "duplicate_samples": duplicate_samples,
        }
        return (
            CheckStatus.FAILED,
            ReasonCode.DUPLICATES_FOUND,
            f"Detected {duplicate_count} duplicate record(s) on columns ({', '.join(self.columns)}).",
            metrics,
        )

    @staticmethod
    def _validate_identifier(
        identifier: str,  # Table, view, or column identifier
    ) -> str:
        """Validates that a value can safely be used as a SQL identifier."""
        if not identifier:
            raise ValueError("SQL identifier cannot be empty.")

        if not _IDENTIFIER_PATTERN.fullmatch(identifier):
            raise ValueError(
                f"Invalid SQL identifier: '{identifier}'. "
                "Only alphanumeric characters and underscores are permitted."
            )

        return identifier

    def _quote_identifier(
        self,
        identifier: str,  # Raw identifier string
    ) -> str:
        """Produces a safely quoted SQL identifier using double quotes."""
        validated = self._validate_identifier(identifier)
        return f'"{validated}"'


def evaluate_sql_unique(
    context: QualityGateExecutionContext,
    columns: Sequence[str],
    severity: Severity = Severity.CRITICAL,
    **kwargs: Any,
) -> CheckResult:
    """Convenience functional wrapper delegating to BaseCheck.evaluate()."""
    evaluator = SqlUniqueEvaluator(
        columns=columns,
        severity=severity,
    )
    return evaluator.evaluate(context)
