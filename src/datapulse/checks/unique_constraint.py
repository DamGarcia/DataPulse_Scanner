"""Evaluates uniqueness constraints using DuckDB distinct aggregate counts securely."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any, Self

from datapulse.core.check_contract import BaseCheck
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import CheckSpec, UniqueCheckSpec

logger = logging.getLogger(__name__)

# Strict regex pattern permitting only standard alphanumeric characters and underscores.
# DEFENSE: Prevents SQL identifier injection and malformed query execution by rejecting
# spaces, semicolons, quotes, and comment tokens before string interpolation.
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SqlUniqueCheck(BaseCheck):
    """
    Evaluates that column values or column combinations contain zero duplicate records
    under the canonical BaseCheck execution contract.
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

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        if not isinstance(spec, UniqueCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects UniqueCheckSpec, got {type(spec).__name__}."
            )
        return cls(
            name=spec.name,
            severity=spec.severity,
            columns=spec.columns,
        )

    def pre_check(
        self,
        context: QualityGateExecutionContext,  # Standardized runtime execution state
    ) -> None:
        """
        Stage 1: Validate structural prerequisites (identifier safety & column availability).

        Raises:
            ValueError: If view or column identifiers fail strict regex allowlisting.
        """
        # Validate virtual table identifier to prevent root-level DDL/SQL injection
        view_name = context.virtual_table_identifier
        self._validate_identifier(view_name)

        # Validate every target column identifier independently
        for col in self.columns:
            self._validate_identifier(col)

    def run_check(
        self,
        context: QualityGateExecutionContext,  # Standardized runtime execution state
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """
        Stage 2: Execute core relational uniqueness check against the virtual DuckDB view.
        """
        # Safely quote validated table/view identifier to handle reserved keywords securely
        view_name: str = self._quote_identifier(context.virtual_table_identifier)

        # Safely quote each validated column identifier for composite aggregate grouping
        validated_columns = [self._quote_identifier(col) for col in self.columns]
        columns_csv: str = ", ".join(validated_columns)

        # Single-pass query comparing total rows against distinct rows.
        # NOTE: Identifiers are strictly quoted, while data telemetry flows via engine bindings where applicable.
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

        # Retrieve a sample of duplicate occurrences for telemetry inspection
        sample_query: str = f"""
        SELECT {columns_csv}, COUNT(*) AS duplicate_occurrences
        FROM {view_name}
        GROUP BY {columns_csv}
        HAVING COUNT(*) > 1
        LIMIT 5;
        """
        sample_df = context.duckdb_connection.execute(sample_query).df()

        # Normalize dictionary keys to guarantee strict runtime string contracts
        duplicate_samples: list[dict[str, Any]] = [
            {str(key): value for key, value in record.items()}
            for record in sample_df.to_dict(orient="records")
        ]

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
        identifier: str,  # Table, view, or column identifier string
    ) -> str:
        """Validates that a value can safely be used as a SQL structural identifier."""
        if not identifier:
            raise ValueError("SQL identifier cannot be empty.")

        # Match against allowlist regex to eliminate injection vectors before formatting
        if not _IDENTIFIER_PATTERN.fullmatch(identifier):
            raise ValueError(
                f"Invalid SQL identifier: '{identifier}'. "
                "Only alphanumeric characters and underscores are permitted."
            )

        return identifier

    def _quote_identifier(
        self,
        identifier: str,  # Raw validated identifier string
    ) -> str:
        """Produces a safely double-quoted SQL identifier to neutralize reserved keyword collisions."""
        validated = self._validate_identifier(identifier)
        return f'"{validated}"'
