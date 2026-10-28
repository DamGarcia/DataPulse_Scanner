"""Built-in validation checks for DataPulse."""

from time import perf_counter

from datapulse.core.checks.base_check import BaseCheck
from src.datapulse.engine.execution_context import ExecutionContext
from src.datapulse.core.models.results import CheckResult
from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity


class NullCountCheck(BaseCheck):
    """Validates that null values in a column do not exceed a threshold."""

    def __init__(
        self, name: str, severity: Severity, column: str, max_nulls: int = 0
    ) -> None:
        super().__init__(name, severity)
        self.column = column
        self.max_nulls = max_nulls

    def pre_check(self, context: ExecutionContext) -> None:
        """Verify that the target column exists in the DuckDB virtual view."""
        query = (
            "SELECT column_name FROM information_schema.columns WHERE table_name = ?"
        )
        rows = context.con.execute(query, [context.view_name]).fetchall()
        columns = [row[0] for row in rows]

        if self.column not in columns:
            raise ValueError(
                f"{ReasonCode.COLUMN_MISSING}: "
                f"Column '{self.column}' not found in "
                f"dataset view '{context.view_name}'"
            )

    def execute(self, context: ExecutionContext) -> CheckResult:
        """Execute a null-counting query against DuckDB."""
        started_at = perf_counter()

        query = (
            f'SELECT COUNT(*) FROM "{context.view_name}" WHERE "{self.column}" IS NULL'
        )
        row = context.con.execute(query).fetchone()

        if row is None:
            raise RuntimeError("Null-count query returned no result.")

        null_count = row[0]

        passed = null_count <= self.max_nulls
        status = CheckStatus.PASSED if passed else CheckStatus.FAILED
        reason = None if passed else ReasonCode.NULL_THRESHOLD_EXCEEDED

        message = (
            f"Check passed: '{self.column}' has {null_count} nulls "
            f"(allowed <= {self.max_nulls})."
            if passed
            else f"Null threshold exceeded on '{self.column}': "
            f"found {null_count} nulls "
            f"(max allowed {self.max_nulls})."
        )

        duration_ms = max(0, int((perf_counter() - started_at) * 1000))

        return CheckResult(
            check_name=self.name,
            check_type="null_count",
            severity=self.severity,
            status=status,
            reason_code=reason,
            message=message,
            metrics={
                "null_count": null_count,
                "max_allowed": self.max_nulls,
                "column": self.column,
            },
            duration_ms=duration_ms,
        )
