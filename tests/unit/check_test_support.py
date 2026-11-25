"""Provides reusable context factory, full `MockConnection` test double,
and `CheckResult` assertion helpers needed to enable modular check suites"""

from __future__ import annotations

from typing import Any, cast

from datapulse.core.check_result import CheckResult
from datapulse.core.common import CheckStatus, ReasonCode
from datapulse.execution.runtime_execution_context import (
    EngineDialect,
    QualityGateExecutionContext,
)

# One view name per dialect: Databricks requires a catalog.schema.view path,
# DuckDB a bare name. Shared so every suite exercises the same two shapes.
DIALECT_VIEW_NAMES: dict[EngineDialect, str] = {
    "duckdb": "target_view",
    "databricks": "catalog.schema.target_view",
}


class MockConnection:
    """Test double supporting DESCRIBE and standard result-set operations."""

    def __init__(
        self,
        result: tuple[Any, ...] | None = None,
        describe_rows: list[tuple[Any, ...]] | None = None,
        rows: list[tuple[Any, ...]] | None = None,
        error: Exception | None = None,
        run_error: Exception | None = None,
    ) -> None:
        self.result = result
        self.describe_rows = describe_rows if describe_rows is not None else [("id",)]
        self.rows = (
            rows if rows is not None else ([result] if result is not None else [])
        )
        self.error = error
        self.run_error = run_error
        self.executed_queries: list[str] = []
        self.executed_parameters: list[Any] = []

        self._active_rows: list[tuple[Any, ...]] = []
        self._cursor_position = 0

    def execute(
        self,
        query: str,
        parameters: Any = None,
    ) -> MockConnection:
        """Record execution and initialize the corresponding result set."""
        self.executed_queries.append(query)
        self.executed_parameters.append(parameters)

        if self.error is not None:
            raise self.error

        if query.lstrip().upper().startswith("DESCRIBE"):
            self._active_rows = list(self.describe_rows)
        else:
            if self.run_error is not None:
                raise self.run_error
            self._active_rows = list(self.rows)

        self._cursor_position = 0
        return self

    def fetchone(self) -> tuple[Any, ...] | None:
        """Fetch the next row from the active result set."""
        if self._cursor_position >= len(self._active_rows):
            return None

        row = self._active_rows[self._cursor_position]
        self._cursor_position += 1
        return row

    def fetchall(self) -> list[tuple[Any, ...]]:
        """Fetch all remaining rows from the active result set."""
        remaining = self._active_rows[self._cursor_position :]
        self._cursor_position = len(self._active_rows)
        return remaining


def build_runtime_context(
    engine: Any,
    view_name: str,
    *,
    dialect: EngineDialect = "duckdb",
    target_path: str = "test_dataset",
) -> QualityGateExecutionContext:
    """Create a QualityGateExecutionContext for check and catalog tests."""
    return QualityGateExecutionContext.initialize_context(
        connection=engine,
        view_name=view_name,
        spec=cast(Any, None),
        target_path=target_path,
        dialect=dialect,
    )


def assert_check_outcome(
    result: CheckResult,
    *,
    status: CheckStatus,
    reason_code: ReasonCode | None,
) -> None:
    """Assert canonical status and reason_code invariants on a CheckResult."""
    assert result.status == status
    assert result.reason_code == reason_code
    assert result.duration_ms >= 0
