"""Provides reusable context factory, full `MockConnection` test double,
and `CheckResult` assertion helpers needed to enable modular check suites"""

from __future__ import annotations

from typing import Any, cast

import duckdb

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
    """Test double supporting both DESCRIBE (.fetchall) and scalar queries (.fetchone)."""

    def __init__(
        self,
        result: tuple[Any, ...] | None = None,
        describe_rows: list[tuple[Any, ...]] | None = None,
        rows: list[tuple[Any, ...]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.describe_rows: list[tuple[Any, ...]] = (
            describe_rows if describe_rows is not None else [("id",)]
        )
        self.rows: list[tuple[Any, ...]] = (
            rows if rows is not None else ([result] if result is not None else [])
        )
        self.error = error
        self.executed_queries: list[str] = []

    def execute(self, query: str, parameters: Any = None) -> MockConnection:
        """Record a query and return this connection, or raise its configured error."""
        self.executed_queries.append(query)
        if self.error is not None:
            raise self.error
        return self

    def fetchone(self) -> tuple[Any, ...] | None:
        """Return the configured scalar result or the first mock row."""
        if self.result is not None:
            return self.result
        return self.rows[0] if self.rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        """Return mock DESCRIBE columns or the configured result rows."""
        if self.executed_queries and self.executed_queries[
            -1
        ].lstrip().upper().startswith("DESCRIBE"):
            return list(self.describe_rows)
        return list(self.rows)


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


def seed_sample_view(
    con: duckdb.DuckDBPyConnection,
    *,
    table_name: str = "source_data",
    view_name: str = "target_view",
) -> None:
    """Populate a sample table and view in DuckDB for built-in check suites."""
    con.execute(
        f"""
        CREATE TABLE {table_name} (
            id INTEGER,
            name VARCHAR,
            department VARCHAR
        )
        """
    )
    con.execute(
        f"""
        INSERT INTO {table_name} VALUES
            (1, 'Alice', 'IT'),
            (2, 'Bob', 'HR'),
            (3, 'Charlie', 'IT'),
            (4, 'David', 'Finance')
        """
    )
    con.execute(f"CREATE VIEW {view_name} AS SELECT * FROM {table_name}")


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
