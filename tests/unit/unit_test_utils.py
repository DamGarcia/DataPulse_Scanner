"""Shared fixtures and helpers for modular data quality check test suites.

Provides:
    - Standardized DuckDB and Databricks target-view names.
    - Shared SQL query classifiers for DESCRIBE and PRAGMA table_info statements.
    - Conversion of DESCRIBE-style metadata rows into DuckDB PRAGMA result shapes.
    - A configurable MockConnection supporting metadata queries, aggregate results, cursor operations, and execution errors.
    - Fake Spark DataFrame and Spark session implementations for Databricks adapter testing without a cluster.
    - Runtime execution context factories using the production context initializer.
    - DuckDB-specific runtime context construction.
    - Canonical CheckResult outcome assertions for status, reason code, and execution duration.
"""

from __future__ import annotations

from typing import Any, cast

import pandas as pd

from datapulse.core.check_result import CheckResult
from datapulse.core.common import CheckStatus, ReasonCode
from datapulse.execution.runtime_execution_context import (
    DatabricksSparkAdapter,
    EngineDialect,
    QualityGateExecutionContext,
)
from datapulse.spec.specifications import SuiteSpec

# One view name per dialect: Databricks requires a catalog.schema.view path,
# DuckDB a bare name. Shared so every suite exercises the same two shapes.
DIALECT_VIEW_NAMES: dict[EngineDialect, str] = {
    "duckdb": "target_view",
    "databricks": "catalog.schema.target_view",
}


def _is_describe(query: str) -> bool:
    """Classify a query as DESCRIBE; shared so every double agrees on the rule."""
    return query.lstrip().upper().startswith("DESCRIBE")


def _is_pragma_table_info(query: str) -> bool:
    """Classify a query as DuckDB PRAGMA table_info(...)."""
    normalized = " ".join(query.lstrip().upper().split())
    return normalized.startswith("PRAGMA TABLE_INFO")


def _to_pragma_table_info_rows(
    rows: list[tuple[Any, ...]],
) -> list[tuple[Any, ...]]:
    """Convert 1- or 2-column DESCRIBE-style tuples into PRAGMA table_info rows."""
    pragma_rows: list[tuple[Any, ...]] = []
    for cid, row in enumerate(rows):
        if len(row) >= 3:
            pragma_rows.append(row)
        elif len(row) == 2:
            pragma_rows.append((cid, row[0], row[1], 0, None, 0))
        elif len(row) == 1:
            pragma_rows.append((cid, row[0], "VARCHAR", 0, None, 0))
        else:
            pragma_rows.append(row)
    return pragma_rows


class MockConnection:
    """Test double supporting DESCRIBE, PRAGMA table_info, and standard result-set operations."""

    def __init__(
        self,
        result: tuple[Any, ...] | None = None,
        describe_rows: list[tuple[Any, ...]] | None = None,
        rows: list[tuple[Any, ...]] | None = None,
        error: Exception | None = None,
        run_error: Exception | None = None,
        description: list[tuple[Any, ...]] | None = None,
    ) -> None:
        """Initialize the connection test double and its canned result sets."""
        self.result = result
        self.describe_rows = (
            describe_rows if describe_rows is not None else [("id", "BIGINT")]
        )
        self.rows = (
            rows if rows is not None else ([result] if result is not None else [])
        )
        self.error = error
        self.run_error = run_error
        self.executed_queries: list[str] = []
        self.executed_parameters: list[Any] = []

        # DB-API cursors expose `.description` for aggregate result sets only;
        # metadata results never carry it, mirroring real drivers closely enough.
        self._aggregate_description = description
        self.description: list[tuple[Any, ...]] | None = None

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

        if _is_describe(query):
            self._active_rows = list(self.describe_rows)
            self.description = None
        elif _is_pragma_table_info(query):
            self._active_rows = _to_pragma_table_info_rows(self.describe_rows)
            self.description = None
        else:
            if self.run_error is not None:
                raise self.run_error
            self._active_rows = list(self.rows)
            self.description = self._aggregate_description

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

    def close(self) -> None:
        """Accept close() so code under test can release the connection."""


class _FakeSparkDataFrame:
    """Minimal slice of a PySpark DataFrame used by `_SparkCursorProxy`."""

    def __init__(
        self, rows: list[tuple[Any, ...]], columns: list[str] | None = None
    ) -> None:
        """Initialize the fake frame with rows and optional column names."""
        self._rows = rows
        self._columns = columns

    def take(self, n: int) -> list[tuple[Any, ...]]:
        """Return up to ``n`` rows from the fake Spark DataFrame."""
        return self._rows[:n]

    def collect(self) -> list[tuple[Any, ...]]:
        """Return all rows from the fake Spark DataFrame."""
        return list(self._rows)

    def toPandas(self) -> pd.DataFrame:  # noqa: N802 - mirrors the PySpark API
        """Convert the fake Spark DataFrame to a pandas DataFrame."""
        return pd.DataFrame(self._rows, columns=self._columns)


class FakeSparkSession:
    """Spark stand-in: DESCRIBE returns canned rows, anything else the aggregate row.

    Lets the Databricks code path (`DatabricksSparkAdapter` -> `.df()`) run in CI
    without a cluster.
    """

    def __init__(
        self,
        describe_rows: list[tuple[Any, ...]],
        aggregate: dict[str, Any],
    ) -> None:
        """Initialize the fake session with DESCRIBE and aggregate data."""
        self._describe_rows = describe_rows
        self._aggregate = aggregate
        self.executed_queries: list[str] = []

    def sql(self, query: str) -> _FakeSparkDataFrame:
        """Execute a fake Spark SQL query and return its canned result frame."""
        self.executed_queries.append(query)
        if _is_describe(query):
            return _FakeSparkDataFrame(list(self._describe_rows))
        return _FakeSparkDataFrame(
            [tuple(self._aggregate.values())], list(self._aggregate)
        )


def create_view(con: Any, select_sql: str, view_name: str = "target_view") -> None:
    """Create a DuckDB view from a SELECT so tests state data inline, not via boilerplate."""
    con.execute(f"CREATE VIEW {view_name} AS {select_sql}")


def build_runtime_context(
    engine: Any,
    view_name: str = "target_view",
    *,
    spec: SuiteSpec | None = None,
    target_path: str = "test_dataset",
    dialect: EngineDialect = "duckdb",
    dataframe: pd.DataFrame | None = None,
) -> QualityGateExecutionContext:
    """Build a runtime context using the production context initializer.

    Accepts `engine` and `view_name` positionally or by keyword, and wraps
    FakeSparkSession instances in DatabricksSparkAdapter so they satisfy
    the SqlExecutionEngine protocol.
    """
    if dialect == "databricks" and isinstance(engine, FakeSparkSession):
        engine = DatabricksSparkAdapter(engine)

    return QualityGateExecutionContext.initialize_context(
        connection=engine,
        view_name=view_name,
        spec=cast(SuiteSpec, spec),
        target_path=target_path,
        dataframe=dataframe,
        dialect=dialect,
    )


def duckdb_ctx(
    con: Any,
    *,
    view_name: str = "target_view",
) -> QualityGateExecutionContext:
    """Build a DuckDB runtime context for the given connection and view name."""
    return build_runtime_context(con, view_name, dialect="duckdb")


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
