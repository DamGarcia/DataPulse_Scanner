"""Unit tests for QualityGateExecutionContext relation formatting and catalog inspection.

Verifies:
    - Dialect-specific relation identifier quoting for DuckDB and Databricks.
    - Retrieval of available column names from valid database views.
    - Missing-view error classification as CheckExecutionError.
    - Distinction between missing relations and missing-column errors.
    - Rejection of malformed and potentially unsafe relation identifiers.
    - Wrapping of database execution failures in CheckExecutionError.
    - Rejection of empty or unavailable schema inspection results.
    - Consistent error messaging that avoids misclassifying relation failures as column failures.
"""

from dataclasses import replace
from typing import Any

import pytest

from datapulse.context.runtime_execution_context import EngineDialect
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
)
from tests.unit.unit_test_utils import (
    DIALECT_VIEW_NAMES,
    MockConnection,
    build_runtime_context,
)

EXPECTED_QUOTED_RELATION: dict[EngineDialect, str] = {
    "duckdb": '"target_view"',
    "databricks": "`catalog`.`schema`.`target_view`",
}


def _seed_execution_view(con: Any) -> None:
    """Seed the execution-context module's relevant catalog shape."""
    con.execute(
        "CREATE TABLE source_data (id INTEGER, name VARCHAR, department VARCHAR)"
    )
    con.execute(
        "INSERT INTO source_data VALUES (1, 'Alice', 'IT'), (2, 'Bob', 'HR')"
    )
    con.execute("CREATE VIEW target_view AS SELECT * FROM source_data")


# ============================================================================
# Relation quoting
# ============================================================================
@pytest.mark.parametrize("dialect", ["duckdb", "databricks"])
def test_format_relation_dialect_quoting(dialect: EngineDialect):
    """Verify relation identifier quoting for DuckDB and Databricks dialects."""
    runtime_context = build_runtime_context(
        MockConnection(result=(0,)), DIALECT_VIEW_NAMES[dialect], dialect=dialect
    )

    assert runtime_context.format_relation() == EXPECTED_QUOTED_RELATION[dialect]


# ============================================================================
# Catalog inspection (get_table_columns)
# ============================================================================
def test_get_table_columns_returns_available_columns(con):
    """Return available columns for a valid view."""
    _seed_execution_view(con)
    runtime_context = build_runtime_context(con, "target_view")

    assert runtime_context.get_table_columns() == {"id", "name", "department"}


@pytest.mark.parametrize("dialect", ["duckdb", "databricks"])
def test_schema_metadata_is_shared_across_checks_for_a_relation(dialect: EngineDialect):
    conn = MockConnection(describe_rows=[("id", "BIGINT")])
    context = build_runtime_context(conn, DIALECT_VIEW_NAMES[dialect], dialect=dialect)

    assert context.get_table_columns() == {"id"}
    assert context.get_column_types() == {"id": "BIGINT"}
    assert len(conn.executed_queries) == 1


def test_schema_is_not_reused_for_another_relation(con):
    con.execute("CREATE VIEW target_view AS SELECT 1 AS first")
    con.execute("CREATE VIEW other_view AS SELECT 1 AS second")
    prepared = build_runtime_context(con, "target_view")
    assert prepared.get_table_columns() == {"first"}

    other = replace(prepared, virtual_table_identifier="other_view")

    assert other.get_table_columns() == {"second"}


def test_get_table_columns_rejects_missing_view(con):
    """Raise CheckExecutionError without 'column' in message for missing view."""
    runtime_context = build_runtime_context(con, "missing_view")

    with pytest.raises(CheckExecutionError) as exc_info:
        runtime_context.get_table_columns()

    # A missing *view* must not be reported as a missing *column*, or users
    # will go hunting in the wrong part of their config.
    assert "column" not in str(exc_info.value).lower()


def test_get_table_columns_rejects_invalid_view_name(con):
    """Raise CheckConfigurationError for malformed view identifiers."""
    runtime_context = build_runtime_context(
        con,
        'target_view"; DROP TABLE source_data;--',
    )

    with pytest.raises(CheckConfigurationError):
        runtime_context.get_table_columns()


def test_get_table_columns_wraps_database_errors():
    """Wrap connection execution failures in CheckExecutionError."""
    runtime_context = build_runtime_context(
        MockConnection(error=RuntimeError("Database unavailable")),
        "target_view",
    )

    with pytest.raises(CheckExecutionError) as exc_info:
        runtime_context.get_table_columns()

    assert "column" not in str(exc_info.value).lower()


def test_get_table_columns_rejects_empty_schema():
    """Raise CheckExecutionError when DESCRIBE returns no rows."""
    runtime_context = build_runtime_context(
        MockConnection(describe_rows=[], rows=[]),
        "empty_view",
    )

    with pytest.raises(CheckExecutionError) as exc_info:
        runtime_context.get_table_columns()

    assert "column" not in str(exc_info.value).lower()
