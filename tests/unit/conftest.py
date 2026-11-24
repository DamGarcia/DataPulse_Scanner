"""Fixtures shared by every unit-test package (core, execution, checks)."""

import duckdb
import pytest


@pytest.fixture
def con():
    """Create an in-memory DuckDB connection for testing."""
    connection = duckdb.connect(":memory:")
    yield connection
    connection.close()
