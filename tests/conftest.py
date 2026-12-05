"""Shared Pytest fixtures for isolated DuckDB connections and mock dataset testing.

Provides:
    - Fresh in-memory DuckDB connections with guaranteed cleanup after each test.
    - A default Severity enum member for reusable check configuration.
    - A deterministic CSV fixture containing representative dataset rows and an intentional NULL value.
    - Temporary CSV file creation with UTF-8 encoding and automatic temporary-directory cleanup.
"""

from collections.abc import Generator
from pathlib import Path

import duckdb
import pytest

from datapulse.core.common import Severity


@pytest.fixture
def con() -> Generator[duckdb.DuckDBPyConnection, None, None]:
    """Provide an isolated, in-memory DuckDB connection per test."""
    # Ephemeral :memory: prevents cross-test view collisions and disk cleanup overhead
    con = duckdb.connect(database=":memory:")
    try:
        yield con
    finally:
        # Explicitly close connection to release native C++ memory buffers immediately
        con.close()


@pytest.fixture
def severity():
    """Return a default severity level for checks."""
    # Any member works: no test in the check suites branches on severity,
    # so we avoid hard-coding one that a future enum rename would break.
    return next(iter(Severity))


@pytest.fixture
def sample_csv_path(tmp_path: Path) -> Path:
    """Materialize a deterministic mock CSV file with intentional null anomalies."""
    csv_file = tmp_path / "l3_ocr_batch.csv"
    # Include clean rows and a deliberate NULL to test threshold boundaries
    csv_content = (
        "batch_id,patient_code,confidence_score\n"
        "101,PT-001,0.99\n"
        "102,PT-002,0.95\n"
        "103,,0.88\n"
    )
    csv_file.write_text(csv_content, encoding="utf-8")
    return csv_file
