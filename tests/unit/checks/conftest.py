"""Fixtures shared by the check test modules (not by core/execution tests)."""

import pytest

from datapulse.core.common import Severity
from tests.unit.check_test_support import (
    build_runtime_context,
    seed_sample_view,
)


@pytest.fixture
def context(con):
    """Set up a DuckDB-backed QualityGateExecutionContext with sample data."""
    seed_sample_view(con)
    return build_runtime_context(con, "target_view", dialect="duckdb")


@pytest.fixture
def severity():
    """Return a default severity level for checks."""
    # Any member works: no test in the check suites branches on severity,
    # so we avoid hard-coding one that a future enum rename would break.
    return next(iter(Severity))
