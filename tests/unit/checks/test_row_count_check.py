"""Pin RowCountCheck: bad bounds are rejected, verdicts are right, DB faults are loud.

A row-count gate that waves through an empty load, or blocks a healthy one,
is worse than no gate. Each lifecycle stage is guarded separately:
construction, pre_check, evaluate, and run_check error handling.
"""

from typing import Any

import pytest

from datapulse.checks.builtin_checks import RowCountCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
)
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.execution.runtime_execution_context import EngineDialect
from tests.unit.check_test_support import (
    DIALECT_VIEW_NAMES,
    MockConnection,
    assert_check_outcome,
    build_runtime_context,
)


def make_check(severity: Severity, **overrides: Any) -> RowCountCheck:
    """Build an unbounded RowCountCheck, overriding only what a test cares about."""
    kwargs: dict[str, Any] = {"name": "row_count", "severity": severity}
    kwargs.update(overrides)
    return RowCountCheck(**kwargs)


# ============================================================================
# Construction: bounds are validated before any query can run
# ============================================================================
@pytest.mark.parametrize(
    ("min_rows", "max_rows"),
    [
        (-1, None),
        (None, -1),
        (10, 5),
    ],
)
def test_rejects_invalid_bounds(severity, min_rows, max_rows):
    """Reject negative or inverted row-count bounds."""
    with pytest.raises(CheckConfigurationError):
        make_check(severity, min_rows=min_rows, max_rows=max_rows)


@pytest.mark.parametrize(("min_rows", "max_rows"), [(5, 5), (0, 0)])
def test_accepts_equal_and_zero_bounds(severity, min_rows, max_rows):
    """Accept equal non-negative bounds including zero."""
    check = make_check(severity, min_rows=min_rows, max_rows=max_rows)

    assert (check.min_rows, check.max_rows) == (min_rows, max_rows)


# ============================================================================
# pre_check: the view must be safe and reachable before the check runs
# ============================================================================
def test_pre_check_rejects_invalid_view_name(severity, con):
    """Reject a malformed view identifier."""
    bad_context = build_runtime_context(con, 'target_view"; DROP TABLE source_data;--')

    with pytest.raises(CheckConfigurationError):
        make_check(severity).pre_check(bad_context)


def test_pre_check_rejects_missing_view(severity, con):
    """Raise CheckExecutionError when a well-formed view does not exist."""
    missing_context = build_runtime_context(con, "missing_view")

    with pytest.raises(CheckExecutionError):
        make_check(severity).pre_check(missing_context)


# ============================================================================
# evaluate: verdicts on both SQL dialects (scripted query results)
# ============================================================================
@pytest.mark.parametrize("dialect", ["duckdb", "databricks"])
@pytest.mark.parametrize(
    ("bounds", "row_count", "expected_status", "expected_reason"),
    [
        pytest.param(
            {"min_rows": 1, "max_rows": 10},
            4,
            CheckStatus.PASSED,
            None,
            id="pass_within_bounds",
        ),
        pytest.param(
            {"min_rows": 5},
            4,
            CheckStatus.FAILED,
            ReasonCode.ROW_COUNT_OUT_OF_BOUNDS,
            id="fail_below_min",
        ),
        pytest.param(
            {"max_rows": 3},
            4,
            CheckStatus.FAILED,
            ReasonCode.ROW_COUNT_OUT_OF_BOUNDS,
            id="fail_above_max",
        ),
    ],
)
def test_evaluate_verdict_across_dialects(
    severity: Severity,
    dialect: EngineDialect,
    bounds: dict[str, int],
    row_count: int,
    expected_status: CheckStatus,
    expected_reason: ReasonCode | None,
):
    """Verify status, reason code, and row_count metric on DuckDB and Databricks."""
    runtime_context = build_runtime_context(
        MockConnection(result=(row_count,)),
        DIALECT_VIEW_NAMES[dialect],
        dialect=dialect,
    )

    result = make_check(severity, **bounds).evaluate(runtime_context)

    assert_check_outcome(result, status=expected_status, reason_code=expected_reason)
    assert result.metrics["row_count"] == row_count


# ============================================================================
# evaluate: real DuckDB data (exact boundaries, unbounded, empty table)
# ============================================================================
@pytest.mark.parametrize(
    "bounds",
    [
        pytest.param({"min_rows": 4}, id="exactly_at_min"),
        pytest.param({"max_rows": 4}, id="exactly_at_max"),
        pytest.param({}, id="unbounded"),
    ],
)
def test_passes_on_boundary_and_unbounded_cases(severity, context, bounds):
    """Pass when the seeded 4 rows sit exactly on a bound, or no bound is set."""
    result = make_check(severity, **bounds).evaluate(context)

    assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)


def test_empty_table_passes_when_min_rows_is_zero(severity, context):
    """Pass, and report 0 rows, on an empty table when zero rows are allowed."""
    context.con.execute("DELETE FROM source_data")

    result = make_check(severity, min_rows=0).evaluate(context)

    assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
    assert result.metrics["row_count"] == 0


# ============================================================================
# run_check: database misbehavior surfaces as a typed error, never a verdict
# ============================================================================
@pytest.mark.parametrize("result", [None, (None,), ("10",), (10.5,)])
def test_run_check_rejects_invalid_query_results(severity, result):
    """Raise CheckExecutionError when the query returns non-integer/None results."""
    runtime_context = build_runtime_context(
        MockConnection(result=result), "target_view"
    )

    with pytest.raises(CheckExecutionError):
        make_check(severity).run_check(runtime_context)


def test_run_check_wraps_database_error(severity):
    """Wrap driver exceptions in CheckExecutionError."""
    runtime_context = build_runtime_context(
        MockConnection(error=RuntimeError("Database failure")),
        "target_view",
    )

    with pytest.raises(CheckExecutionError):
        make_check(severity).run_check(runtime_context)
