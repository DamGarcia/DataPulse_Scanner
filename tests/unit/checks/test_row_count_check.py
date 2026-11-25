"""Pin RowCountCheck: bad bounds are rejected, verdicts are right, DB faults are loud.

A row-count gate that waves through an empty load, or blocks a healthy one,
is worse than no gate. Each lifecycle stage is guarded separately:
construction, pre_check, evaluate, and run_check error handling.
"""

from typing import Any

import pytest
from pydantic import ValidationError

from datapulse.checks.builtin_checks import RowCountCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
)
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.execution.runtime_execution_context import EngineDialect
from datapulse.spec.specifications import (
    PluginCheckSpec,
    RowCountCheckSpec,
)
from tests.unit.check_test_support import (
    DIALECT_VIEW_NAMES,
    MockConnection,
    assert_check_outcome,
    build_runtime_context,
)


def _seed_row_count_view(con: Any) -> None:
    """Seed data tailored to row-count boundary tests."""
    con.execute("CREATE TABLE source_data (id INTEGER)")
    con.execute("INSERT INTO source_data VALUES (1), (2), (3), (4)")
    con.execute("CREATE VIEW target_view AS SELECT * FROM source_data")


@pytest.fixture
def context(con: Any):
    """Provide a row-count-specific DuckDB execution context."""
    _seed_row_count_view(con)
    return build_runtime_context(con, "target_view", dialect="duckdb")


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


@pytest.mark.parametrize(
    ("min_rows", "max_rows"),
    [
        (True, None),
        (None, False),
        ("4", None),
        (None, 4.5),
    ],
)
def test_rejects_non_integer_bounds(severity, min_rows, max_rows):
    """Reject booleans, strings, and floats as row-count bounds."""
    with pytest.raises(CheckConfigurationError):
        make_check(severity, min_rows=min_rows, max_rows=max_rows)


def test_row_count_spec_maps_supported_fields(severity):
    """Map RowCountCheckSpec fields through from_spec."""
    spec = RowCountCheckSpec(
        name="row_count_spec",
        severity=Severity.WARNING,
        type="row_count",
        min_rows=2,
        max_rows=20,
    )

    check = RowCountCheck.from_spec(spec)

    assert isinstance(check, RowCountCheck)
    assert check.name == "row_count_spec"
    assert check.severity == Severity.WARNING
    assert check.min_rows == 2
    assert check.max_rows == 20


def test_row_count_spec_rejects_extra_fields_and_runtime_dependencies(severity):
    """Keep RowCountCheckSpec strict and reject unsupported runtime dependencies."""
    with pytest.raises(ValidationError):
        RowCountCheckSpec(
            name="bad_row_count",
            type="row_count",
            unexpected_field=True,  # type: ignore[call-arg]
        )

    wrong_spec = PluginCheckSpec(name="plugin", type="custom", params={})
    with pytest.raises(TypeError, match="requires RowCountCheckSpec"):
        RowCountCheck.from_spec(wrong_spec)

    spec = RowCountCheckSpec(name="valid", type="row_count")
    with pytest.raises(TypeError, match="unexpected runtime_deps"):
        RowCountCheck.from_spec(spec, extra_dep="unexpected")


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


@pytest.mark.parametrize(
    ("min_rows", "max_rows"),
    [
        (True, None),
        (None, False),
        ("4", None),
        (None, 4.5),
    ],
)
def test_pre_check_rejects_mutated_invalid_bounds(severity, con, min_rows, max_rows):
    """Revalidate bounds in pre_check after post-construction mutation."""
    check = make_check(severity)
    check.min_rows = min_rows  # type: ignore[assignment]
    check.max_rows = max_rows  # type: ignore[assignment]
    ctx = build_runtime_context(con, "target_view", dialect="duckdb")

    with pytest.raises(CheckConfigurationError):
        check.pre_check(ctx)

    evaluated = check.evaluate(ctx)
    assert_check_outcome(
        evaluated,
        status=CheckStatus.ERROR,
        reason_code=ReasonCode.CONFIGURATION_INVALID,
    )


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


def test_evaluate_maps_missing_view_to_dataset_not_found(severity, con):
    """Map a missing relation into the canonical dataset-not-found lifecycle result."""
    ctx = build_runtime_context(con, "missing_view")

    result = make_check(severity).evaluate(ctx)

    assert_check_outcome(
        result,
        status=CheckStatus.ERROR,
        reason_code=ReasonCode.DATASET_NOT_FOUND,
    )


# ============================================================================
# run_check: database misbehavior surfaces as a typed error, never a verdict
# ============================================================================
@pytest.mark.parametrize("result", [None, (None,), ("10",), (10.5,), (True,)])
def test_run_check_rejects_invalid_query_results(severity, result):
    """Raise CheckExecutionError when the query returns non-integer/None results."""
    runtime_context = build_runtime_context(
        MockConnection(result=result), "target_view"
    )

    with pytest.raises(CheckExecutionError):
        make_check(severity).run_check(runtime_context)


@pytest.mark.parametrize("result", [None, (None,), ("10",), (10.5,), (True,)])
def test_evaluate_maps_invalid_query_result_to_engine_error(severity, result):
    """Map malformed run_check query output to the canonical engine-error result."""
    runtime_context = build_runtime_context(
        MockConnection(result=result),
        "target_view",
    )

    result_check = make_check(severity).evaluate(runtime_context)

    assert_check_outcome(
        result_check,
        status=CheckStatus.ERROR,
        reason_code=ReasonCode.ENGINE_ERROR,
    )


def test_run_check_wraps_database_error(severity):
    """Wrap driver exceptions in CheckExecutionError."""
    runtime_context = build_runtime_context(
        MockConnection(error=RuntimeError("Database failure")),
        "target_view",
    )

    with pytest.raises(CheckExecutionError):
        make_check(severity).run_check(runtime_context)
