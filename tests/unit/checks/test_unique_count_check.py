"""Pin UniqueCountCheck: bad config is rejected, verdicts are right, DB faults are loud.

A uniqueness check that passes duplicates (or fails clean data) silently
corrupts the quality gate, so each lifecycle stage is guarded separately:
construction, pre_check, evaluate, and run_check error handling.
"""

from typing import Any

import pytest

from datapulse.checks.builtin_checks import UniqueCountCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.execution.runtime_execution_context import EngineDialect
from tests.unit.check_test_support import (
    DIALECT_VIEW_NAMES,
    MockConnection,
    assert_check_outcome,
    build_runtime_context,
)


def make_check(severity: Severity, **overrides: Any) -> UniqueCountCheck:
    """Build a UniqueCountCheck on column `id`, overriding only what a test cares about."""
    kwargs: dict[str, Any] = {
        "name": "unique_id",
        "severity": severity,
        "columns": ("id",),
    }
    kwargs.update(overrides)
    return UniqueCountCheck(**kwargs)


# ============================================================================
# Construction: configuration is validated before any query can run
# ============================================================================
def test_rejects_empty_columns(severity):
    """Reject empty column tuples."""
    with pytest.raises(CheckConfigurationError):
        make_check(severity, columns=())


@pytest.mark.parametrize(
    "columns",
    [
        ("",),
        (" ",),
        ("\t",),
        ("id", ""),
        ("id", "   "),
    ],
)
def test_rejects_blank_column_names(severity, columns):
    """Reject blank or empty column names."""
    with pytest.raises(CheckConfigurationError):
        make_check(severity, columns=columns)


def test_rejects_negative_duplicate_threshold(severity):
    """Reject a negative max_allowed_duplicates."""
    with pytest.raises(CheckConfigurationError):
        make_check(severity, max_allowed_duplicates=-1)


def test_strips_whitespace_from_column_names(severity):
    """Normalize surrounding whitespace on otherwise valid column names."""
    check = make_check(severity, columns=(" id ", " name "))

    assert check.column == ("id", "name")


# ============================================================================
# pre_check: the dataset must be safe and compatible before the check runs
# ============================================================================
def test_pre_check_rejects_sql_injection_in_column_name(severity, context):
    """Reject injection attempts in a column name."""
    check = make_check(severity, columns=('id"; DROP TABLE source_data;--',))

    with pytest.raises(CheckConfigurationError):
        check.pre_check(context)

    # Table must survive: proves the payload was rejected before any SQL ran,
    # not merely that an exception happened to be raised afterwards.
    row = context.con.execute("SELECT COUNT(*) FROM source_data").fetchone()
    assert row is not None and row[0] == 4


def test_pre_check_rejects_missing_column(severity, context):
    """Reject a well-formed column name that the view does not contain."""
    check = make_check(severity, name="unique_missing", columns=("missing_column",))

    with pytest.raises(CheckValidationError):
        check.pre_check(context)


def test_pre_check_rejects_invalid_view_name(severity, con):
    """Reject a malformed view identifier."""
    bad_context = build_runtime_context(con, 'target_view"; DROP TABLE source_data;--')

    with pytest.raises(CheckConfigurationError):
        make_check(severity).pre_check(bad_context)


# ============================================================================
# evaluate: verdicts on both SQL dialects (scripted query results)
# ============================================================================
@pytest.mark.parametrize("dialect", ["duckdb", "databricks"])
@pytest.mark.parametrize(
    ("max_allowed_duplicates", "duplicate_count", "expected_status", "expected_reason"),
    [
        pytest.param(0, 0, CheckStatus.PASSED, None, id="pass_zero_dups"),
        pytest.param(
            0, 1, CheckStatus.FAILED, ReasonCode.DUPLICATES_FOUND, id="fail_dups_found"
        ),
        pytest.param(2, 2, CheckStatus.PASSED, None, id="pass_at_threshold"),
    ],
)
def test_evaluate_verdict_across_dialects(
    severity: Severity,
    dialect: EngineDialect,
    max_allowed_duplicates: int,
    duplicate_count: int,
    expected_status: CheckStatus,
    expected_reason: ReasonCode | None,
):
    """Verify status, reason code, and duplicate_count metric on DuckDB and Databricks."""
    check = make_check(severity, max_allowed_duplicates=max_allowed_duplicates)
    runtime_context = build_runtime_context(
        MockConnection(result=(duplicate_count,)),
        DIALECT_VIEW_NAMES[dialect],
        dialect=dialect,
    )

    result = check.evaluate(runtime_context)

    assert_check_outcome(result, status=expected_status, reason_code=expected_reason)
    assert result.metrics["duplicate_count"] == duplicate_count


# ============================================================================
# evaluate: real DuckDB data (composite keys, empty dataset)
# ============================================================================
@pytest.fixture
def composite_check(severity):
    """Uniqueness over the (name, department) pair rather than a single column."""
    return make_check(
        severity, name="unique_name_department", columns=("name", "department")
    )


def test_composite_columns_pass_when_pairs_are_unique(composite_check, context):
    """Pass when every (name, department) pair is distinct."""
    assert_check_outcome(
        composite_check.evaluate(context),
        status=CheckStatus.PASSED,
        reason_code=None,
    )


def test_composite_columns_fail_when_a_pair_repeats(composite_check, context):
    """Fail and count the duplicate when a (name, department) pair repeats."""
    context.con.execute("INSERT INTO source_data VALUES (5, 'Alice', 'IT')")

    result = composite_check.evaluate(context)

    assert_check_outcome(
        result, status=CheckStatus.FAILED, reason_code=ReasonCode.DUPLICATES_FOUND
    )
    assert result.metrics["duplicate_count"] == 1


def test_empty_dataset_passes_with_zero_duplicates(composite_check, context):
    """Pass, not error, when the dataset has no rows."""
    context.con.execute("DELETE FROM source_data")

    result = composite_check.evaluate(context)

    assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
    assert result.metrics["duplicate_count"] == 0


# ============================================================================
# run_check: database misbehavior surfaces as a typed error, never a verdict
# ============================================================================
@pytest.mark.parametrize("result", [None, (None,), ("5",), (5.5,)])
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
