"""Contract tests for binding declarative check specifications to built-in checks.

Verifies:
    - Rejection of mismatched specification types for built-in checks.
    - Rejection of non-spec inputs with descriptive type errors.
    - Rejection of unexpected runtime dependency arguments.
    - Binding of check names, severity levels, columns, and duplicate thresholds.
    - Default initialization of maximum allowed duplicates.
    - Binding of row-count bounds, including optional and unbounded configurations.
    - Acceptance of non-negative integers and rejection of negative values and booleans.
    - Acceptance of valid row-count ranges and open-ended bounds.
    - Rejection of negative row-count bounds and inverted ranges.
    - End-to-end construction and evaluation of unique-count checks.
    - Detection of duplicate values across single and composite columns.
    - End-to-end construction and evaluation of row-count checks.
    - Correct check outcomes and reason-code classification through DuckDB execution.
"""

from __future__ import annotations

from typing import Any

import pytest

from datapulse.checks.builtin_checks import RowCountCheck, UniqueCountCheck
from datapulse.core.check_validation import (
    validate_non_negative_int,
    validate_row_bounds,
)
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.spec.specifications import (
    NotNullCheckSpec,
    RowCountCheckSpec,
    UniqueCheckSpec,
)
from tests.unit.unit_test_utils import (
    assert_check_outcome,
    build_runtime_context,
)

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105


def _seed_binding_view(
    con: Any, *, table_name: str = "source_data", view_name: str = "target_view"
) -> None:
    """Seed the check-binding suite's relevant sample data."""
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


@pytest.fixture
def context(con: Any):
    """Provide the binding suite's DuckDB execution context."""
    _seed_binding_view(con)
    return build_runtime_context(con, "target_view", dialect="duckdb")


# ============================================================================
# Spec Builder Helpers
# ============================================================================


def make_unique_spec(**overrides: Any) -> UniqueCheckSpec:
    """Build a valid UniqueCheckSpec with sensible defaults and overrides."""
    defaults: dict[str, Any] = {
        "name": "unique_id_check",
        "severity": Severity.CRITICAL,
        "type": "unique",
        "columns": ("id",),
        "max_allowed_duplicates": 0,
    }
    defaults.update(overrides)
    return UniqueCheckSpec(**defaults)


def make_row_count_spec(**overrides: Any) -> RowCountCheckSpec:
    """Build a valid RowCountCheckSpec with sensible defaults and overrides."""
    defaults: dict[str, Any] = {
        "name": "row_count_check",
        "severity": Severity.CRITICAL,
        "type": "row_count",
        "min_rows": 1,
        "max_rows": 100,
    }
    defaults.update(overrides)
    return RowCountCheckSpec(**defaults)


# ============================================================================
# Type, Non-Spec, and Runtime Deps Rejection
# ============================================================================


@pytest.mark.parametrize(
    ("check_cls", "bad_input", "expected_spec_name", "expected_actual_name"),
    [
        pytest.param(
            UniqueCountCheck,
            RowCountCheckSpec(name="rc", type="row_count"),
            "UniqueCheckSpec",
            "RowCountCheckSpec",
            id="unique-check-rejects-row-count-spec",
        ),
        pytest.param(
            RowCountCheck,
            make_unique_spec(name="uq"),
            "RowCountCheckSpec",
            "UniqueCheckSpec",
            id="row-count-check-rejects-unique-spec",
        ),
        pytest.param(
            UniqueCountCheck,
            NotNullCheckSpec(name="nn", type="not_null", columns=("id",)),
            "UniqueCheckSpec",
            "NotNullCheckSpec",
            id="unique-check-rejects-not-null-spec",
        ),
        pytest.param(
            RowCountCheck,
            NotNullCheckSpec(name="nn", type="not_null", columns=("id",)),
            "RowCountCheckSpec",
            "NotNullCheckSpec",
            id="row-count-check-rejects-not-null-spec",
        ),
    ],
)
def test_from_spec_rejects_wrong_spec_type(
    check_cls: type[UniqueCountCheck] | type[RowCountCheck],
    bad_input: Any,
    expected_spec_name: str,
    expected_actual_name: str,
) -> None:
    """Reject mismatched spec types with expected and actual class names."""
    pattern = rf"{check_cls.__name__} requires {expected_spec_name}, got {expected_actual_name}\."
    with pytest.raises(TypeError, match=pattern):
        check_cls.from_spec(bad_input)


@pytest.mark.parametrize(
    ("check_cls", "non_spec", "expected_spec_name", "expected_actual_name"),
    [
        pytest.param(
            UniqueCountCheck,
            None,
            "UniqueCheckSpec",
            "NoneType",
            id="unique-check-rejects-none",
        ),
        pytest.param(
            UniqueCountCheck,
            {"name": "uq", "type": "unique", "columns": ("id",)},
            "UniqueCheckSpec",
            "dict",
            id="unique-check-rejects-dict",
        ),
        pytest.param(
            RowCountCheck,
            None,
            "RowCountCheckSpec",
            "NoneType",
            id="row-count-check-rejects-none",
        ),
        pytest.param(
            RowCountCheck,
            {"name": "rc", "type": "row_count", "min_rows": 0},
            "RowCountCheckSpec",
            "dict",
            id="row-count-check-rejects-dict",
        ),
    ],
)
def test_from_spec_rejects_non_spec_input(
    check_cls: type[UniqueCountCheck] | type[RowCountCheck],
    non_spec: Any,
    expected_spec_name: str,
    expected_actual_name: str,
) -> None:
    """Reject non-spec objects such as None or dicts with a descriptive TypeError."""
    pattern = rf"{check_cls.__name__} requires {expected_spec_name}, got {expected_actual_name}\."
    with pytest.raises(TypeError, match=pattern):
        check_cls.from_spec(non_spec)


@pytest.mark.parametrize(
    ("check_cls", "spec_factory", "extra_deps"),
    [
        pytest.param(
            UniqueCountCheck,
            make_unique_spec,
            {"schema_baseline": object(), "unused_dep": "extra"},
            id="unique-check-rejects-unexpected-runtime-deps",
        ),
        pytest.param(
            RowCountCheck,
            make_row_count_spec,
            {"schema_baseline": object(), "extra_flag": True},
            id="row-count-check-rejects-unexpected-runtime-deps",
        ),
    ],
)
def test_from_spec_rejects_unexpected_runtime_deps(
    check_cls: type[UniqueCountCheck] | type[RowCountCheck],
    spec_factory: Any,
    extra_deps: dict[str, Any],
) -> None:
    """Reject unexpected runtime_deps keyword arguments instead of silently ignoring them."""
    with pytest.raises(
        TypeError,
        match=rf"{check_cls.__name__}\.from_spec\(\) got unexpected runtime_deps",
    ):
        check_cls.from_spec(spec_factory(), **extra_deps)


# ============================================================================
# Field Binding and Defaults
# ============================================================================


def test_unique_count_check_from_spec_binds_all_fields(severity: Severity) -> None:
    """Bind name, severity, columns, and threshold from UniqueCheckSpec."""
    spec = make_unique_spec(
        name="composite_unique",
        severity=severity,
        columns=("id", "department"),
        max_allowed_duplicates=2,
    )

    check = UniqueCountCheck.from_spec(spec)

    assert check.name == "composite_unique"
    assert check.severity == severity
    assert check.columns == ("id", "department")
    assert check.max_allowed_duplicates == 2


def test_unique_count_check_from_spec_defaults_max_allowed_duplicates_to_zero() -> None:
    """Default max_allowed_duplicates to 0 when omitted from UniqueCheckSpec."""
    spec = UniqueCheckSpec(
        name="default_dups",
        type="unique",
        columns=("id",),
    )

    check = UniqueCountCheck.from_spec(spec)

    assert check.max_allowed_duplicates == 0


def test_row_count_check_from_spec_binds_fields_and_none_bounds(
    severity: Severity,
) -> None:
    """Bind name, severity, and bounds while preserving None bounds."""
    unbounded_spec = make_row_count_spec(
        name="unbounded_rows",
        severity=severity,
        min_rows=None,
        max_rows=None,
    )
    unbounded_check = RowCountCheck.from_spec(unbounded_spec)
    assert unbounded_check.name == "unbounded_rows"
    assert unbounded_check.severity == severity
    assert unbounded_check.min_rows is None
    assert unbounded_check.max_rows is None

    # Only min_rows set means max_rows stays None; only max_rows set leaves min_rows None.
    min_only_check = RowCountCheck.from_spec(
        make_row_count_spec(min_rows=1, max_rows=None)
    )
    assert min_only_check.min_rows == 1
    assert min_only_check.max_rows is None

    max_only_check = RowCountCheck.from_spec(
        make_row_count_spec(min_rows=None, max_rows=10)
    )
    assert max_only_check.min_rows is None
    assert max_only_check.max_rows == 10


# ============================================================================
# Shared Validation Helpers
# ============================================================================


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(0, 0, id="zero-is-valid"),
        pytest.param(5, 5, id="positive-int-is-valid"),
    ],
)
def test_validate_non_negative_int_accepts_valid_values(
    value: int,
    expected: int,
) -> None:
    """Accept zero and positive non-boolean integers."""
    assert (
        validate_non_negative_int(value, field_name="max_allowed_duplicates")
        == expected
    )


@pytest.mark.parametrize(
    "invalid_value",
    [
        pytest.param(-1, id="negative-int"),
        pytest.param(True, id="boolean-true-rejected"),
        pytest.param(False, id="boolean-false-rejected"),
    ],
)
def test_validate_non_negative_int_rejects_invalid_values(
    invalid_value: Any,
) -> None:
    """Reject negative integers and booleans with ValueError."""
    with pytest.raises(ValueError):
        validate_non_negative_int(invalid_value, field_name="max_allowed_duplicates")


@pytest.mark.parametrize(
    ("min_rows", "max_rows"),
    [
        pytest.param(None, None, id="both-bounds-none"),
        pytest.param(0, 0, id="equal-zero-bounds"),
        pytest.param(1, 10, id="ordered-bounds"),
        pytest.param(2, None, id="min-only-bound"),
        pytest.param(None, 2, id="max-only-bound"),
    ],
)
def test_validate_row_bounds_accepts_valid_ranges(
    min_rows: int | None,
    max_rows: int | None,
) -> None:
    """Accept valid or open-ended row count bounds."""
    validate_row_bounds(min_rows, max_rows)


@pytest.mark.parametrize(
    ("min_rows", "max_rows", "expected_pattern"),
    [
        pytest.param(-1, 5, "non-negative", id="negative-min-rows"),
        pytest.param(0, -1, "non-negative", id="negative-max-rows"),
        pytest.param(10, 5, "cannot exceed", id="inverted-bounds"),
    ],
)
def test_validate_row_bounds_rejects_invalid_ranges(
    min_rows: int | None,
    max_rows: int | None,
    expected_pattern: str,
) -> None:
    """Reject negative bounds or min_rows > max_rows with ValueError."""
    with pytest.raises(ValueError, match=expected_pattern):
        validate_row_bounds(min_rows, max_rows)


# ============================================================================
# End-to-End DuckDB Round Trips
# ============================================================================


def test_unique_count_check_round_trip_single_and_composite_columns(
    con: Any,
    context: Any,
) -> None:
    """Evaluate checks built via from_spec for unique and duplicate composite keys."""
    # Seeded context has 4 rows; (id, department) pairs are all distinct (0 duplicates).
    distinct_composite = UniqueCountCheck.from_spec(
        make_unique_spec(columns=("id", "department"), max_allowed_duplicates=0)
    )
    passed_result = distinct_composite.evaluate(context)
    assert_check_outcome(
        passed_result,
        status=CheckStatus.PASSED,
        reason_code=None,
    )

    # Insert a duplicate row on (name, department) to trigger DUPLICATES_FOUND.
    con.execute("INSERT INTO source_data VALUES (5, 'Alice', 'IT')")
    duplicate_composite = UniqueCountCheck.from_spec(
        make_unique_spec(columns=("name", "department"), max_allowed_duplicates=0)
    )
    failed_result = duplicate_composite.evaluate(context)
    assert_check_outcome(
        failed_result,
        status=CheckStatus.FAILED,
        reason_code=ReasonCode.DUPLICATES_FOUND,
    )


def test_row_count_check_round_trip(con: Any, context: Any) -> None:
    """Evaluate RowCountCheck built via from_spec against seeded DuckDB view."""
    passing_check = RowCountCheck.from_spec(
        make_row_count_spec(min_rows=1, max_rows=10)
    )
    assert_check_outcome(
        passing_check.evaluate(context),
        status=CheckStatus.PASSED,
        reason_code=None,
    )

    _seed_binding_view(con, table_name="extra_rows", view_name="large_view")
    con.execute("INSERT INTO extra_rows VALUES (5, 'Eve', 'Ops')")
    failing_check = RowCountCheck.from_spec(make_row_count_spec(min_rows=1, max_rows=4))
    large_context = build_runtime_context(con, "large_view", dialect="duckdb")
    assert_check_outcome(
        failing_check.evaluate(large_context),
        status=CheckStatus.FAILED,
        reason_code=ReasonCode.ROW_COUNT_OUT_OF_BOUNDS,
    )
