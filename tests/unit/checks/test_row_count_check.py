"""Unit tests for SQL row-count quality checks and lifecycle outcome classification.

Verifies:
    - Construction-time validation of minimum and maximum row-count bounds.
    - Acceptance of zero, equal, and optional row-count bounds.
    - Rejection of negative, non-integer, and boolean bound values.
    - Construction from declarative RowCountCheckSpec configurations.
    - Specification type enforcement, extra-field rejection, and runtime dependency validation.
    - Pre-check validation of relation identifiers and dataset existence.
    - Revalidation of mutated row-count bounds during check execution.
    - SQL result validation and database exception handling.
    - Row-count outcome classification across supported engine dialects.
    - Passing and failing outcomes for minimum and maximum row-count violations.
    - Engine-error classification for malformed query results.
    - Real DuckDB evaluation at inclusive boundaries and with unbounded constraints.
    - Handling of empty datasets and missing dataset views.
    - Preservation of row-count metrics and lifecycle reason codes.
"""

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from datapulse.checks.builtin_checks import RowCountCheck
from datapulse.context.runtime_execution_context import EngineDialect
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
)
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.spec.specifications import PluginCheckSpec, RowCountCheckSpec
from tests.unit.unit_test_utils import (
    DIALECT_VIEW_NAMES,
    MockConnection,
    assert_check_outcome,
    build_runtime_context,
    create_view,
)

DIALECTS = list(DIALECT_VIEW_NAMES)


# ----------------------------------------------------------------------------
# Local helpers / fixtures
# ----------------------------------------------------------------------------
@pytest.fixture
def make_check(severity):
    """Factory so each test states only what it cares about."""

    def _make(
        name: str = "row_count",
        min_rows: int | None = None,
        max_rows: int | None = None,
        **kw: Any,
    ) -> RowCountCheck:
        kw.setdefault("severity", severity)
        return RowCountCheck(
            name=name,
            min_rows=min_rows,
            max_rows=max_rows,
            **kw,
        )

    return _make


def _mock_ctx(
    *,
    result: tuple[Any, ...] | None = None,
    dialect: EngineDialect = "duckdb",
    view_name: str | None = None,
    **conn_kwargs: Any,
):
    """Context over a MockConnection for scripted SQL tests."""
    conn = MockConnection(result=result, **conn_kwargs)
    ctx = build_runtime_context(
        conn,
        view_name or DIALECT_VIEW_NAMES[dialect],
        dialect=dialect,
    )
    return ctx, conn


@pytest.fixture
def seeded_ctx(con):
    """DuckDB context over a 4-row view (`target_view`)."""
    create_view(con, "SELECT * FROM (VALUES (1), (2), (3), (4)) AS source_data(id)")
    return build_runtime_context(con, "target_view", dialect="duckdb")


# ============================================================================
#  Construction & from_spec
# ============================================================================
class TestConstruction:
    @pytest.mark.parametrize(
        ("min_rows", "max_rows"),
        [
            (-1, None),
            (None, -1),
            (10, 5),
        ],
    )
    def test_rejects_invalid_bounds(self, make_check, min_rows, max_rows):
        with pytest.raises(CheckConfigurationError):
            make_check(min_rows=min_rows, max_rows=max_rows)

    @pytest.mark.parametrize(("min_rows", "max_rows"), [(5, 5), (0, 0)])
    def test_accepts_equal_and_zero_bounds(self, make_check, min_rows, max_rows):
        check = make_check(min_rows=min_rows, max_rows=max_rows)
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
    def test_rejects_non_integer_bounds(self, make_check, min_rows, max_rows):
        with pytest.raises(CheckConfigurationError):
            make_check(min_rows=min_rows, max_rows=max_rows)


class TestFromSpec:
    @staticmethod
    def _spec(**overrides: Any) -> RowCountCheckSpec:
        fields: dict[str, Any] = {
            "name": "row_count_spec",
            "severity": Severity.WARNING,
            "type": "row_count",
            "min_rows": 2,
            "max_rows": 20,
        }
        fields.update(overrides)
        return RowCountCheckSpec(**fields)

    def test_maps_supported_fields(self):
        check = RowCountCheck.from_spec(self._spec())
        assert isinstance(check, RowCountCheck)
        assert check.name == "row_count_spec"
        assert check.severity == Severity.WARNING
        assert check.min_rows == 2
        assert check.max_rows == 20

    def test_rejects_extra_fields_on_spec(self):
        with pytest.raises(ValidationError):
            RowCountCheckSpec(
                name="bad_row_count",
                type="row_count",
                unexpected_field=True,  # type: ignore[call-arg]
            )

    def test_rejects_wrong_spec_type(self):
        wrong_spec = PluginCheckSpec(name="plugin", type="custom", params={})
        with pytest.raises(TypeError, match="requires RowCountCheckSpec"):
            RowCountCheck.from_spec(wrong_spec)

    def test_rejects_unexpected_runtime_deps(self):
        with pytest.raises(TypeError, match="unexpected runtime_deps"):
            RowCountCheck.from_spec(self._spec(), extra_dep="unexpected")


# ============================================================================
#  pre_check
# ============================================================================
class TestPreCheck:
    def test_rejects_invalid_view_name(self, make_check, con):
        bad_context = build_runtime_context(
            con, 'target_view"; DROP TABLE source_data;--'
        )
        with pytest.raises(CheckConfigurationError):
            make_check().pre_check(bad_context)

    def test_rejects_missing_view(self, make_check, con):
        missing_context = build_runtime_context(con, "missing_view")
        with pytest.raises(CheckExecutionError):
            make_check().pre_check(missing_context)

    @pytest.mark.parametrize(
        ("min_rows", "max_rows"),
        [
            (True, None),
            (None, False),
            ("4", None),
            (None, 4.5),
        ],
    )
    def test_rejects_mutated_invalid_bounds_and_maps_in_evaluate(
        self, make_check, con, min_rows, max_rows
    ):
        check = make_check()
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
#  run_check (MockConnection)
# ============================================================================
class TestRunCheckErrors:
    @pytest.mark.parametrize("result", [None, (None,), ("10",), (10.5,), (True,)])
    def test_rejects_invalid_query_results(self, make_check, result):
        ctx, _ = _mock_ctx(result=result, view_name="target_view")
        with pytest.raises(CheckExecutionError):
            make_check().run_check(ctx)

    def test_wraps_database_error(self, make_check):
        ctx, _ = _mock_ctx(
            error=RuntimeError("Database failure"),
            view_name="target_view",
        )
        with pytest.raises(CheckExecutionError):
            make_check().run_check(ctx)


# ============================================================================
#  evaluate(): the lifecycle triage (status / reason across dialects & faults)
# ============================================================================
class TestEvaluateOutcomes:
    @pytest.mark.parametrize("dialect", DIALECTS)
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
    def test_verdict_across_dialects(
        self,
        make_check,
        dialect: EngineDialect,
        bounds: dict[str, int],
        row_count: int,
        expected_status: CheckStatus,
        expected_reason: ReasonCode | None,
    ):
        ctx, _ = _mock_ctx(result=(row_count,), dialect=dialect)
        result = make_check(**bounds).evaluate(ctx)

        assert_check_outcome(
            result, status=expected_status, reason_code=expected_reason
        )
        assert result.metrics["row_count"] == row_count

    @pytest.mark.parametrize("result", [None, (None,), ("10",), (10.5,), (True,)])
    def test_maps_invalid_query_result_to_engine_error(self, make_check, result):
        ctx, _ = _mock_ctx(result=result, view_name="target_view")
        result_check = make_check().evaluate(ctx)

        assert_check_outcome(
            result_check,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )


# ============================================================================
#  Real DuckDB
# ============================================================================
class TestAgainstRealDuckDB:
    @pytest.mark.parametrize(
        "bounds",
        [
            pytest.param({"min_rows": 4}, id="exactly_at_min"),
            pytest.param({"max_rows": 4}, id="exactly_at_max"),
            pytest.param({}, id="unbounded"),
        ],
    )
    def test_passes_on_boundary_and_unbounded_cases(
        self, make_check, seeded_ctx, bounds
    ):
        result = make_check(**bounds).evaluate(seeded_ctx)
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)

    def test_empty_view_passes_when_min_rows_is_zero(self, make_check, con):
        create_view(con, "SELECT id FROM (VALUES (1)) AS t(id) WHERE false")
        ctx = build_runtime_context(con, "target_view", dialect="duckdb")

        result = make_check(min_rows=0).evaluate(ctx)
        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.metrics["row_count"] == 0

    def test_maps_missing_view_to_dataset_not_found(self, make_check, con):
        ctx = build_runtime_context(con, "missing_view")
        result = make_check().evaluate(ctx)

        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.DATASET_NOT_FOUND,
        )
