"""Unit tests for Levenshtein near-match detection and quality gate lifecycle behavior.

Verifies:
    - Levenshtein distance calculations across empty, identical, and differing strings.
    - Rejection of empty and whitespace-only column names.
    - Construction from declarative specifications and supported field mapping.
    - Rejection of incorrect specification types and unexpected runtime dependencies.
    - Pre-check validation of column availability across supported SQL dialects.
    - Validation of reference values, edit-distance limits, and violation-ratio bounds.
    - Validation of distinct-value cardinality thresholds and parameter types.
    - SQL pushdown generation for distinct-value retrieval and null/blank filtering.
    - Near-match detection, edit-distance reporting, and violation-ratio calculations.
    - Inclusive violation-ratio threshold behavior and successful checks without near matches.
    - Numeric variant exclusion and length-based comparison pruning.
    - Oversized string handling and comparison-count optimization.
    - Capping of reported near-match pairs at the configured maximum.
    - Cardinality-limit enforcement and SQL execution error wrapping.
    - Preservation of underlying exceptions as execution error causes.
    - Lifecycle mapping of execution, configuration, and missing-column errors.
    - Evaluation outcome classification and lifecycle event emission.
    - End-to-end near-match detection against a real DuckDB view.
"""

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring,missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from datapulse.checks.levenshtein_near_match import (
    LevenshteinNearMatchCheck,
    lev_distance,
)
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.core.events import LevenshteinNearMatchEvent
from datapulse.execution.runtime_execution_context import EngineDialect
from datapulse.spec.specifications import LevenshteinNearMatchCheckSpec
from tests.unit.unit_test_utils import (
    DIALECT_VIEW_NAMES,
    MockConnection,
    assert_check_outcome,
    build_runtime_context,
    create_view,
)

DIALECTS = list(DIALECT_VIEW_NAMES)
DEFAULT_COLUMNS = ("name", "city", "code", "txt", "id_str", "ch")


# ----------------------------------------------------------------------------
# Local helpers / fixtures
# ----------------------------------------------------------------------------
@pytest.fixture
def make_check(severity):
    """Factory so each test states only what it cares about."""

    def _make(
        column: str = "name",
        reference_values: Sequence[str] = ("alpha",),
        max_distance: int = 1,
        max_violation_ratio: float = 0.0,
        **kw: Any,
    ) -> LevenshteinNearMatchCheck:
        kw.setdefault("severity", severity)
        return LevenshteinNearMatchCheck(
            column=column,
            reference_values=reference_values,
            max_distance=max_distance,
            max_violation_ratio=max_violation_ratio,
            **kw,
        )

    return _make


def _mock_ctx(
    *,
    values: list[Any] | None = None,
    columns: tuple[str, ...] = DEFAULT_COLUMNS,
    dialect: EngineDialect = "duckdb",
    view_name: str | None = None,
    **conn_kwargs: Any,
):
    """Context over a MockConnection whose DESCRIBE reports `columns`."""
    rows = [(v,) for v in values] if values is not None else []
    conn = MockConnection(
        rows=rows,
        describe_rows=[(c,) for c in columns],
        **conn_kwargs,
    )
    ctx = build_runtime_context(
        conn,
        view_name or DIALECT_VIEW_NAMES[dialect],
        dialect=dialect,
    )
    return ctx, conn


# ============================================================================
#  Pure helpers
# ============================================================================
class TestLevDistance:
    @pytest.mark.parametrize(
        ("left", "right", "expected"),
        [
            ("", "", 0),
            ("abc", "abc", 0),
            ("", "abc", 3),
            ("abc", "", 3),
            ("kitten", "sitting", 3),
            ("flaw", "lawn", 2),
            ("ab", "abcdef", 4),
        ],
    )
    def test_exact_cases(self, left: str, right: str, expected: int) -> None:
        assert lev_distance(left, right) == expected


# ============================================================================
#  Construction & from_spec
# ============================================================================
class TestConstruction:
    @pytest.mark.parametrize("bad_col", ["", "   ", "\t\n"])
    def test_rejects_empty_or_whitespace_column(self, bad_col: str) -> None:
        with pytest.raises(
            CheckConfigurationError
        ):
            LevenshteinNearMatchCheck(column=bad_col, reference_values=("alpha",))


class TestFromSpec:
    @staticmethod
    def _spec(**overrides: Any) -> LevenshteinNearMatchCheckSpec:
        fields: dict[str, Any] = {
            "name": "sku_typo_check",
            "type": "levenshtein_match",
            "severity": Severity.WARNING,
            "column": "sku",
            "reference_values": ("WIDGET-A", "WIDGET-B"),
            "max_distance": 2,
            "max_violation_ratio": 0.25,
        }
        fields.update(overrides)
        return LevenshteinNearMatchCheckSpec(**fields)

    def test_maps_all_supported_fields(self) -> None:
        check = LevenshteinNearMatchCheck.from_spec(self._spec())
        assert check.name == "sku_typo_check"
        assert check.severity == Severity.WARNING
        assert check.column == "sku"
        assert check.reference_values == ("WIDGET-A", "WIDGET-B")
        assert check.max_distance == 2
        assert check.max_violation_ratio == 0.25

    def test_rejects_unexpected_runtime_deps(self) -> None:
        with pytest.raises(TypeError):
            LevenshteinNearMatchCheck.from_spec(self._spec(), extra_dep="unexpected")

    def test_rejects_wrong_spec_type(self) -> None:
        with pytest.raises(TypeError, match="requires LevenshteinNearMatchCheckSpec"):
            LevenshteinNearMatchCheck.from_spec(object())  # type: ignore[arg-type]


# ============================================================================
#  pre_check
# ============================================================================
class TestPreCheck:
    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_missing_column_raises_validation_error(
        self, make_check, dialect: EngineDialect
    ) -> None:
        ctx, _ = _mock_ctx(columns=("present_col",), dialect=dialect)
        with pytest.raises(CheckValidationError, match="missing_col"):
            make_check(column="missing_col").pre_check(ctx)

    @pytest.mark.parametrize("bad_refs", [(), ("", "   ")])
    def test_empty_reference_values_raises_config_error(
        self, make_check, bad_refs: tuple[str, ...]
    ) -> None:
        ctx, _ = _mock_ctx(columns=("col",))
        with pytest.raises(CheckConfigurationError, match="reference_values"):
            make_check(column="col", reference_values=bad_refs).pre_check(ctx)

    @pytest.mark.parametrize("bad_distance", [0, -1, True, "1", 1.5])
    def test_invalid_max_distance_raises_config_error(
        self, make_check, bad_distance: Any
    ) -> None:
        ctx, _ = _mock_ctx(columns=("col",))
        with pytest.raises(
            CheckConfigurationError, match="max_distance must be a positive integer"
        ):
            make_check(column="col", max_distance=bad_distance).pre_check(ctx)

    @pytest.mark.parametrize("bad_ratio", [-0.1, 1.1, True, "0.5"])
    def test_invalid_max_violation_ratio_raises_config_error(
        self, make_check, bad_ratio: Any
    ) -> None:
        ctx, _ = _mock_ctx(columns=("col",))
        with pytest.raises(
            CheckConfigurationError,
            match="max_violation_ratio must be between 0.0 and 1.0",
        ):
            make_check(column="col", max_violation_ratio=bad_ratio).pre_check(ctx)

    @pytest.mark.parametrize("bad_threshold", [0, 1])
    def test_rejects_distinct_threshold_below_minimum(
        self, make_check, bad_threshold: int
    ) -> None:
        ctx, _ = _mock_ctx(columns=("col",))
        with pytest.raises(
            CheckConfigurationError,
            match="max_distinct_threshold must be greater than 1",
        ):
            make_check(column="col", max_distinct_threshold=bad_threshold).pre_check(
                ctx
            )

    @pytest.mark.parametrize("bad_threshold", [-5, True, "10", 2.5])
    def test_rejects_invalid_distinct_threshold_types(
        self, make_check, bad_threshold: Any
    ) -> None:
        ctx, _ = _mock_ctx(columns=("col",))
        with pytest.raises(CheckConfigurationError):
            make_check(column="col", max_distinct_threshold=bad_threshold).pre_check(
                ctx
            )


# ============================================================================
#  run_check (MockConnection)
# ============================================================================
class TestRunCheckQueryAndMatching:
    def test_detects_near_matches_and_builds_pushdown_sql(self, make_check) -> None:
        ctx, conn = _mock_ctx(values=["Boston", " boston ", "Austin", None, "   "])
        check = make_check(
            column="city",
            reference_values=("Boston", "Austin"),
            max_distance=1,
            max_violation_ratio=0.0,
        )
        status, reason, message, metrics = check.run_check(ctx)

        assert len(conn.executed_queries) == 1
        executed_query = conn.executed_queries[0]
        assert "SELECT DISTINCT" in executed_query
        assert "CAST(" in executed_query
        assert "IS NOT NULL" in executed_query
        assert "TRIM(" in executed_query

        assert status == CheckStatus.FAILED
        assert reason == ReasonCode.TYPOGRAPHICAL_NEAR_MATCH
        assert "1 near-match pair(s)" in message
        assert metrics["distinct_count"] == 3
        assert metrics["violating_value_count"] == 1
        assert metrics["violation_ratio"] == pytest.approx(1 / 3, abs=1e-4)
        assert metrics["pair_count"] == 1
        assert metrics["pairs"] == [
            {"source": "boston", "target": "Boston", "edit_distance": 1}
        ]

    def test_passes_within_violation_ratio_threshold(self, make_check) -> None:
        ctx, _ = _mock_ctx(values=["alpha", "alpa", "beta", "gamma"])
        check = make_check(
            column="name",
            reference_values=("alpha", "beta", "gamma"),
            max_distance=1,
            max_violation_ratio=0.25,
        )
        status, reason, message, metrics = check.run_check(ctx)

        assert status == CheckStatus.PASSED
        assert reason is None
        assert "within threshold" in message
        assert metrics["violating_value_count"] == 1
        assert metrics["violation_ratio"] == 0.25
        assert metrics["pair_count"] == 1

    def test_passes_when_no_near_matches(self, make_check) -> None:
        ctx, _ = _mock_ctx(
            columns=("dept",), values=["Engineering", "Finance", "Marketing", "Legal"]
        )
        check = make_check(
            column="dept",
            reference_values=("Engineering", "Finance", "Marketing", "Legal"),
            max_distance=1,
        )
        status, reason, message, metrics = check.run_check(ctx)

        assert status == CheckStatus.PASSED
        assert reason is None
        assert "within threshold" in message
        assert metrics["pair_count"] == 0
        assert metrics["violation_ratio"] == 0.0

    def test_skips_numeric_variants(self, make_check) -> None:
        ctx, _ = _mock_ctx(values=["INV-2", "F0O"])
        check = make_check(
            column="code",
            reference_values=("INV-1", "FOO"),
            max_distance=1,
        )
        status, reason, _, metrics = check.run_check(ctx)

        assert status == CheckStatus.FAILED
        assert reason == ReasonCode.TYPOGRAPHICAL_NEAR_MATCH
        assert metrics["skipped_numeric"] >= 1
        assert metrics["violating_value_count"] == 1
        assert {
            "source": "F0O",
            "target": "FOO",
            "edit_distance": 1,
        } in metrics["pairs"]

    def test_prunes_length_diff_and_oversized_strings(self, make_check) -> None:
        long_candidate = "x" * (LevenshteinNearMatchCheck.MAX_VALUE_LENGTH + 1)
        ctx, _ = _mock_ctx(values=["catalog", long_candidate])
        check = make_check(
            column="txt",
            reference_values=("cat",),
            max_distance=1,
        )
        status, reason, _, metrics = check.run_check(ctx)

        assert status == CheckStatus.PASSED
        assert reason is None
        assert metrics["skipped_length"] > 0
        assert metrics["comparisons_performed"] == 0

    def test_caps_reported_pairs_at_max_reported_pairs(self, make_check) -> None:
        candidates = [f"prefix_{i:02d}" for i in range(25)]
        refs = tuple(f"prefix_{i:02d}_x" for i in range(25))
        ctx, _ = _mock_ctx(values=candidates)
        check = make_check(
            column="ch",
            reference_values=refs,
            max_distance=2,
            max_violation_ratio=0.0,
        )
        status, reason, _, metrics = check.run_check(ctx)

        assert status == CheckStatus.FAILED
        assert reason == ReasonCode.TYPOGRAPHICAL_NEAR_MATCH
        assert metrics["pair_count"] == 25
        assert len(metrics["pairs"]) == LevenshteinNearMatchCheck.MAX_REPORTED_PAIRS


class TestRunCheckErrors:
    def test_exceeds_cardinality_threshold(self, make_check) -> None:
        ctx, _ = _mock_ctx(values=[f"item_{i}" for i in range(6)])
        check = make_check(
            column="id_str",
            reference_values=("item_0",),
            max_distinct_threshold=5,
        )
        with pytest.raises(
            CheckExecutionError,
            match=r"Cardinality \(6\) exceeds limit \(5\)",
        ):
            check.run_check(ctx)

    def test_wraps_sql_execution_failure_with_cause(self, make_check) -> None:
        boom = RuntimeError("Database connection failed")
        ctx, _ = _mock_ctx(columns=("name",), run_error=boom)
        check = make_check(column="name", reference_values=("alpha",))

        with pytest.raises(
            CheckExecutionError,
            match="Failed to execute distinct values query",
        ) as exc_info:
            check.run_check(ctx)

        assert exc_info.value.__cause__ is boom


# ============================================================================
#  evaluate(): the lifecycle triage (status / reason / events)
# ============================================================================
class TestEvaluateOutcomes:
    def test_maps_execution_error_to_engine_error(self, make_check) -> None:
        ctx, _ = _mock_ctx(
            columns=("name",), run_error=RuntimeError("Database connection failed")
        )
        check = make_check(
            name="sql_execution_check",
            column="name",
            reference_values=("alpha",),
        )
        assert_check_outcome(
            check.evaluate(ctx),
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )

    def test_maps_invalid_config_to_configuration_invalid(self, make_check) -> None:
        ctx, _ = _mock_ctx(columns=("name",))
        check = make_check(
            name="bad_config_check",
            column="name",
            reference_values=("alpha",),
            max_distance=0,
        )
        assert_check_outcome(
            check.evaluate(ctx),
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )

    def test_maps_missing_column_to_column_missing(self, make_check) -> None:
        ctx, _ = _mock_ctx(columns=("present_col",))
        check = make_check(
            name="missing_col_check",
            column="absent_col",
            reference_values=("alpha",),
        )
        assert_check_outcome(
            check.evaluate(ctx),
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.COLUMN_MISSING,
        )

    def test_end_to_end_emits_lifecycle_events(
        self, make_check, caplog: pytest.LogCaptureFixture
    ) -> None:
        ctx, _ = _mock_ctx(columns=("name",), values=["alpa", "omega"])
        check = make_check(
            name="name_check",
            column="name",
            reference_values=("alpha", "omega"),
            max_distance=1,
            max_violation_ratio=0.0,
        )

        with caplog.at_level("INFO"):
            result = check.evaluate(ctx)

        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.TYPOGRAPHICAL_NEAR_MATCH,
        )
        assert result.metrics["pair_count"] == 1
        assert LevenshteinNearMatchEvent.EVALUATION_STARTED in caplog.text
        assert LevenshteinNearMatchEvent.EVALUATION_COMPLETED in caplog.text


# ============================================================================
#  Real DuckDB
# ============================================================================
class TestAgainstRealDuckDB:
    def test_detects_near_match_on_real_view(self, con, make_check) -> None:
        create_view(con, "SELECT * FROM (VALUES ('alpa'), ('omega')) AS t(name)")
        ctx = build_runtime_context(con, "target_view")
        check = make_check(
            name="duckdb_name_check",
            column="name",
            reference_values=("alpha", "omega"),
            max_distance=1,
            max_violation_ratio=0.0,
        )
        result = check.evaluate(ctx)
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.TYPOGRAPHICAL_NEAR_MATCH,
        )
