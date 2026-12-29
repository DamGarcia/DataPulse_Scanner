"""Tests for pairwise Levenshtein near-match detection."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import pytest

from datapulse.checks.levenshtein_near_match import (
    LevenshteinNearMatchCheck,
    _lev_distance_with_limit,
    lev_distance,
)
from datapulse.context.runtime_execution_context import EngineDialect
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.core.events import LevenshteinNearMatchEvent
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


@pytest.fixture
def make_check(severity):
    def _make(
        columns: str | Sequence[str] = ("name",),
        max_distance: int = 3,
        max_pct_difference: float = 30.0,
        max_distinct_threshold: int = 500,
        **kw: Any,
    ) -> LevenshteinNearMatchCheck:
        kw.setdefault("severity", severity)
        return LevenshteinNearMatchCheck(
            columns=columns,
            max_distance=max_distance,
            max_pct_difference=max_pct_difference,
            max_distinct_threshold=max_distinct_threshold,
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
    counts = Counter(
        str(value).strip() for value in (values or []) if value is not None
    )
    rows = [(value, count) for value, count in counts.items()]
    conn = MockConnection(
        rows=rows,
        describe_rows=[(column,) for column in columns],
        **conn_kwargs,
    )
    ctx = build_runtime_context(
        conn,
        view_name or DIALECT_VIEW_NAMES[dialect],
        dialect=dialect,
    )
    return ctx, conn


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

    @pytest.mark.parametrize(
        ("left", "right", "limit", "expected"),
        [
            ("kitten", "sitting", 3, 3),
            ("flaw", "lawn", 1, None),
            ("cat", "catalog", 2, None),
            ("same", "same", 1, 0),
        ],
    )
    def test_bounded_distance(
        self, left: str, right: str, limit: int, expected: int | None
    ) -> None:
        assert _lev_distance_with_limit(left, right, limit) == expected


class TestConstruction:
    @pytest.mark.parametrize("bad_columns", [(), []])
    def test_rejects_empty_column_list(self, bad_columns: Sequence[str]) -> None:
        with pytest.raises(CheckConfigurationError, match="At least one"):
            LevenshteinNearMatchCheck(columns=bad_columns)

    @pytest.mark.parametrize("bad_column", ["", "   ", "\t\n"])
    def test_rejects_empty_or_whitespace_column(self, bad_column: str) -> None:
        with pytest.raises(CheckConfigurationError):
            LevenshteinNearMatchCheck(columns=(bad_column,))


class TestFromSpec:
    @staticmethod
    def _spec(**overrides: Any) -> LevenshteinNearMatchCheckSpec:
        fields: dict[str, Any] = {
            "name": "sku_typo_check",
            "type": "levenshtein_match",
            "severity": Severity.WARNING,
            "columns": ("sku", "product_name"),
            "max_distance": 3,
            "max_pct_difference": 30.0,
            "max_distinct_threshold": 500,
        }
        fields.update(overrides)
        return LevenshteinNearMatchCheckSpec(**fields)

    def test_maps_all_supported_fields(self) -> None:
        check = LevenshteinNearMatchCheck.from_spec(self._spec())
        assert check.name == "sku_typo_check"
        assert check.severity == Severity.WARNING
        assert check.columns == ("sku", "product_name")
        assert check.max_distance == 3
        assert check.max_pct_difference == 30.0
        assert check.max_distinct_threshold == 500

    def test_rejects_unexpected_runtime_deps(self) -> None:
        with pytest.raises(TypeError):
            LevenshteinNearMatchCheck.from_spec(self._spec(), extra_dep="unexpected")

    def test_rejects_wrong_spec_type(self) -> None:
        with pytest.raises(TypeError, match="requires LevenshteinNearMatchCheckSpec"):
            LevenshteinNearMatchCheck.from_spec(object())  # type: ignore[arg-type]


class TestPreCheck:
    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_missing_all_eligible_columns_raises_validation_error(
        self, make_check, dialect: EngineDialect
    ) -> None:
        ctx, _ = _mock_ctx(columns=("present_col",), dialect=dialect)
        with pytest.raises(CheckValidationError, match="missing_col"):
            make_check(columns=("missing_col",)).pre_check(ctx)

    @pytest.mark.parametrize("bad_distance", [0, -1, True, "1", 1.5])
    def test_invalid_max_distance_raises_config_error(
        self, make_check, bad_distance: Any
    ) -> None:
        ctx, _ = _mock_ctx(columns=("name",))
        with pytest.raises(
            CheckConfigurationError, match="max_distance must be a positive integer"
        ):
            make_check(max_distance=bad_distance).pre_check(ctx)

    @pytest.mark.parametrize("bad_pct", [-0.1, 100.1, True, "30"])
    def test_invalid_pct_difference_raises_config_error(
        self, make_check, bad_pct: Any
    ) -> None:
        ctx, _ = _mock_ctx(columns=("name",))
        with pytest.raises(
            CheckConfigurationError,
            match="max_pct_difference must be between 0.0 and 100.0",
        ):
            make_check(max_pct_difference=bad_pct).pre_check(ctx)

    @pytest.mark.parametrize("bad_threshold", [0, 1, -5, True, "10", 2.5])
    def test_invalid_distinct_threshold_raises_config_error(
        self, make_check, bad_threshold: Any
    ) -> None:
        ctx, _ = _mock_ctx(columns=("name",))
        with pytest.raises(CheckConfigurationError):
            make_check(max_distinct_threshold=bad_threshold).pre_check(ctx)


class TestRunCheck:
    def test_detects_near_matches_across_observed_values(self, make_check) -> None:
        ctx, conn = _mock_ctx(
            values=["Boston", " boston ", "Austin", None, "   "],
            columns=("city",),
        )
        status, reason, message, metrics = make_check(columns=("city",)).run_check(ctx)

        assert sum("GROUP BY" in query for query in conn.executed_queries) == 1
        executed_query = next(
            query for query in conn.executed_queries if "GROUP BY" in query
        )
        assert "TRIM(CAST(" in executed_query
        assert "IS NOT NULL" in executed_query
        assert status == CheckStatus.FAILED
        assert reason == ReasonCode.TYPOGRAPHICAL_NEAR_MATCH
        assert "1 near-match pair(s)" in message
        assert metrics["distinct_value_count"] == 4
        assert metrics["violating_value_count"] == 2
        assert metrics["pair_count"] == 1
        assert metrics["pairs"] == [
            {
                "field": "city",
                "value_a": "Boston",
                "value_b": "boston",
                "rows_a": 1,
                "rows_b": 1,
                "edit_distance": 1,
                "pct_difference": 16.7,
                "issue_type": "CASE/WHITESPACE",
            }
        ]

    def test_percentage_threshold_is_applied(self, make_check) -> None:
        ctx, _ = _mock_ctx(values=["cat", "bat"], columns=("name",))
        status, _, _, metrics = make_check(columns=("name",)).run_check(ctx)
        assert status == CheckStatus.PASSED
        assert metrics["pair_count"] == 0

        ctx, _ = _mock_ctx(values=["coat", "boat"], columns=("name",))
        status, _, _, metrics = make_check(columns=("name",)).run_check(ctx)
        assert status == CheckStatus.FAILED
        assert metrics["pairs"][0]["pct_difference"] == 25.0

    def test_skips_excluded_and_missing_columns(self, make_check) -> None:
        ctx, _ = _mock_ctx(values=["coat", "boat"], columns=("name", "uom"))
        status, _, _, metrics = make_check(
            columns=("name", "uom", "missing")
        ).run_check(ctx)

        assert status == CheckStatus.FAILED
        assert metrics["columns_evaluated"] == ["name"]
        assert metrics["skipped_columns"] == {
            "uom": "excluded_by_check_policy",
            "missing": "column_not_found",
        }

    def test_high_cardinality_required_column_is_incomplete(
        self, con, make_check
    ) -> None:
        create_view(
            con,
            "SELECT 'value_' || i AS name FROM range(20) AS t(i)",
        )
        ctx = build_runtime_context(con, "target_view")

        result = make_check(columns=("name",), max_distinct_threshold=5).evaluate(ctx)

        assert result.status is CheckStatus.ERROR
        assert "name" in result.message
        assert result.metrics["error_details"]["column"] == "name"
        assert result.metrics["error_details"]["max_distinct_threshold"] == 5
        assert result.metrics["error_details"]["distinct_count_at_least"] == 6

    def test_incomplete_column_preserves_prior_findings(self, con, make_check) -> None:
        create_view(
            con,
            "SELECT CASE WHEN i % 2 = 0 THEN 'coat' ELSE 'boat' END AS name, "
            "'value_' || i AS code FROM range(6) AS t(i)",
        )
        ctx = build_runtime_context(con, "target_view")

        result = make_check(
            columns=("name", "code"), max_distinct_threshold=5
        ).evaluate(ctx)

        assert result.status is CheckStatus.ERROR
        details = result.metrics["error_details"]
        assert details["column"] == "code"
        assert details["columns_evaluated"] == ["name"]
        assert details["pair_count"] == 1
        assert details["pairs"][0]["field"] == "name"

    def test_filters_common_numeric_suffix_variants(self, make_check) -> None:
        values = ["INV-1"] * 51 + ["INV-2"] * 51
        ctx, _ = _mock_ctx(values=values, columns=("code",))
        status, _, _, metrics = make_check(columns=("code",)).run_check(ctx)

        assert status == CheckStatus.PASSED
        assert metrics["filtered_numeric_suffix_pair_count"] == 1
        assert metrics["pair_count"] == 0

    def test_keeps_numeric_suffix_pair_when_not_common(self, make_check) -> None:
        values = ["INV-1"] * 50 + ["INV-2"] * 50
        ctx, _ = _mock_ctx(values=values, columns=("code",))
        status, _, _, metrics = make_check(columns=("code",)).run_check(ctx)

        assert status == CheckStatus.FAILED
        assert metrics["filtered_numeric_suffix_pair_count"] == 0
        assert metrics["pairs"][0]["issue_type"] == "NUMERIC SUFFIX"

    def test_caps_reported_pairs_but_counts_all(self, make_check) -> None:
        values = [f"prefix_{index:02d}" for index in range(25)]
        ctx, _ = _mock_ctx(values=values, columns=("name",))
        status, reason, _, metrics = make_check(columns=("name",)).run_check(ctx)

        assert status == CheckStatus.FAILED
        assert reason == ReasonCode.TYPOGRAPHICAL_NEAR_MATCH
        assert metrics["pair_count"] > LevenshteinNearMatchCheck.MAX_REPORTED_PAIRS
        assert len(metrics["pairs"]) == LevenshteinNearMatchCheck.MAX_REPORTED_PAIRS
        assert metrics["pairs_truncated"] is True


class TestRunCheckErrors:
    def test_wraps_sql_execution_failure_with_cause(self, make_check) -> None:
        boom = RuntimeError("Database connection failed")
        ctx, _ = _mock_ctx(columns=("name",), run_error=boom)
        with pytest.raises(
            CheckExecutionError,
            match="Failed to execute grouped distinct-values query",
        ) as exc_info:
            make_check(columns=("name",)).run_check(ctx)

        assert exc_info.value.__cause__ is boom


class TestEvaluateOutcomes:
    def test_all_columns_mode_honors_exclusions(self) -> None:
        ctx, _ = _mock_ctx(columns=("name", "excluded"), values=["alpha"])
        spec = LevenshteinNearMatchCheckSpec(
            name="near_match_all",
            type="levenshtein_match",
            exclude_columns=("excluded",),
        )

        result = LevenshteinNearMatchCheck.from_spec(spec).evaluate(ctx)

        assert result.metrics["columns_evaluated"] == ["name"]

    def test_excluding_all_columns_is_configuration_error(self) -> None:
        ctx, _ = _mock_ctx(columns=("name",))
        check = LevenshteinNearMatchCheck(exclude_columns=("name",))

        result = check.evaluate(ctx)

        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )

    def test_missing_configured_columns_fail_before_data_query(
        self, make_check
    ) -> None:
        ctx, con = _mock_ctx(columns=("name",), values=["alpha"])

        result = make_check(columns=("name", "missing_a", "missing_b")).evaluate(ctx)

        assert_check_outcome(
            result, status=CheckStatus.FAILED, reason_code=ReasonCode.COLUMN_MISSING
        )
        assert result.metrics["error_details"]["missing_columns"] == [
            "missing_a",
            "missing_b",
        ]
        assert result.metrics["error_details"]["available_columns"] == ["name"]
        assert len(con.executed_queries) == 1
        assert con.executed_queries[0].startswith("PRAGMA")

    def test_maps_execution_error_to_engine_error(self, make_check) -> None:
        ctx, _ = _mock_ctx(
            columns=("name",), run_error=RuntimeError("Database connection failed")
        )
        assert_check_outcome(
            make_check(name="sql_execution_check", columns=("name",)).evaluate(ctx),
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )

    def test_maps_invalid_config_to_configuration_invalid(self, make_check) -> None:
        ctx, _ = _mock_ctx(columns=("name",))
        result = make_check(
            name="bad_config_check", columns=("name",), max_distance=0
        ).evaluate(ctx)
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )

    def test_maps_missing_columns_to_column_missing(self, make_check) -> None:
        ctx, _ = _mock_ctx(columns=("present_col",))
        assert_check_outcome(
            make_check(columns=("absent_col",)).evaluate(ctx),
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.COLUMN_MISSING,
        )

    def test_end_to_end_emits_lifecycle_events(
        self, make_check, caplog: pytest.LogCaptureFixture
    ) -> None:
        ctx, _ = _mock_ctx(columns=("name",), values=["alpa", "alpha", "omega"])
        check = make_check(name="name_check", columns=("name",))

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


class TestAgainstRealDuckDB:
    def test_detects_near_match_on_real_view(self, con, make_check) -> None:
        create_view(
            con,
            "SELECT * FROM (VALUES ('alpa'), ('alpha'), ('omega')) AS t(name)",
        )
        ctx = build_runtime_context(con, "target_view")
        result = make_check(name="duckdb_name_check", columns=("name",)).evaluate(ctx)

        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.TYPOGRAPHICAL_NEAR_MATCH,
        )
        assert result.metrics["pair_count"] == 1

    def test_scans_each_column_and_returns_request_ids(self, con, make_check) -> None:
        create_view(
            con,
            """
            SELECT * FROM (VALUES
                ('request-1', 'coat', 'cat'),
                ('request-2', 'boat', 'bat')
            ) AS t(request_id, name, code)
            """,
        )
        ctx = build_runtime_context(con, "target_view")
        result = make_check(columns=("name", "code")).evaluate(ctx)

        assert result.metrics["columns_evaluated"] == ["name", "code"]
        assert result.metrics["pair_count"] == 1
        assert result.metrics["pairs"][0]["field"] == "name"
        assert result.metrics["pairs"][0]["request_ids"] == [
            "request-1",
            "request-2",
        ]
