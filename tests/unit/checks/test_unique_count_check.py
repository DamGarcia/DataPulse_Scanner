"""Unit tests for SQL unique-count checks, duplicate thresholds, and lifecycle outcome classification.

Verifies:
    - Construction-time validation of configured columns and duplicate thresholds.
    - Rejection of empty, blank, and invalid duplicate-count configurations.
    - Strict integer threshold enforcement, including boolean and numeric type rejection.
    - Column-name whitespace normalization and immutable input copying behavior.
    - Construction from declarative UniqueCheckSpec configurations.
    - Specification type enforcement and rejection of unexpected runtime dependencies.
    - Successful specification binding and end-to-end evaluation.
    - Pre-check validation of SQL identifiers and relation names.
    - Protection against SQL injection through configured column names.
    - Detection of missing columns and rejection of mutated invalid column configurations.
    - Revalidation of mutated duplicate thresholds during pre-check execution.
    - Configuration error classification for invalid runtime configuration.
    - Direct run-check status, reason, message, and metric contracts.
    - Duplicate detection and inclusive maximum-duplicate threshold behavior.
    - Post-check enrichment of result metrics with checked-column count and dialect.
    - Rejection of invalid post-check return values and engine-error classification.
    - Validation of malformed query results, including null, non-integer, boolean, and negative counts.
    - Database exception wrapping through CheckExecutionError.
    - Passing and failing outcome classification across DuckDB and Databricks dialects.
    - Dialect and duplicate-count metric propagation during evaluation.
    - Missing-column, missing-view, and database-failure lifecycle outcome mapping.
    - Engine-error classification for malformed aggregate query results.
    - End-to-end DuckDB evaluation of unique composite keys and repeated key pairs.
    - SQL DISTINCT behavior for repeated NULL-containing composite tuples.
    - Empty dataset handling with zero duplicate counts.
"""

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring,missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

from __future__ import annotations

from typing import Any

import pytest

from datapulse.checks.builtin_checks import UniqueCountCheck
from datapulse.context.runtime_execution_context import EngineDialect
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.spec.specifications import RowCountCheckSpec, UniqueCheckSpec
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
        name: str = "unique_id",
        columns: tuple[str, ...] | str = ("id",),
        max_allowed_duplicates: int = 0,
        **kw: Any,
    ) -> UniqueCountCheck:
        kw.setdefault("severity", severity)
        if isinstance(columns, str):
            columns = (columns,)
        return UniqueCountCheck(
            name=name,
            columns=columns,
            max_allowed_duplicates=max_allowed_duplicates,
            **kw,
        )

    return _make


def _mock_ctx(
    *,
    result: tuple[Any, ...] | None = None,
    columns: tuple[str, ...] = ("id",),
    dialect: EngineDialect = "duckdb",
    view_name: str | None = None,
    **conn_kwargs: Any,
):
    """Context over a MockConnection whose DESCRIBE reports `columns`."""
    conn = MockConnection(
        result=result,
        describe_rows=[(c,) for c in columns],
        **conn_kwargs,
    )
    ctx = build_runtime_context(
        conn,
        view_name or DIALECT_VIEW_NAMES[dialect],
        dialect=dialect,
    )
    return ctx, conn


@pytest.fixture
def seeded_ctx(con):
    """DuckDB context over a 4-row view (`target_view`) with single & composite keys."""
    create_view(
        con,
        """
        SELECT * FROM (
            VALUES
                (1, 'Alice', 'IT'),
                (2, 'Bob', 'HR'),
                (3, 'Charlie', 'IT'),
                (4, 'David', 'Finance')
        ) AS source_data(id, name, department)
        """,
    )
    return build_runtime_context(con, "target_view", dialect="duckdb")


@pytest.fixture
def composite_check(make_check):
    """Uniqueness over the (name, department) pair rather than a single column."""
    return make_check(name="unique_name_department", columns=("name", "department"))


# ============================================================================
#  Construction & from_spec
# ============================================================================
class TestConstruction:
    def test_rejects_empty_columns(self, make_check):
        with pytest.raises(CheckConfigurationError):
            make_check(columns=())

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
    def test_rejects_blank_column_names(self, make_check, columns):
        with pytest.raises(CheckConfigurationError):
            make_check(columns=columns)

    def test_rejects_negative_duplicate_threshold(self, make_check):
        with pytest.raises(CheckConfigurationError):
            make_check(max_allowed_duplicates=-1)

    @pytest.mark.parametrize(
        "max_allowed_duplicates",
        [True, False, 1.5, "2"],
    )
    def test_rejects_non_integer_duplicate_threshold(
        self, make_check, max_allowed_duplicates
    ):
        with pytest.raises(CheckConfigurationError):
            make_check(max_allowed_duplicates=max_allowed_duplicates)

    def test_strips_whitespace_from_column_names(self, make_check):
        check = make_check(columns=(" id ", " name "))
        assert check.columns == ("id", "name")


class TestFromSpec:
    def test_binds_fields_and_evaluates(self, seeded_ctx):
        spec = UniqueCheckSpec(
            name="unique_id_spec",
            type="unique",
            severity=Severity.CRITICAL,
            columns=("id",),
            max_allowed_duplicates=1,
        )
        check = UniqueCountCheck.from_spec(spec)

        assert check.name == "unique_id_spec"
        assert check.severity == Severity.CRITICAL
        assert check.columns == ("id",)
        assert check.max_allowed_duplicates == 1
        assert_check_outcome(
            check.evaluate(seeded_ctx),
            status=CheckStatus.PASSED,
            reason_code=None,
        )

    def test_rejects_wrong_spec_type(self, severity):
        wrong_spec = RowCountCheckSpec(
            name="row_count", type="row_count", severity=severity, min_rows=1
        )
        with pytest.raises(TypeError):
            UniqueCountCheck.from_spec(wrong_spec)

    def test_rejects_unexpected_runtime_deps(self, severity):
        spec = UniqueCheckSpec(
            name="unique_id", type="unique", severity=severity, columns=("id",)
        )
        with pytest.raises(TypeError):
            UniqueCountCheck.from_spec(spec, unexpected_dep=object())


# ============================================================================
#  pre_check
# ============================================================================
class TestPreCheck:
    def test_rejects_sql_injection_in_column_name(self, con, make_check):
        create_view(con, "SELECT 1 AS id", view_name="source_data")
        ctx = build_runtime_context(con, "source_data")

        with pytest.raises(CheckConfigurationError):
            check = make_check(
                columns=('id"; DROP TABLE source_data;--',)
            )
            check.pre_check(ctx)

        row = ctx.con.execute(
            "SELECT COUNT(*) FROM source_data"
        ).fetchone()

        assert row is not None and row[0] == 1

    def test_rejects_invalid_relation_name(self, make_check, con):
        ctx = build_runtime_context(con, "schema_only.target_view")
        with pytest.raises(CheckConfigurationError):
            make_check().pre_check(ctx)

    def test_rejects_mutated_invalid_column(self, make_check, seeded_ctx):
        check = make_check()
        check.columns = ("invalid column",)
        with pytest.raises(CheckConfigurationError):
            check.pre_check(seeded_ctx)

    def test_rejects_missing_column(self, make_check, seeded_ctx):
        check = make_check(name="unique_missing", columns=("missing_column",))
        with pytest.raises(CheckValidationError):
            check.pre_check(seeded_ctx)

    @pytest.mark.parametrize(
        "max_allowed_duplicates",
        [True, False, 1.5, "2", -1],
    )
    def test_rejects_mutated_invalid_threshold(
        self, make_check, seeded_ctx, max_allowed_duplicates
    ):
        check = make_check()
        check.max_allowed_duplicates = max_allowed_duplicates  # type: ignore[assignment]

        with pytest.raises(CheckConfigurationError):
            check.pre_check(seeded_ctx)

        evaluated = check.evaluate(seeded_ctx)
        assert_check_outcome(
            evaluated,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.CONFIGURATION_INVALID,
        )


# ============================================================================
#  run_check & post_check
# ============================================================================
class TestRunCheckAndPostCheck:
    def test_returns_expected_tuple_and_metrics_on_pass_and_fail(self, make_check, con):
        con.execute(
            "CREATE TABLE source_data (id INTEGER, name VARCHAR, department VARCHAR)"
        )
        con.execute("INSERT INTO source_data VALUES (1, 'Alice', 'IT')")
        con.execute("CREATE VIEW target_view AS SELECT * FROM source_data")
        ctx = build_runtime_context(con, "target_view", dialect="duckdb")
        check = make_check(max_allowed_duplicates=0)

        status, reason, message, metrics = check.run_check(ctx)
        assert status == CheckStatus.PASSED
        assert reason is None
        assert "0 duplicate rows" in message
        assert metrics == {
            "duplicate_count": 0,
            "max_allowed_duplicates": 0,
            "columns": ["id"],
        }

        con.execute("INSERT INTO source_data VALUES (1, 'Alice', 'IT')")
        status_fail, reason_fail, _, metrics_fail = check.run_check(ctx)
        assert status_fail == CheckStatus.FAILED
        assert reason_fail == ReasonCode.DUPLICATES_FOUND
        assert metrics_fail["duplicate_count"] == 1

    def test_post_check_enriches_result_metrics(self, make_check, seeded_ctx):
        check = make_check(columns=("name", "department"))
        result = check.evaluate(seeded_ctx)

        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.metrics["checked_column_count"] == 2
        assert result.metrics["dialect"] == "duckdb"

    def test_invalid_post_check_return_maps_to_engine_error(
        self, make_check, monkeypatch
    ):
        check = make_check()
        ctx, _ = _mock_ctx(result=(0,), columns=("id",))
        monkeypatch.setattr(check, "post_check", lambda _ctx, _res: "invalid_result")

        result = check.evaluate(ctx)
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )


class TestRunCheckErrors:
    @pytest.mark.parametrize(
        "result",
        [None, (None,), ("5",), (5.5,), (True,), (-1,)],
    )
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
    def test_missing_columns_report_complete_schema_before_data_query(
        self, make_check, dialect
    ):
        ctx, conn = _mock_ctx(columns=("id", "name"), dialect=dialect)

        result = make_check(columns=("missing_a", "id", "missing_b")).evaluate(ctx)

        assert_check_outcome(
            result, status=CheckStatus.FAILED, reason_code=ReasonCode.COLUMN_MISSING
        )
        assert result.metrics["error_details"]["missing_columns"] == [
            "missing_a",
            "missing_b",
        ]
        assert result.metrics["error_details"]["available_columns"] == ["id", "name"]
        assert len(conn.executed_queries) == 1
        assert conn.executed_queries[0].startswith(("PRAGMA", "DESCRIBE"))

    @pytest.mark.parametrize("dialect", DIALECTS)
    @pytest.mark.parametrize(
        (
            "max_allowed_duplicates",
            "duplicate_count",
            "expected_status",
            "expected_reason",
        ),
        [
            pytest.param(0, 0, CheckStatus.PASSED, None, id="pass_zero_dups"),
            pytest.param(
                0,
                1,
                CheckStatus.FAILED,
                ReasonCode.DUPLICATES_FOUND,
                id="fail_dups_found",
            ),
            pytest.param(2, 2, CheckStatus.PASSED, None, id="pass_at_threshold"),
        ],
    )
    def test_verdict_across_dialects(
        self,
        make_check,
        dialect: EngineDialect,
        max_allowed_duplicates: int,
        duplicate_count: int,
        expected_status: CheckStatus,
        expected_reason: ReasonCode | None,
    ):
        check = make_check(max_allowed_duplicates=max_allowed_duplicates)
        ctx, _ = _mock_ctx(
            result=(duplicate_count,),
            columns=("id",),
            dialect=dialect,
        )
        result = check.evaluate(ctx)

        assert_check_outcome(
            result, status=expected_status, reason_code=expected_reason
        )
        assert result.metrics["duplicate_count"] == duplicate_count
        assert result.metrics["dialect"] == dialect

    def test_missing_column_maps_to_column_missing(self, make_check, seeded_ctx):
        check = make_check(name="unique_missing", columns=("missing_column",))
        result = check.evaluate(seeded_ctx)
        assert_check_outcome(
            result,
            status=CheckStatus.FAILED,
            reason_code=ReasonCode.COLUMN_MISSING,
        )

    def test_missing_view_maps_to_dataset_not_found(self, make_check, con):
        ctx = build_runtime_context(con, "missing_view")
        result = make_check().evaluate(ctx)
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.DATASET_NOT_FOUND,
        )

    @pytest.mark.parametrize(
        "result",
        [None, (None,), ("5",), (5.5,), (True,), (-1,)],
    )
    def test_invalid_query_result_maps_to_engine_error(self, make_check, result):
        ctx, _ = _mock_ctx(result=result, view_name="target_view")
        result_check = make_check().evaluate(ctx)
        assert_check_outcome(
            result_check,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )

    def test_database_failure_maps_to_engine_error(self, make_check):
        ctx, _ = _mock_ctx(
            run_error=RuntimeError("Database failure"),
            view_name="target_view",
        )
        result = make_check().evaluate(ctx)
        assert_check_outcome(
            result,
            status=CheckStatus.ERROR,
            reason_code=ReasonCode.ENGINE_ERROR,
        )


# ============================================================================
#  Real DuckDB
# ============================================================================
class TestAgainstRealDuckDB:
    def test_composite_columns_pass_when_pairs_are_unique(
        self, composite_check, seeded_ctx
    ):
        assert_check_outcome(
            composite_check.evaluate(seeded_ctx),
            status=CheckStatus.PASSED,
            reason_code=None,
        )

    def test_composite_columns_fail_when_a_pair_repeats(self, composite_check, con):
        create_view(
            con,
            """
            SELECT * FROM (
                VALUES
                    (1, 'Alice', 'IT'),
                    (2, 'Bob', 'HR'),
                    (5, 'Alice', 'IT')
            ) AS t(id, name, department)
            """,
        )
        ctx = build_runtime_context(con, "target_view", dialect="duckdb")
        result = composite_check.evaluate(ctx)

        assert_check_outcome(
            result, status=CheckStatus.FAILED, reason_code=ReasonCode.DUPLICATES_FOUND
        )
        assert result.metrics["duplicate_count"] == 1

    def test_sql_distinct_treats_repeated_null_tuples_as_duplicates(
        self, composite_check, con
    ):
        create_view(
            con,
            """
            SELECT * FROM (
                VALUES
                    (5, NULL, 'Legal'),
                    (6, NULL, 'Legal'),
                    (7, NULL, NULL),
                    (8, NULL, NULL)
            ) AS t(id, name, department)
            """,
        )
        ctx = build_runtime_context(con, "target_view", dialect="duckdb")
        result = composite_check.evaluate(ctx)

        assert_check_outcome(
            result, status=CheckStatus.FAILED, reason_code=ReasonCode.DUPLICATES_FOUND
        )
        assert result.metrics["duplicate_count"] == 2

    def test_empty_dataset_passes_with_zero_duplicates(self, composite_check, con):
        create_view(
            con,
            "SELECT id, name, department FROM (VALUES (1, 'a', 'b')) AS t(id, name, department) WHERE false",
        )
        ctx = build_runtime_context(con, "target_view", dialect="duckdb")
        result = composite_check.evaluate(ctx)

        assert_check_outcome(result, status=CheckStatus.PASSED, reason_code=None)
        assert result.metrics["duplicate_count"] == 0
