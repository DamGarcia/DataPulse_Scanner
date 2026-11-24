"""Unit tests for SqlNotNullCheck configuration, validation, and SQL evaluation."""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, cast

import duckdb
import pandas as pd
import pytest
from pydantic import ValidationError

from datapulse.checks.not_null import SqlNotNullCheck
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import NotNullCheckSpec, PluginCheckSpec


class _StubResult:
    """Minimal result wrapper exposing `.df()` like DuckDB/Spark cursor proxies."""

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    def df(self) -> pd.DataFrame:
        return self._df


class _FakeDialectEngine:
    """Fake SQL engine for testing dialect quoting and aggregate outputs."""

    def __init__(
        self,
        *,
        columns: list[str] | None = None,
        aggregate_df: pd.DataFrame | None = None,
        execute_error: Exception | None = None,
        describe_error: Exception | None = None,
    ) -> None:
        self.columns = columns if columns is not None else ["id", "email"]
        self.aggregate_df = aggregate_df
        self.execute_error = execute_error
        self.describe_error = describe_error
        self.executed_queries: list[str] = []

    def execute(self, query: str) -> Any:
        self.executed_queries.append(query)
        upper = query.strip().upper()
        if upper.startswith("DESCRIBE"):
            if self.describe_error is not None:
                raise self.describe_error
            rows = [(col, "VARCHAR", None, None, None, None) for col in self.columns]
            return _StubResult(
                pd.DataFrame(
                    rows, columns=["col_name", "data_type", "c", "d", "e", "f"]
                )
            )
        if self.execute_error is not None:
            raise self.execute_error
        if self.aggregate_df is None:
            raise AssertionError("aggregate_df was not configured for query.")
        return _StubResult(self.aggregate_df)


def _make_context(
    engine: Any,
    *,
    view_name: str = "events_view",
    dialect: str = "duckdb",
) -> QualityGateExecutionContext:
    return QualityGateExecutionContext.initialize_context(
        connection=engine,
        view_name=view_name,
        spec=cast(Any, SimpleNamespace(name="suite")),
        target_path="memory://events",
        dialect=cast(Any, dialect),
    )


# ---------------------------------------------------------------------------
# Constructor & NotNullCheckSpec / from_spec tests
# ---------------------------------------------------------------------------


def test_init_accepts_valid_columns_and_thresholds() -> None:
    check = SqlNotNullCheck(
        name="check_not_null",
        severity=Severity.WARNING,
        columns=("user_id", "created_at"),
        max_null_ratio=0.25,
    )
    assert check.name == "check_not_null"
    assert check.severity == Severity.WARNING
    assert check.columns == ("user_id", "created_at")
    assert check.max_null_ratio == 0.25


@pytest.mark.parametrize("columns", [(), ("",), ("   ",)])
def test_init_rejects_empty_or_whitespace_columns(columns: tuple[str, ...]) -> None:
    with pytest.raises(CheckConfigurationError):
        SqlNotNullCheck(columns=columns)


@pytest.mark.parametrize(
    "bad_ratio", [True, False, -0.01, 1.01, math.nan, math.inf, -math.inf]
)
def test_init_rejects_invalid_max_null_ratio(bad_ratio: Any) -> None:
    with pytest.raises(CheckConfigurationError):
        SqlNotNullCheck(columns=("col_a",), max_null_ratio=bad_ratio)


def test_not_null_check_spec_enforces_schema_and_bounds() -> None:
    spec = NotNullCheckSpec(
        name="nn_users",
        severity=Severity.CRITICAL,
        type="not_null",
        columns=("id", "email"),
        max_null_ratio=0.05,
    )
    check = SqlNotNullCheck.from_spec(spec)
    assert isinstance(check, SqlNotNullCheck)
    assert check.columns == ("id", "email")
    assert check.max_null_ratio == 0.05

    with pytest.raises(ValidationError):
        NotNullCheckSpec(
            name="nn_extra_field",
            type="not_null",
            columns=("id",),
            max_null_ration=0.1,  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        NotNullCheckSpec(
            name="nn_bad_ratio",
            type="not_null",
            columns=("id",),
            max_null_ratio=1.5,
        )

    wrong_spec = PluginCheckSpec(name="plugin_nn", type="custom_not_null", params={})
    with pytest.raises(TypeError):
        SqlNotNullCheck.from_spec(wrong_spec)

    with pytest.raises(TypeError):
        SqlNotNullCheck.from_spec(spec, unexpected_dep="value")


# ---------------------------------------------------------------------------
# DuckDB & Databricks dialect execution tests
# ---------------------------------------------------------------------------


def test_duckdb_end_to_end_pass_and_fail() -> None:
    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE VIEW users_v AS
        SELECT * FROM (VALUES
            (1, 'a@example.com'),
            (2, NULL),
            (3, 'c@example.com'),
            (4, 'd@example.com')
        ) AS t(id, email)
        """
    )
    ctx = _make_context(con, view_name="users_v", dialect="duckdb")

    pass_check = SqlNotNullCheck(
        name="email_within_25pct",
        columns=("email",),
        max_null_ratio=0.25,
    )
    pass_res = pass_check.evaluate(ctx)
    assert pass_res.status == CheckStatus.PASSED
    assert pass_res.reason_code is None
    assert pass_res.duration_ms >= 0
    assert pass_res.metrics["total_rows"] == 4
    assert "stage_timings_ms" in pass_res.metrics

    fail_check = SqlNotNullCheck(
        name="email_strict",
        columns=("id", "email"),
        max_null_ratio=0.1,
    )
    fail_res = fail_check.evaluate(ctx)
    assert fail_res.status == CheckStatus.FAILED
    assert fail_res.reason_code == ReasonCode.NULL_THRESHOLD_EXCEEDED
    assert fail_res.duration_ms >= 0
    assert fail_res.metrics["failing_columns_count"] == 1
    failing_columns = cast(dict[str, dict[str, Any]], fail_res.metrics["failing_columns"])
    assert failing_columns["email"]["null_count"] == 1
    assert failing_columns["email"]["null_ratio"] == pytest.approx(0.25)
    assert "stage_timings_ms" in fail_res.metrics


def test_databricks_dialect_uses_backtick_qualified_relation() -> None:
    """Verify that Databricks relations use backtick-qualified identifiers."""
    engine = _FakeDialectEngine(
        columns=["id", "status"],
        aggregate_df=pd.DataFrame(
            [{"total_row_count": 10, "null_count_1": 0, "null_count_2": 1}]
        ),
    )
    ctx = _make_context(
        engine,
        view_name="analytics.gold.orders",
        dialect="databricks",
    )
    check = SqlNotNullCheck(
        name="dbx_not_null", columns=("id", "status"), max_null_ratio=0.2
    )

    result = check.evaluate(ctx)
    assert result.status == CheckStatus.PASSED
    assert any("`analytics`.`gold`.`orders`" in q for q in engine.executed_queries)


# ---------------------------------------------------------------------------
# Code-review observation test cases
# ---------------------------------------------------------------------------


def test_zero_row_dataset_passes_with_zero_total_rows() -> None:
    engine = _FakeDialectEngine(
        columns=["col_a"],
        aggregate_df=pd.DataFrame([{"total_row_count": 0, "null_count_1": 0}]),
    )
    ctx = _make_context(engine)
    check = SqlNotNullCheck(
        name="empty_dataset_check", columns=("col_a",), max_null_ratio=0.0
    )

    status, reason, _, metrics = check.run_check(ctx)
    assert status == CheckStatus.PASSED
    assert reason is None
    assert metrics["total_rows"] == 0


def test_pre_check_rejects_mutated_boolean_threshold() -> None:
    engine = _FakeDialectEngine(columns=["col_a"])
    ctx = _make_context(engine)
    check = SqlNotNullCheck(
        name="bool_mutation", columns=("col_a",), max_null_ratio=0.0
    )
    check.max_null_ratio = True  # type: ignore[assignment]

    with pytest.raises(CheckConfigurationError):
        check.pre_check(ctx)

    evaluated = check.evaluate(ctx)
    assert evaluated.status == CheckStatus.ERROR
    assert evaluated.reason_code == ReasonCode.CONFIGURATION_INVALID


def test_pre_check_raises_validation_error_for_missing_column() -> None:
    engine = _FakeDialectEngine(columns=["present_col"])
    ctx = _make_context(engine)
    check = SqlNotNullCheck(name="missing_col_check", columns=("missing_col",))

    with pytest.raises(CheckValidationError):
        check.pre_check(ctx)


@pytest.mark.parametrize(
    "aggregate_df",
    [
        pd.DataFrame(columns=["total_row_count", "null_count_1"]),  # empty result
        pd.DataFrame(
            [{"total_row_count": None, "null_count_1": 0}]
        ),  # missing total count
        pd.DataFrame([{"total_row_count": True, "null_count_1": 0}]),  # bool as int
        pd.DataFrame([{"total_row_count": "10", "null_count_1": 0}]),  # non-int total
        pd.DataFrame(
            [{"total_row_count": 10, "null_count_1": "bad"}]
        ),  # non-int null count
        pd.DataFrame(
            [{"total_row_count": 10, "null_count_1": True}]
        ),  # bool null count
        pd.DataFrame([{"total_row_count": -1, "null_count_1": 0}]),  # negative total
        pd.DataFrame(
            [{"total_row_count": 10, "null_count_1": -1}]
        ),  # negative null count
        pd.DataFrame(
            [{"total_row_count": 10, "null_count_1": 11}]
        ),  # null_count > total_rows
    ],
)
def test_run_check_rejects_invalid_or_out_of_bounds_aggregates_as_execution_error(
    aggregate_df: pd.DataFrame,
) -> None:
    engine = _FakeDialectEngine(columns=["col_a"], aggregate_df=aggregate_df)
    ctx = _make_context(engine)
    check = SqlNotNullCheck(
        name="bad_agg_check", columns=("col_a",), max_null_ratio=0.5
    )

    with pytest.raises(CheckExecutionError):
        check.run_check(ctx)

    evaluated = check.evaluate(ctx)
    assert evaluated.status == CheckStatus.ERROR
    assert evaluated.reason_code == ReasonCode.ENGINE_ERROR


def test_run_check_wraps_engine_exceptions_in_check_execution_error() -> None:
    engine = _FakeDialectEngine(
        columns=["col_a"],
        execute_error=RuntimeError("warehouse connection reset"),
    )
    ctx = _make_context(engine)
    check = SqlNotNullCheck(name="engine_fail_check", columns=("col_a",))

    with pytest.raises(CheckExecutionError):
        check.run_check(ctx)

    evaluated = check.evaluate(ctx)
    assert evaluated.status == CheckStatus.ERROR
    assert evaluated.reason_code == ReasonCode.ENGINE_ERROR
