"""Unit tests for baseline profiling, statistical aggregation, and first-run baseline construction.

Verifies:
    - SQL data-type classification across numeric, boolean, string, temporal, and other types.
    - Type-specific SQL statistical expression generation.
    - Finite numeric conversion and handling of invalid or non-finite values.
    - First-run baseline construction and metadata initialization.
    - Single-query aggregation and generated SQL expression aliases.
    - Empty dataset and missing-column rejection.
    - Null-rate and distinct-ratio calculations, including boundary conditions.
    - Handling of unavailable, non-finite, and zero-valued statistics.
    - Statistical profiling across multiple column types.
    - Preservation of column metadata and execution-context interactions.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from datapulse.core.baseline_profiler import (
    _finite,
    _kind,
    _stat_expressions,
    build_first_run_baseline,
)
from datapulse.core.check_exceptions import CheckExecutionError, CheckValidationError
from datapulse.core.schema_baseline import BaselineOrigin

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def execution_context() -> Mock:
    context = Mock()
    context.suite_specification = SimpleNamespace(
        dataset=SimpleNamespace(name="test_dataset")
    )
    context.get_column_types.return_value = {
        "amount": "DOUBLE",
    }
    context.format_relation.return_value = '"test_view"'
    return context


def make_result_frame(
    row_count: int,
    **statistics: float | int | None,
) -> list[dict[str, float | int | None]]:
    """Create a mocked SQL aggregate result."""
    return [{"row_count": row_count, **statistics}]


# ---------------------------------------------------------------------------
# Type classification
# ---------------------------------------------------------------------------


class TestKind:
    @pytest.mark.parametrize(
        "dtype",
        [
            "TINYINT",
            "SMALLINT",
            "INTEGER",
            "BIGINT",
            "HUGEINT",
            "UTINYINT",
            "USMALLINT",
            "UINTEGER",
            "UBIGINT",
            "FLOAT",
            "DOUBLE",
            "REAL",
            "DECIMAL",
            "DECIMAL(18,3)",
            "decimal(10,2)",
        ],
    )
    def test_classifies_numeric_types(self, dtype: str) -> None:
        assert _kind(dtype) == "numeric"

    @pytest.mark.parametrize(
        "dtype",
        [
            "BOOLEAN",
            "boolean",
        ],
    )
    def test_classifies_boolean_types(self, dtype: str) -> None:
        assert _kind(dtype) == "boolean"

    @pytest.mark.parametrize(
        "dtype",
        [
            "VARCHAR",
            "TEXT",
            "STRING",
            "varchar",
            "VARCHAR(255)",
        ],
    )
    def test_classifies_string_types(self, dtype: str) -> None:
        assert _kind(dtype) == "string"

    @pytest.mark.parametrize(
        "dtype",
        [
            "DATE",
            "TIMESTAMP",
            "TIMESTAMP WITH TIME ZONE",
            "TIMESTAMP_NS",
        ],
    )
    def test_classifies_temporal_types(self, dtype: str) -> None:
        assert _kind(dtype) == "temporal"

    @pytest.mark.parametrize(
        "dtype",
        [
            "BLOB",
            "JSON",
            "STRUCT",
            "MAP",
            "LIST",
            "UUID",
            "INTERVAL",
            "UNKNOWN",
        ],
    )
    def test_classifies_unsupported_types_as_other(
        self,
        dtype: str,
    ) -> None:
        assert _kind(dtype) == "other"

    def test_strips_whitespace_from_type_name(self) -> None:
        assert _kind("  DOUBLE  ") == "numeric"


# ---------------------------------------------------------------------------
# SQL statistical expression generation
# ---------------------------------------------------------------------------


class TestStatExpressions:
    def test_always_generates_null_count(self) -> None:
        expressions = _stat_expressions("other", '"payload"')

        assert expressions == {
            "null_count": 'COUNT(*) - COUNT("payload")',
        }

    def test_other_type_only_generates_null_count(self) -> None:
        expressions = _stat_expressions("other", '"payload"')

        assert set(expressions) == {"null_count"}

    def test_numeric_generates_expected_statistics(self) -> None:
        expressions = _stat_expressions("numeric", '"amount"')

        assert expressions == {
            "null_count": 'COUNT(*) - COUNT("amount")',
            "distinct_approx": 'approx_count_distinct("amount")',
            "mean": 'AVG("amount")',
            "stddev": 'STDDEV_SAMP("amount")',
            "min": 'MIN("amount")',
            "max": 'MAX("amount")',
            "p50": 'quantile_cont("amount", 0.5)',
        }

    def test_string_generates_length_statistics(self) -> None:
        expressions = _stat_expressions("string", '"description"')

        assert expressions == {
            "null_count": 'COUNT(*) - COUNT("description")',
            "distinct_approx": 'approx_count_distinct("description")',
            "avg_length": 'AVG(length("description"))',
            "max_length": 'MAX(length("description"))',
        }

        assert "min" not in expressions
        assert "max" not in expressions

    def test_boolean_generates_true_rate(self) -> None:
        expressions = _stat_expressions("boolean", '"active"')

        assert expressions == {
            "null_count": 'COUNT(*) - COUNT("active")',
            "distinct_approx": 'approx_count_distinct("active")',
            "true_rate": 'AVG(CAST("active" AS INTEGER))',
        }

    def test_temporal_generates_epoch_statistics(self) -> None:
        expressions = _stat_expressions("temporal", '"created_at"')

        assert expressions == {
            "null_count": 'COUNT(*) - COUNT("created_at")',
            "distinct_approx": 'approx_count_distinct("created_at")',
            "min_epoch": 'MIN(epoch("created_at"))',
            "max_epoch": 'MAX(epoch("created_at"))',
        }

    def test_databricks_uses_spark_sql_on_backtick_quoted_columns(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.dialect = "databricks"
        execution_context.format_relation.return_value = "`test_view`"
        execution_context.get_column_types.return_value = {
            "amount": "int",
            "created_at": "timestamp",
        }
        execution_context.execute_sql_query.return_value = []

        with pytest.raises(CheckValidationError):
            build_first_run_baseline(execution_context, created_by="test_user")

        query = execution_context.execute_sql_query.call_args.args[0]
        assert "percentile(`amount`, 0.5)" in query
        assert "MIN(unix_timestamp(`created_at`))" in query
        assert '"' not in query


# ---------------------------------------------------------------------------
# Finite numeric conversion
# ---------------------------------------------------------------------------


class TestFinite:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (10, 10.0),
            (10.5, 10.5),
            ("12.5", 12.5),
            (0, 0.0),
            (-5, -5.0),
        ],
    )
    def test_converts_numeric_values(
        self,
        value: object,
        expected: float,
    ) -> None:
        assert _finite(value) == expected

    @pytest.mark.parametrize(
        "value",
        [
            None,
            float("nan"),
            float("inf"),
            float("-inf"),
            "not-a-number",
            object(),
        ],
    )
    def test_returns_none_for_invalid_or_non_finite_values(
        self,
        value: object,
    ) -> None:
        assert _finite(value) is None

    def test_returns_float_for_boolean_input(self) -> None:
        assert _finite(True) == 1.0
        assert _finite(False) == 0.0


# ---------------------------------------------------------------------------
# First-run baseline construction
# ---------------------------------------------------------------------------


class TestBuildFirstRunBaseline:
    def test_constructs_valid_baseline(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.execute_sql_query.return_value = make_result_frame(
            10,
            s0_null_count=2,
            s0_distinct_approx=4,
            s0_mean=25.0,
            s0_stddev=5.0,
            s0_min=10.0,
            s0_max=40.0,
            s0_p50=25.0,
        )

        baseline = build_first_run_baseline(
            execution_context,
            created_by="test_user",
        )

        assert baseline.dataset_name == "test_dataset"
        assert baseline.version == 1
        assert baseline.origin == BaselineOrigin.AUTO_FIRST_RUN
        assert baseline.created_by == "test_user"
        assert len(baseline.columns) == 1

        assert baseline.created_at.tzinfo is not None
        assert baseline.created_at.utcoffset() is not None

        column = baseline.columns[0]

        assert column.name == "amount"
        assert column.dtype == "DOUBLE"
        assert column.stats == {
            "mean": 25.0,
            "stddev": 5.0,
            "min": 10.0,
            "max": 40.0,
            "p50": 25.0,
            "null_rate": 0.2,
            "distinct_ratio": 0.5,
        }

    def test_uses_single_sql_query_for_all_columns(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.get_column_types.return_value = {
            "amount": "DOUBLE",
            "description": "VARCHAR",
            "active": "BOOLEAN",
        }

        execution_context.execute_sql_query.return_value = make_result_frame(
            10,
            s0_null_count=0,
            s0_distinct_approx=5,
            s0_mean=10.0,
            s0_stddev=2.0,
            s0_min=1.0,
            s0_max=20.0,
            s0_p50=10.0,
            s1_null_count=1,
            s1_distinct_approx=5,
            s1_avg_length=12.0,
            s1_max_length=30.0,
            s2_null_count=2,
            s2_distinct_approx=2,
            s2_true_rate=0.6,
        )

        baseline = build_first_run_baseline(
            execution_context,
            created_by="test_user",
        )

        execution_context.execute_sql_query.assert_called_once()

        assert len(baseline.columns) == 3

    def test_generates_query_using_formatted_relation(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.execute_sql_query.return_value = make_result_frame(
            5,
            s0_null_count=0,
            s0_distinct_approx=2,
            s0_mean=10.0,
            s0_stddev=1.0,
            s0_min=8.0,
            s0_max=12.0,
            s0_p50=10.0,
        )

        build_first_run_baseline(
            execution_context,
            created_by="test_user",
        )

        sql = execution_context.execute_sql_query.call_args.args[0]

        assert sql.startswith("SELECT COUNT(*) AS row_count")
        assert 'FROM "test_view"' in sql

    def test_generates_statistic_aliases_for_each_column(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.get_column_types.return_value = {
            "amount": "DOUBLE",
            "active": "BOOLEAN",
        }

        execution_context.execute_sql_query.return_value = make_result_frame(
            5,
            s0_null_count=0,
            s0_distinct_approx=2,
            s0_mean=10.0,
            s0_stddev=1.0,
            s0_min=8.0,
            s0_max=12.0,
            s0_p50=10.0,
            s1_null_count=0,
            s1_distinct_approx=2,
            s1_true_rate=0.6,
        )

        build_first_run_baseline(
            execution_context,
            created_by="test_user",
        )

        sql = execution_context.execute_sql_query.call_args.args[0]

        assert "s0_mean" in sql
        assert "s0_null_count" in sql
        assert "s1_true_rate" in sql
        assert "s1_null_count" in sql

    def test_rejects_empty_dataset(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.execute_sql_query.return_value = make_result_frame(
            0,
            s0_null_count=0,
            s0_distinct_approx=0,
            s0_mean=None,
            s0_stddev=None,
            s0_min=None,
            s0_max=None,
            s0_p50=None,
        )

        with pytest.raises(
            CheckValidationError,
            match="Cannot create a baseline from an empty dataset",
        ):
            build_first_run_baseline(
                execution_context,
                created_by="test_user",
            )

    def test_calculates_null_rate(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.execute_sql_query.return_value = make_result_frame(
            20,
            s0_null_count=5,
            s0_distinct_approx=10,
            s0_mean=10.0,
            s0_stddev=2.0,
            s0_min=1.0,
            s0_max=20.0,
            s0_p50=10.0,
        )

        baseline = build_first_run_baseline(
            execution_context,
            created_by="test_user",
        )

        assert baseline.columns[0].stats["null_rate"] == 0.25

    def test_calculates_distinct_ratio_using_non_null_rows(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.execute_sql_query.return_value = make_result_frame(
            20,
            s0_null_count=5,
            s0_distinct_approx=6,
            s0_mean=10.0,
            s0_stddev=2.0,
            s0_min=1.0,
            s0_max=20.0,
            s0_p50=10.0,
        )

        baseline = build_first_run_baseline(
            execution_context,
            created_by="test_user",
        )

        assert baseline.columns[0].stats["distinct_ratio"] == 0.4

    def test_caps_distinct_ratio_at_one(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.execute_sql_query.return_value = make_result_frame(
            10,
            s0_null_count=2,
            s0_distinct_approx=15,
            s0_mean=10.0,
            s0_stddev=2.0,
            s0_min=1.0,
            s0_max=20.0,
            s0_p50=10.0,
        )

        baseline = build_first_run_baseline(
            execution_context,
            created_by="test_user",
        )

        assert baseline.columns[0].stats["distinct_ratio"] == 1.0

    def test_omits_distinct_ratio_when_all_values_are_null(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.execute_sql_query.return_value = make_result_frame(
            10,
            s0_null_count=10,
            s0_distinct_approx=0,
            s0_mean=None,
            s0_stddev=None,
            s0_min=None,
            s0_max=None,
            s0_p50=None,
        )

        baseline = build_first_run_baseline(
            execution_context,
            created_by="test_user",
        )

        stats = baseline.columns[0].stats

        assert stats["null_rate"] == 1.0
        assert "distinct_ratio" not in stats

    def test_omits_distinct_ratio_when_distinct_statistic_is_unavailable(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.execute_sql_query.return_value = make_result_frame(
            10,
            s0_null_count=2,
            s0_distinct_approx=float("nan"),
            s0_mean=10.0,
            s0_stddev=2.0,
            s0_min=1.0,
            s0_max=20.0,
            s0_p50=10.0,
        )

        baseline = build_first_run_baseline(
            execution_context,
            created_by="test_user",
        )

        stats = baseline.columns[0].stats

        assert "null_rate" in stats
        assert "distinct_ratio" not in stats

    @pytest.mark.parametrize(
        "invalid_value",
        [
            None,
            float("nan"),
            float("inf"),
            float("-inf"),
        ],
    )
    def test_omits_non_finite_statistics(
        self,
        execution_context: Mock,
        invalid_value: float | None,
    ) -> None:
        execution_context.execute_sql_query.return_value = make_result_frame(
            10,
            s0_null_count=0,
            s0_distinct_approx=2,
            s0_mean=invalid_value,
            s0_stddev=2.0,
            s0_min=1.0,
            s0_max=20.0,
            s0_p50=10.0,
        )

        baseline = build_first_run_baseline(
            execution_context,
            created_by="test_user",
        )

        stats = baseline.columns[0].stats

        assert "mean" not in stats
        assert stats["stddev"] == 2.0

        assert all(math.isfinite(value) for value in stats.values())

    def test_preserves_zero_valued_statistics(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.execute_sql_query.return_value = make_result_frame(
            10,
            s0_null_count=0,
            s0_distinct_approx=1,
            s0_mean=0.0,
            s0_stddev=0.0,
            s0_min=0.0,
            s0_max=0.0,
            s0_p50=0.0,
        )

        baseline = build_first_run_baseline(
            execution_context,
            created_by="test_user",
        )

        stats = baseline.columns[0].stats

        assert stats["mean"] == 0.0
        assert stats["stddev"] == 0.0
        assert stats["min"] == 0.0
        assert stats["max"] == 0.0
        assert stats["p50"] == 0.0

    def test_other_column_type_only_stores_null_rate(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.get_column_types.return_value = {
            "payload": "BLOB",
        }

        execution_context.execute_sql_query.return_value = make_result_frame(
            10,
            s0_null_count=3,
        )

        baseline = build_first_run_baseline(
            execution_context,
            created_by="test_user",
        )

        column = baseline.columns[0]

        assert column.name == "payload"
        assert column.dtype == "BLOB"
        assert column.stats == {
            "null_rate": 0.3,
        }

    def test_builds_baseline_with_multiple_column_types(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.get_column_types.return_value = {
            "amount": "DOUBLE",
            "description": "VARCHAR",
            "active": "BOOLEAN",
            "created_at": "TIMESTAMP",
            "payload": "BLOB",
        }

        execution_context.execute_sql_query.return_value = make_result_frame(
            10,
            s0_null_count=1,
            s0_distinct_approx=5,
            s0_mean=10.0,
            s0_stddev=2.0,
            s0_min=1.0,
            s0_max=20.0,
            s0_p50=10.0,
            s1_null_count=2,
            s1_distinct_approx=5,
            s1_avg_length=15.0,
            s1_max_length=30.0,
            s2_null_count=0,
            s2_distinct_approx=2,
            s2_true_rate=0.7,
            s3_null_count=1,
            s3_distinct_approx=8,
            s3_min_epoch=1000.0,
            s3_max_epoch=2000.0,
            s4_null_count=3,
        )

        baseline = build_first_run_baseline(
            execution_context,
            created_by="test_user",
        )

        assert len(baseline.columns) == 5

        columns = {column.name: column for column in baseline.columns}

        assert columns["amount"].stats["mean"] == 10.0
        assert columns["description"].stats["avg_length"] == 15.0
        assert columns["active"].stats["true_rate"] == 0.7
        assert columns["created_at"].stats["min_epoch"] == 1000.0
        assert columns["payload"].stats == {
            "null_rate": 0.3,
        }

    def test_rejects_dataset_without_columns(
        self,
        execution_context: Mock,
    ) -> None:
        execution_context.get_column_types.return_value = {}

        with pytest.raises(
            CheckExecutionError,
            match="Cannot create a baseline from a dataset with no columns",
        ):
            build_first_run_baseline(
                execution_context,
                created_by="test_user",
            )

        execution_context.execute_sql_query.assert_not_called()
