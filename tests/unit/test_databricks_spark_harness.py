"""Dedicated Databricks/Spark SQL execution dialect and adapter test harness."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import pandas as pd
import pytest

from datapulse.core.check_exceptions import CheckConfigurationError, CheckExecutionError
from datapulse.core.domain_patterns import (
    CRITERIA_SYMBOLS_PATTERN,
    EMBEDDED_UOM_PATTERN,
    SPECIAL_CHAR_PATTERN,
)
from datapulse.execution.runtime_execution_context import (
    DatabricksSparkAdapter,
    QualityGateExecutionContext,
    SqlExecutionEngine,
    _SparkCursorProxy,
)
from datapulse.spec.specifications import SuiteSpec

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring,missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

class FakeSparkDataFrame:
    """Test double mimicking a PySpark DataFrame for adapter and proxy tests."""

    def __init__(
        self,
        rows: list[tuple[Any, ...]],
        columns: list[str] | None = None,
        *,
        fail_on_collect: Exception | None = None,
        fail_on_pandas: Exception | None = None,
    ) -> None:
        self._rows = rows
        self._columns = columns
        self._fail_on_collect = fail_on_collect
        self._fail_on_pandas = fail_on_pandas

    def take(self, n: int) -> list[tuple[Any, ...]]:
        """Return up to ``n`` rows."""
        if self._fail_on_collect is not None:
            raise self._fail_on_collect
        return self._rows[:n]

    def collect(self) -> list[tuple[Any, ...]]:
        """Return all rows."""
        if self._fail_on_collect is not None:
            raise self._fail_on_collect
        return list(self._rows)

    def toPandas(self) -> pd.DataFrame:  # noqa: N802 - mirrors PySpark DataFrame API
        """Convert rows to a pandas DataFrame."""
        if self._fail_on_pandas is not None:
            raise self._fail_on_pandas
        return pd.DataFrame(self._rows, columns=self._columns)


@dataclass
class SparkSqlHarness:
    """Reusable Databricks/Spark SQL test harness for dialect and adapter tests."""

    describe_rows: list[tuple[Any, ...]] = field(
        default_factory=lambda: [
            ("id", "BIGINT", None),
            ("dose_text", "STRING", None),
            ("event_date_str", "STRING", None),
            ("", None, None),
            ("# Partition Information", None, None),
            ("# col_name", "data_type", "comment"),
            ("event_date_str", "STRING", None),
        ]
    )
    query_handler: Callable[[str], FakeSparkDataFrame] | None = None
    sql_error: Exception | None = None
    executed_queries: list[str] = field(default_factory=list)

    def sql(self, query: str) -> FakeSparkDataFrame:
        """Simulate ``SparkSession.sql(query)``."""
        self.executed_queries.append(query)
        if self.sql_error is not None:
            raise self.sql_error
        if self.query_handler is not None:
            return self.query_handler(query)
        if query.lstrip().upper().startswith("DESCRIBE"):
            return FakeSparkDataFrame(
                self.describe_rows, columns=["col_name", "data_type", "comment"]
            )
        return FakeSparkDataFrame([], columns=[])

    def build_adapter(self) -> DatabricksSparkAdapter:
        """Wrap this harness in a ``DatabricksSparkAdapter``."""
        return DatabricksSparkAdapter(self)

    def build_context(
        self,
        *,
        view_name: str = "analytics_cat.clinical_gold.encounters",
        dataset_identifier: str = "encounters_v1",
        dataframe: pd.DataFrame | None = None,
    ) -> QualityGateExecutionContext:
        """Initialize a Databricks ``QualityGateExecutionContext`` backed by this harness."""
        return QualityGateExecutionContext.initialize_context(
            connection=self.build_adapter(),
            view_name=view_name,
            spec=cast(SuiteSpec, object()),
            target_path=dataset_identifier,
            dataframe=dataframe,
            dialect="databricks",
        )


@pytest.fixture
def spark_harness() -> SparkSqlHarness:
    """Provide a fresh Databricks/Spark SQL test harness per test."""
    return SparkSqlHarness()


# =====================================================================
# Adapter & Cursor Proxy Tests
# =====================================================================


def test_databricks_spark_adapter_satisfies_protocol_and_cursor_contract(
    spark_harness: SparkSqlHarness,
) -> None:
    """``DatabricksSparkAdapter`` satisfies ``SqlExecutionEngine`` and returns a cursor proxy."""
    rows = [(1, "10 mg"), (2, "25 mg")]
    harness = SparkSqlHarness(
        query_handler=lambda _q: FakeSparkDataFrame(rows, columns=["id", "dose"])
    )
    adapter = harness.build_adapter()

    assert isinstance(adapter, SqlExecutionEngine)

    cursor = adapter.execute("SELECT id, dose FROM cat.sch.tbl")
    assert isinstance(cursor, _SparkCursorProxy)
    assert cursor.fetchone() == (1, "10 mg")
    assert cursor.fetchall() == [(1, "10 mg"), (2, "25 mg")]

    df = cursor.df()
    assert list(df.columns) == ["id", "dose"]
    assert df["id"].tolist() == [1, 2]


def test_spark_cursor_proxy_empty_result_fetchone_is_none() -> None:
    """``_SparkCursorProxy.fetchone()`` returns ``None`` when no rows are returned."""
    proxy = _SparkCursorProxy(FakeSparkDataFrame([], columns=["cnt"]))
    assert proxy.fetchone() is None
    assert proxy.fetchall() == []


def test_initialize_context_rejects_unwrapped_spark_harness(
    spark_harness: SparkSqlHarness,
) -> None:
    """Passing an unwrapped Spark harness raises ``CheckConfigurationError``."""
    with pytest.raises(CheckConfigurationError, match="DatabricksSparkAdapter"):
        QualityGateExecutionContext.initialize_context(
            connection=cast(Any, spark_harness),
            view_name="cat.sch.tbl",
            spec=cast(SuiteSpec, object()),
            target_path="tbl",
            dialect="databricks",
        )


# =====================================================================
# Dialect Relation Quoting & SQL Expression Rendering
# =====================================================================


def test_databricks_format_relation_uses_backticks_for_three_part_identifier(
    spark_harness: SparkSqlHarness,
) -> None:
    """Databricks dialect quotes ``catalog.schema.table`` identifiers with backticks."""
    ctx = spark_harness.build_context(view_name="prod_catalog.silver_layer.patients")
    assert ctx.format_relation() == "`prod_catalog`.`silver_layer`.`patients`"
    assert ctx.view_name == "prod_catalog.silver_layer.patients"
    assert ctx.con is ctx.engine
    assert ctx.duckdb_connection is ctx.engine


def test_databricks_sql_cast_and_date_expressions(
    spark_harness: SparkSqlHarness,
) -> None:
    """Databricks SQL helpers emit ``STRING`` casts and ``try_to_date(..., 'MM/dd/yyyy')``."""
    ctx = spark_harness.build_context()
    assert ctx.sql_cast_string("raw_col") == "CAST(raw_col AS STRING)"
    assert (
        ctx.sql_valid_mdy_date("date_col")
        == "try_to_date(date_col, 'dd/MM/yyyy') IS NOT NULL"
    )


@pytest.mark.parametrize(
    "pattern",
    [
        EMBEDDED_UOM_PATTERN,
        CRITERIA_SYMBOLS_PATTERN,
        SPECIAL_CHAR_PATTERN,
        r"a\bc'd",
    ],
)
def test_databricks_sql_regex_match_escapes_backslashes_and_quotes(
    spark_harness: SparkSqlHarness,
    pattern: str,
) -> None:
    """``sql_regex_match`` emits ``regexp_like`` with SQL-escaped backslashes and quotes."""
    ctx = spark_harness.build_context()
    sql_expr = ctx.sql_regex_match("col_a", pattern)
    expected_literal = pattern.replace("\\", "\\\\").replace("'", "''")

    assert sql_expr == f"regexp_like(col_a, '{expected_literal}')"
    assert sql_expr.startswith("regexp_like(col_a, '")


# =====================================================================
# Schema Introspection, Query Execution & Error Wrapping
# =====================================================================


def test_databricks_describe_stops_at_metadata_sections(
    spark_harness: SparkSqlHarness,
) -> None:
    """``get_column_types`` and ``get_table_columns`` ignore partition/metadata rows after ``#``."""
    ctx = spark_harness.build_context(view_name="cat.sch.encounters")

    col_types = ctx.get_column_types()
    assert col_types == {
        "id": "BIGINT",
        "dose_text": "STRING",
        "event_date_str": "STRING",
    }
    assert ctx.get_table_columns() == {"id", "dose_text", "event_date_str"}
    assert spark_harness.executed_queries == [
        "DESCRIBE `cat`.`sch`.`encounters`",
        "DESCRIBE `cat`.`sch`.`encounters`",
    ]


@pytest.mark.parametrize(
    ("bad_rows", "expected_match"),
    [
        ([], "does not exist or is empty"),
        ([("col_without_type", "", None)], "Missing data type"),
        ([("dup_col", "STRING", None), ("dup_col", "INT", None)], "Duplicate column"),
    ],
)
def test_databricks_describe_invalid_metadata_raises_check_execution_error(
    bad_rows: list[tuple[Any, ...]],
    expected_match: str,
) -> None:
    """Malformed or empty ``DESCRIBE`` output raises ``CheckExecutionError``."""
    harness = SparkSqlHarness(describe_rows=bad_rows)
    ctx = harness.build_context()

    with pytest.raises(CheckExecutionError, match=expected_match):
        ctx.get_column_types()


def test_databricks_execute_sql_query_and_missing_dataframe_error(
    spark_harness: SparkSqlHarness,
) -> None:
    """``execute_sql_query`` returns a DataFrame; ``get_in_memory_dataframe`` raises when absent."""
    harness = SparkSqlHarness(
        query_handler=lambda _q: FakeSparkDataFrame([(3,)], columns=["violation_count"])
    )
    ctx = harness.build_context()

    result_df = ctx.execute_sql_query("SELECT COUNT(*) AS violation_count FROM `cat`.`sch`.`tbl`")
    assert result_df.to_dict(orient="records") == [{"violation_count": 3}]

    with pytest.raises(RuntimeError, match="No in-memory DataFrame is attached"):
        ctx.get_in_memory_dataframe()
