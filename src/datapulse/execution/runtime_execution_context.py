"""Runtime execution context bridging local DuckDB engines and distributed Databricks catalogs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, runtime_checkable

import pandas as pd

from datapulse.core.check_exceptions import CheckConfigurationError, CheckExecutionError
from datapulse.core.domain_patterns import MDY_DATE_FORMAT
from datapulse.core.sql_utils import quote_relation

if TYPE_CHECKING:
    from datapulse.spec.specifications import SuiteSpec

EngineDialect = Literal["duckdb", "databricks"]


@runtime_checkable
class SqlExecutionEngine(Protocol):
    """Minimal DB-API / engine interface satisfied by DuckDB, Databricks SQL, and Spark adapters.

    Decoupling checks from concrete connection classes allows identical SQL pushdown
    checks to run locally in DuckDB and at scale against Databricks Unity Catalog.
    """

    def execute(self, query: str) -> Any:
        """Execute a read-only SQL query and return a cursor or result handle."""
        raise NotImplementedError(
            "SqlExecutionEngine.execute must be implemented by adapters."
        )


class DatabricksSparkAdapter:
    """Thin adapter wrapping a PySpark SparkSession to match the SqlExecutionEngine protocol.

    Use this when executing DataPulse inside a Databricks cluster job or notebook.
    """

    def __init__(self, spark_session: Any) -> None:
        self._spark = spark_session

    def execute(self, query: str) -> _SparkCursorProxy:
        """Run a SQL query against the active SparkSession and return a cursor-like proxy."""
        return _SparkCursorProxy(self._spark.sql(query))


class _SparkCursorProxy:
    """Normalizes PySpark DataFrame results to standard DB-API cursor methods (.fetchone, .fetchall, .df)."""

    def __init__(self, spark_df: Any) -> None:
        self._spark_df = spark_df

    def fetchone(self) -> tuple[Any, ...] | None:
        """Return the first row of the result set as a tuple, or None if empty."""
        rows = self._spark_df.take(1)
        return tuple(rows[0]) if rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        """Return all rows of the result set as a list of tuples."""
        return [tuple(row) for row in self._spark_df.collect()]

    def df(self) -> pd.DataFrame:
        """Return the result set as a Pandas DataFrame."""
        # Only materialize small aggregated metric result sets—never full catalog tables
        return self._spark_df.toPandas()


def _describe_data_rows(rows: list[Any]) -> list[Any]:
    """Return only the column rows of a DESCRIBE result, dropping metadata sections.

    Databricks lists real columns first, then a blank separator row and '# ...'
    sections (e.g. '# Partition Information') that repeat partition columns.
    Stopping at the first separator keeps those repeats from being read as
    duplicate columns.
    """
    data: list[Any] = []
    for row in rows:
        name = str(row[0]).strip() if row and row[0] is not None else ""
        if not name or name.startswith("#"):
            break
        data.append(row)
    return data


@dataclass(frozen=True)
class QualityGateExecutionContext:
    """Runtime resources and relation bindings for a single validation run.

    Attributes:
        engine: Active SQL execution handle (DuckDBPyConnection, Databricks SQL cursor, or Spark adapter).
        virtual_table_identifier: Target view name (DuckDB) or 3-part Unity Catalog identifier (`catalog.schema.table`).
        suite_specification: Declarative SuiteSpec governing this run.
        dataset_identifier: Logical identifier or source URI of the dataset being evaluated.
        dialect: SQL dialect identifier ('duckdb' or 'databricks') for portable regex/date pushdown.
        tabular_dataframe: Optional in-memory DataFrame strictly for legacy/non-SQL evaluators.
    """

    engine: SqlExecutionEngine
    virtual_table_identifier: str
    suite_specification: SuiteSpec
    dataset_identifier: str
    dialect: EngineDialect = "duckdb"
    tabular_dataframe: pd.DataFrame | None = None

    @property
    def view_name(self) -> str:
        """Alias for `virtual_table_identifier` (supports both DuckDB views and 3-part catalog paths)."""
        return self.virtual_table_identifier

    @property
    def con(self) -> SqlExecutionEngine:
        """Backwards-compatible alias for check implementations calling `context.con.execute(...)`."""
        return self.engine

    @property
    def duckdb_connection(self) -> SqlExecutionEngine:
        """Legacy alias preserved for callers still referencing `context.duckdb_connection`."""
        return self.engine

    def get_in_memory_dataframe(self) -> pd.DataFrame:
        """Return an in-memory DataFrame if explicitly attached, or fail fast to prevent silent empty scans.

        Raising RuntimeError instead of returning an empty DataFrame prevents checks from
        falsely failing column-existence checks when running in pure SQL / Databricks mode.
        """
        if self.tabular_dataframe is None:
            raise RuntimeError(
                f"No in-memory DataFrame is attached for '{self.virtual_table_identifier}'. "
                "Refactor the check to use SQL pushdown via `context.con` for DuckDB/Databricks compatibility."
            )
        return self.tabular_dataframe

    def format_relation(self, relation_name: str | None = None) -> str:
        """Validate and quote a 1-part view or 3-part `catalog.schema.table` for the active dialect."""
        target = (
            self.virtual_table_identifier if relation_name is None else relation_name
        )
        quote_char = "`" if self.dialect == "databricks" else '"'
        return quote_relation(target, quote_char=quote_char)

    def execute_sql_query(self, sql_query: str) -> pd.DataFrame:
        """Run a read-only SQL query against the active engine and return aggregated results as a DataFrame."""
        cursor = cast(Any, self.engine).execute(sql_query)
        if hasattr(cursor, "df"):
            return cursor.df()
        if not hasattr(cursor, "fetchall"):
            # Name the type so a raw Spark frame (an unwrapped engine) is obvious
            raise CheckExecutionError(
                f"Engine returned {type(cursor).__name__}; expected a result with "
                ".df() or .fetchall(). Wrap Spark sessions in DatabricksSparkAdapter."
            )
        rows = cursor.fetchall()
        columns = (
            [desc[0] for desc in cursor.description]
            if getattr(cursor, "description", None)
            else []
        )
        return pd.DataFrame(rows, columns=columns)

    def _fetch_relation_rows(self, query: str, error_context: str) -> list[Any]:
        """Validate target relation outside try/except and run a metadata query with error wrapping."""
        self.format_relation()
        try:
            return self.engine.execute(query).fetchall()
        except Exception as exc:
            raise CheckExecutionError(
                f"{error_context} for relation '{self.virtual_table_identifier}'. "
                f"Cause: {exc}"
            ) from exc

    def get_column_types(self) -> dict[str, str]:
        """Return a mapping of raw column names to raw engine data types for the target relation."""
        safe_identifier = self.format_relation()
        if self.dialect == "databricks":
            rows = self._fetch_relation_rows(
                f"DESCRIBE {safe_identifier}",
                "Failed to inspect column types",
            )
            pairs = [
                (str(row[0]).strip(), str(row[1]).strip())
                for row in _describe_data_rows(rows)
                if len(row) >= 2 and row[1] is not None
            ]
        else:
            rows = self._fetch_relation_rows(
                f"PRAGMA table_info({safe_identifier});",
                "Failed to inspect column types",
            )
            pairs = [
                (str(row[1]).strip(), str(row[2]).strip())
                for row in rows
                if row and len(row) >= 3 and row[1] is not None and row[2] is not None
            ]

        if not pairs:
            raise CheckExecutionError(
                f"Dataset relation '{self.virtual_table_identifier}' does not exist or is empty."
            )

        column_types: dict[str, str] = {}
        for col_name, raw_dtype in pairs:
            if col_name in column_types:
                raise CheckExecutionError(
                    f"Duplicate column '{col_name}' found while inspecting relation '{self.virtual_table_identifier}'."
                )
            column_types[col_name] = raw_dtype

        return column_types

    def get_table_columns(self) -> set[str]:
        """Verify the target relation exists and return its available column names.

        Centralizes dialect-aware catalog inspection across DuckDB and Databricks Unity
        Catalog so checks fail fast with CheckExecutionError during Stage 1 (`pre_check`)
        before executing expensive scans.

        Raises:
            CheckConfigurationError: If `virtual_table_identifier` is malformed.
            CheckExecutionError: If the relation does not exist, cannot be inspected,
                or exposes zero fields.
        """
        safe_identifier = self.format_relation()

        if self.dialect == "databricks":
            rows = self._fetch_relation_rows(
                f"DESCRIBE {safe_identifier}",
                "Failed to inspect schema",
            )
            columns = {
                str(row[0]).strip()
                for row in _describe_data_rows(rows)
                if row and len(row) >= 1 and row[0] is not None and str(row[0]).strip()
            }
        else:
            rows = self._fetch_relation_rows(
                f"PRAGMA table_info({safe_identifier});",
                "Failed to inspect schema",
            )
            columns = {
                str(row[1]).strip()
                for row in rows
                if row and len(row) >= 2 and row[1] is not None and str(row[1]).strip()
            }

        if not columns:
            # Avoid the substring "column" so BaseCheck.evaluate() classifies this
            # as ReasonCode.DATASET_NOT_FOUND rather than ReasonCode.COLUMN_MISSING.
            raise CheckExecutionError(
                f"Dataset relation '{self.virtual_table_identifier}' does not exist or is empty."
            )

        return columns

    def sql_cast_string(self, column_expr: str) -> str:
        """Render a dialect-appropriate string cast expression for DuckDB or Databricks SQL."""
        target_type = "STRING" if self.dialect == "databricks" else "VARCHAR"
        return f"CAST({column_expr} AS {target_type})"

    def sql_regex_match(self, column_expr: str, pattern: str) -> str:
        """Render a dialect-safe boolean regex match expression for DuckDB or Databricks SQL.

        Note: `column_expr` must already be validated and quoted via `sql_utils.quote_column`.
        """
        if self.dialect == "databricks":
            # Databricks/Spark SQL treats backslash as an escape character inside '...' literals
            escaped = pattern.replace("\\", "\\\\").replace("'", "''")
            return f"regexp_like({column_expr}, '{escaped}')"
        escaped = pattern.replace("'", "''")
        return f"regexp_matches({column_expr}, '{escaped}')"

    def sql_valid_mdy_date(self, column_expr: str) -> str:
        """Render a dialect-safe MM/DD/YYYY calendar date validation expression.

        Note: `column_expr` must already be validated and quoted via `sql_utils.quote_column`.
        """
        if self.dialect == "databricks":
            return f"try_to_date({column_expr}, 'MM/dd/yyyy') IS NOT NULL"
        return f"try_strptime({column_expr}, '{MDY_DATE_FORMAT}') IS NOT NULL"

    @classmethod
    def initialize_context(
        cls,
        connection: SqlExecutionEngine,
        view_name: str,
        spec: SuiteSpec,
        target_path: str,
        dataframe: pd.DataFrame | None = None,
        dialect: EngineDialect = "duckdb",
    ) -> QualityGateExecutionContext:
        """Initialize the execution context for either local DuckDB or distributed Databricks runs.

        Args:
            connection: Active DuckDB connection, Databricks SQL connection, or DatabricksSparkAdapter.
            view_name: DuckDB view identifier or 3-part Unity Catalog table (`catalog.schema.table`).
            spec: Validated SuiteSpec governing the execution run.
            target_path: Logical dataset identifier or storage path.
            dataframe: Optional DataFrame (discouraged for large datasets; keep None for SQL pushdown).
            dialect: Target SQL engine dialect ('duckdb' or 'databricks').
        """
        if not isinstance(connection, SqlExecutionEngine):
            raise CheckConfigurationError(
                f"Engine must expose execute(); got {type(connection).__name__}. "
                "Wrap a SparkSession in DatabricksSparkAdapter."
            )
        return cls(
            engine=connection,
            virtual_table_identifier=view_name,
            suite_specification=spec,
            dataset_identifier=target_path,
            dialect=dialect,
            tabular_dataframe=dataframe,
        )
