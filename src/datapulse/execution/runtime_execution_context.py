"""Runtime execution context bridging local DuckDB engines and distributed Databricks catalogs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, runtime_checkable

import pandas as pd

from datapulse.checks.domain_patterns import MDY_DATE_FORMAT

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
        raise NotImplementedError("SqlExecutionEngine.execute must be implemented by adapters.")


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

    def execute_sql_query(self, sql_query: str) -> pd.DataFrame:
        """Run a read-only SQL query against the active engine and return aggregated results as a DataFrame."""
        cursor = cast(Any, self.engine).execute(sql_query)
        if hasattr(cursor, "df"):
            return cursor.df()
        # Fallback for standard PEP 249 DB-API cursors (e.g., databricks-sql-connector)
        rows = cursor.fetchall()
        columns = (
            [desc[0] for desc in cursor.description]
            if getattr(cursor, "description", None)
            else []
        )
        return pd.DataFrame(rows, columns=columns)

    def get_table_columns(self) -> set[str]:
        """Inspect target table/view schema across both DuckDB and Databricks Unity Catalog."""
        safe_identifier = ".".join(
            f'"{part}"' if self.dialect == "duckdb" else f"`{part}`"
            for part in self.virtual_table_identifier.split(".")
        )
        rows = self.engine.execute(f"DESCRIBE {safe_identifier}").fetchall()
        # Filter out Databricks partition metadata headers (e.g., '# Partition Information')
        return {
            str(row[0]).strip()
            for row in rows
            if row and row[0] and not str(row[0]).startswith("#")
        }

    def sql_regex_match(self, column_expr: str, pattern: str) -> str:
        """Render a dialect-safe boolean regex match expression for DuckDB or Databricks SQL."""
        escaped = pattern.replace("'", "''")
        if self.dialect == "databricks":
            return f"regexp_like({column_expr}, '{escaped}')"
        return f"regexp_matches({column_expr}, '{escaped}')"

    def sql_valid_mdy_date(self, column_expr: str) -> str:
        """Render a dialect-safe MM/DD/YYYY calendar date validation expression."""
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
        return cls(
            engine=connection,
            virtual_table_identifier=view_name,
            suite_specification=spec,
            dataset_identifier=target_path,
            dialect=dialect,
            tabular_dataframe=dataframe,
        )
