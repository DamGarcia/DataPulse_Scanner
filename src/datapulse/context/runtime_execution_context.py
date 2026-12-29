"""Runtime execution context bridging local DuckDB engines and distributed Databricks catalogs."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, cast, runtime_checkable

from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.check_validation import normalize_column_selection
from datapulse.core.domain_patterns import MDY_DATE_FORMAT
from datapulse.core.sql_utils import quote_relation

if TYPE_CHECKING:
    from datapulse.spec.specifications import SuiteSpec

EngineDialect = Literal["duckdb", "databricks"]


@runtime_checkable
class SqlExecutionEngine(Protocol):
    """Minimal DB-API / engine interface satisfied by DuckDB, Databricks SQL, and Spark adapters."""

    def execute(self, query: str) -> Any:
        """Execute a read-only SQL query and return a cursor or result handle."""
        raise NotImplementedError(
            "SqlExecutionEngine.execute must be implemented by adapters."
        )


class DatabricksSparkAdapter:
    """Thin adapter wrapping a PySpark SparkSession to match the SqlExecutionEngine protocol."""

    def __init__(self, spark_session: Any) -> None:
        self._spark = spark_session

    def execute(self, query: str) -> _SparkCursorProxy:
        """Run a SQL query against the active SparkSession and return a cursor-like proxy."""
        return _SparkCursorProxy(self._spark.sql(query))


class _SparkCursorProxy:
    """Normalizes PySpark DataFrame results to standard DB-API cursor methods."""

    def __init__(self, spark_df: Any) -> None:
        self._spark_df = spark_df
        column_names = getattr(spark_df, "columns", None)
        self.description = (
            [(str(name), None, None, None, None, None, None) for name in column_names]
            if isinstance(column_names, (list, tuple))
            else None
        )

    def fetchone(self) -> tuple[Any, ...] | None:
        """Return the first row of the result set as a tuple, or None if empty."""
        rows = self._spark_df.take(1)
        return tuple(rows[0]) if rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        """Return all rows of the result set as a list of tuples."""
        return [tuple(row) for row in self._spark_df.collect()]


def _describe_data_rows(rows: list[Any]) -> list[Any]:
    """Return only the column rows of a DESCRIBE result, dropping metadata sections."""
    data: list[Any] = []
    for row in rows:
        name = str(row[0]).strip() if row and row[0] is not None else ""
        if not name or name.startswith("#"):
            break
        data.append(row)
    return data


@dataclass(frozen=True)
class RuntimeExecutionContext:
    """Runtime resources and relation bindings for a single validation run."""

    engine: SqlExecutionEngine
    virtual_table_identifier: str
    suite_specification: SuiteSpec
    dataset_identifier: str
    dialect: EngineDialect = "duckdb"
    approved_relation: str | None = None
    _schema_cache: dict[tuple[int, str, str], tuple[tuple[str, str], ...]] = field(
        default_factory=dict, repr=False, compare=False
    )
    _selected_columns: tuple[str, ...] | None = None

    @property
    def view_name(self) -> str:
        """Alias for `virtual_table_identifier`."""
        return self.virtual_table_identifier

    @property
    def con(self) -> SqlExecutionEngine:
        """Provide the backwards-compatible execution-context alias."""
        return self.engine

    @property
    def duckdb_connection(self) -> SqlExecutionEngine:
        """Legacy alias preserved for callers still referencing `context.duckdb_connection`."""
        return self.engine

    def format_relation(self, relation_name: str | None = None) -> str:
        """Validate and quote a relation for the active SQL dialect."""
        target = (
            self.virtual_table_identifier if relation_name is None else relation_name
        )
        quote_char = "`" if self.dialect == "databricks" else '"'
        return quote_relation(target, quote_char=quote_char)

    def execute_sql_query(self, sql_query: str) -> list[dict[str, Any]]:
        """Execute SQL and return rows as column-name mappings."""
        try:
            cursor = cast(Any, self.engine).execute(sql_query)
        except CheckExecutionError:
            raise
        except Exception as exc:
            raise CheckExecutionError(
                f"SQL query failed on relation '{self.virtual_table_identifier}': {exc}"
            ) from exc

        if cursor is None:
            raise CheckExecutionError(
                f"Engine returned None for query on relation '{self.virtual_table_identifier}'."
            )
        if not hasattr(cursor, "fetchall"):
            raise CheckExecutionError(
                f"Engine returned {type(cursor).__name__}; expected .fetchall()."
            )
        rows = cursor.fetchall()
        columns = (
            [desc[0] for desc in cursor.description]
            if getattr(cursor, "description", None)
            else []
        )
        if not columns:
            return [{str(i): value for i, value in enumerate(row)} for row in rows]
        return [dict(zip(columns, row, strict=True)) for row in rows]

    def _fetch_relation_rows(self, query: str, error_context: str) -> list[Any]:
        """Validate the relation and wrap metadata-query failures."""
        self.format_relation()
        try:
            cursor = self.engine.execute(query)
            if not hasattr(cursor, "fetchall"):
                raise CheckExecutionError(
                    f"Engine returned {type(cursor).__name__}; expected a cursor with .fetchall()."
                )
            rows = cast(Any, cursor.fetchall())
            if not isinstance(rows, list):
                raise CheckExecutionError(
                    f"Engine returned {type(rows).__name__}; expected a list of rows."
                )
            return rows
        except CheckExecutionError:
            raise
        except Exception as exc:
            raise CheckExecutionError(
                f"{error_context} for relation '{self.virtual_table_identifier}'. Cause: {exc}"
            ) from exc

    def _inspect_relation_columns(self, error_context: str) -> list[tuple[str, str]]:
        """Inspect column names and raw engine types for the target relation."""
        cache_key = (id(self.engine), self.dialect, self.virtual_table_identifier)
        if cache_key in self._schema_cache:
            return list(self._schema_cache[cache_key])
        safe_identifier = self.format_relation()
        if self.dialect == "databricks":
            rows = self._fetch_relation_rows(
                f"DESCRIBE {safe_identifier}",
                error_context,
            )
            pairs = [
                (
                    str(row[0]).strip(),
                    str(row[1]).strip() if len(row) >= 2 and row[1] is not None else "",
                )
                for row in _describe_data_rows(rows)
                if row and len(row) >= 1 and row[0] is not None and str(row[0]).strip()
            ]
        else:
            rows = self._fetch_relation_rows(
                f"PRAGMA table_info({safe_identifier});",
                error_context,
            )
            pairs = [
                (
                    str(row[1]).strip(),
                    str(row[2]).strip() if len(row) >= 3 and row[2] is not None else "",
                )
                for row in rows
                if row and len(row) >= 2 and row[1] is not None and str(row[1]).strip()
            ]

        if not pairs:
            raise CheckExecutionError(
                f"Dataset relation '{self.virtual_table_identifier}' does not exist or is empty."
            )
        self._schema_cache[cache_key] = tuple(pairs)
        return pairs

    def get_column_types(self) -> dict[str, str]:
        """Return a mapping of raw column names to raw engine data types for the target relation."""
        pairs = self._inspect_relation_columns("Failed to inspect column types")
        column_types: dict[str, str] = {}
        for col_name, raw_dtype in pairs:
            if not raw_dtype:
                raise CheckExecutionError(
                    f"Missing data type for column '{col_name}' in relation "
                    f"'{self.virtual_table_identifier}'."
                )
            if col_name in column_types:
                raise CheckExecutionError(
                    f"Duplicate column '{col_name}' found while inspecting relation "
                    f"'{self.virtual_table_identifier}'."
                )
            column_types[col_name] = raw_dtype
        return column_types

    def get_table_columns(self) -> set[str]:
        """Verify the target relation exists and return its available column names."""
        pairs = self._inspect_relation_columns("Failed to inspect schema")
        return {col_name for col_name, _ in pairs}

    def require_columns(
        self,
        columns: Sequence[str],
        *,
        available_columns: Collection[str] | None = None,
    ) -> None:
        """Validate required column names against the effective dataset schema."""
        available = (
            self.get_table_columns() if available_columns is None else available_columns
        )
        missing = list(
            dict.fromkeys(column for column in columns if column not in available)
        )
        if missing:
            if len(missing) == 1:
                message = (
                    f"COLUMN_MISSING: Column {missing[0]!r} does not exist "
                    f"in dataset view '{self.view_name}'."
                )
            else:
                message = (
                    f"COLUMN_MISSING: Columns {missing!r} do not exist "
                    f"in dataset view '{self.view_name}'."
                )
            available_names = sorted(available)
            raise CheckValidationError(
                f"{message} Available columns: {available_names!r}.",
                details={
                    "missing_columns": missing,
                    "available_columns": available_names,
                    "columns": missing,
                    "relation": self.virtual_table_identifier,
                    "dialect": self.dialect,
                },
            )

    @property
    def selected_columns(self) -> tuple[str, ...]:
        """Return the check's selected columns, or all dataset columns by default."""
        if self._selected_columns is not None:
            return self._selected_columns
        return tuple(sorted(self.get_table_columns()))

    def with_column_selection(
        self, columns: Sequence[str] | None, exclude_columns: Sequence[str]
    ) -> Self:
        """Return a context with validated, check-specific column selection."""
        requested = None if columns is None else normalize_column_selection(columns)
        if requested is not None and not requested:
            raise CheckConfigurationError("columns must contain at least one name.")
        exclusions = normalize_column_selection(exclude_columns)
        available = self.get_table_columns()
        configured = requested if requested is not None else sorted(available)
        selected = tuple(column for column in configured if column not in exclusions)
        if not selected:
            raise CheckConfigurationError("No columns remain after exclusions.")
        self.require_columns(selected, available_columns=available)
        return replace(self, _selected_columns=selected)

    def sql_cast_string(self, column_expr: str) -> str:
        """Render a dialect-appropriate string cast expression for DuckDB or Databricks SQL."""
        target_type = "STRING" if self.dialect == "databricks" else "VARCHAR"
        return f"CAST({column_expr} AS {target_type})"

    def sql_regex_match(self, column_expr: str, pattern: str) -> str:
        """Render a dialect-safe boolean regex match expression for DuckDB or Databricks SQL."""
        if self.dialect == "databricks":
            escaped = pattern.replace("\\", "\\\\").replace("'", "''")
            return f"regexp_like({column_expr}, '{escaped}')"
        escaped = pattern.replace("'", "''")
        return f"regexp_matches({column_expr}, '{escaped}')"

    def sql_valid_mdy_date(self, column_expr: str) -> str:
        """Render a dialect-safe DD/MM/YYYY calendar date validation expression."""
        if self.dialect == "databricks":
            return f"try_to_date({column_expr}, 'dd/MM/yyyy') IS NOT NULL"
        return f"try_strptime({column_expr}, '{MDY_DATE_FORMAT}') IS NOT NULL"

    @classmethod
    def initialize_context(
        cls,
        connection: SqlExecutionEngine,
        view_name: str,
        spec: SuiteSpec,
        target_path: str,
        dialect: EngineDialect = "duckdb",
        approved_relation: str | None = None,
    ) -> RuntimeExecutionContext:
        """Initialize a local DuckDB or distributed Databricks context."""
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
            approved_relation=approved_relation,
        )


QualityGateExecutionContext = RuntimeExecutionContext
