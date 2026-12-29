"""Databricks SQL Warehouse SSO adapter conforming to SqlExecutionEngine."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Self

from datapulse.context.sources.dataset_source import DatasetSource
from datapulse.core.check_exceptions import CheckConfigurationError, CheckExecutionError
from datapulse.core.sql_utils import (
    quote_column,
    quote_relation,
    validate_sql_identifier,
)
from datapulse.spec.specifications import (
    BaseDatasetSpec,
    DatabricksDatasetSpec,
    DatabricksFilter,
)


@dataclass(frozen=True)
class DatabricksSqlWarehouseConfig:
    """Connection parameters for Databricks SQL Warehouse using SSO (OAuth/external browser)."""

    server_hostname: str
    http_path: str
    auth_type: str = "databricks-oauth"
    catalog: str | None = None
    schema_name: str | None = None

    def validate(self) -> None:
        if not self.server_hostname or not self.server_hostname.strip():
            raise CheckConfigurationError(
                "DatabricksSqlWarehouseConfig.server_hostname must be non-empty."
            )
        if not self.http_path or not self.http_path.strip():
            raise CheckConfigurationError(
                "DatabricksSqlWarehouseConfig.http_path must be non-empty."
            )


def _format_literal(value: Any) -> str:
    """Safely render a scalar SQL literal for read-only Unity Catalog filter predicates."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if "\x00" in text:
        raise CheckConfigurationError("Filter literal cannot contain NUL bytes.")
    escaped = text.replace("'", "''")
    return f"'{escaped}'"


def build_databricks_relation_query(spec: DatabricksDatasetSpec) -> str:
    """Build a filtered, bounded read-only relation query."""
    relation = quote_relation(
        f"{spec.catalog}.{spec.schema_name}.{spec.table_name}",
        quote_char="`",
    )
    if spec.version is not None:
        relation += f" VERSION AS OF {spec.version}"
    if spec.columns:
        projected = ", ".join(
            quote_column(col, strict_naming=False, quote_char="`")
            for col in spec.columns
        )
    else:
        projected = "*"

    where_clauses: list[str] = []
    for flt in spec.filters:
        where_clauses.append(_render_filter_clause(flt))

    sql = f"SELECT {projected} FROM {relation}"
    if where_clauses:
        sql += " WHERE " + " AND ".join(where_clauses)
    if spec.sample_size is not None:
        sql += f" LIMIT {int(spec.sample_size)}"
    return sql


@dataclass(frozen=True)
class DatabricksDatasetSource(DatasetSource):
    """Adapts a Databricks Unity Catalog table to the shared dataset-source interface."""

    spec: DatabricksDatasetSpec

    @classmethod
    def from_spec(cls, spec: BaseDatasetSpec, **kwargs: Any) -> Self:
        """Construct a source adapter from a validated Databricks dataset specification."""
        del kwargs
        if not isinstance(spec, DatabricksDatasetSpec):
            raise TypeError(
                f"{cls.__name__} expects DatabricksDatasetSpec, got {type(spec).__name__}."
            )
        return cls(spec=spec)

    def register_view(self, con: Any, view_name: str) -> None:
        """Register the source relation as a temporary view on the SQL engine."""
        validate_sql_identifier(view_name)
        quoted_view = quote_relation(view_name, quote_char="`")
        select_sql = build_databricks_relation_query(self.spec)
        sql = f"CREATE OR REPLACE TEMPORARY VIEW {quoted_view} AS {select_sql}"
        if con is None or not hasattr(con, "execute"):
            raise CheckConfigurationError(
                "DatabricksDatasetSource requires a SQL engine supporting execute()."
            )
        try:
            con.execute(sql)
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to register Databricks view '{view_name}' for '{self.spec.name}': {exc}"
            ) from exc


def pin_delta_snapshot(
    spec: DatabricksDatasetSpec,
    engine: Any,
) -> DatabricksDatasetSpec:
    """Validate a direct Delta relation and return its latest fixed table version."""
    relation = quote_relation(
        f"{spec.catalog}.{spec.schema_name}.{spec.table_name}",
        quote_char="`",
    )
    try:
        detail_cursor = engine.execute(f"DESCRIBE DETAIL {relation}")
        detail = detail_cursor.fetchone()
        if not detail:
            raise CheckExecutionError(
                f"Databricks returned no table details for '{relation}'."
            )
        table_format = str(detail[0]).strip().lower()
        if table_format != "delta":
            raise CheckConfigurationError(
                f"Databricks relation '{relation}' uses format '{table_format}'; "
                "only direct Delta tables are supported."
            )

        history_cursor = engine.execute(f"DESCRIBE HISTORY {relation} LIMIT 1")
        latest = history_cursor.fetchone()
        version = latest[0] if latest else None
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise CheckExecutionError(
                f"Databricks returned an invalid latest version for '{relation}'."
            )
    except (CheckConfigurationError, CheckExecutionError):
        raise
    except Exception as exc:
        raise CheckExecutionError(
            f"Unable to validate and pin Databricks relation '{relation}': {exc}"
        ) from exc

    return spec.model_copy(update={"version": version})


def get_databricks_session_user(engine: Any) -> str:
    """Return the authenticated Databricks principal or fail closed."""
    try:
        cursor = engine.execute("SELECT session_user()")
        row = cursor.fetchone()
    except Exception as exc:
        raise CheckExecutionError(
            f"Unable to obtain Databricks session_user(): {exc}"
        ) from exc

    actor = str(row[0]).strip() if row and row[0] is not None else ""
    if not actor:
        raise CheckExecutionError(
            "Databricks session_user() returned no authenticated principal."
        )
    return actor


def _render_filter_clause(flt: DatabricksFilter) -> str:
    validate_sql_identifier(flt.column)
    col_sql = quote_column(flt.column, strict_naming=False, quote_char="`")
    if flt.case_insensitive:
        if flt.operator != "=" or not isinstance(flt.value, str):
            raise CheckConfigurationError(
                "Case-insensitive Databricks filters require string equality."
            )
        return f"LOWER(TRIM(CAST({col_sql} AS STRING))) = LOWER({_format_literal(flt.value)})"
    if flt.operator == "RLIKE":
        # Spark string literals treat backslashes as escapes.
        pattern = str(flt.value).replace("\\", "\\\\")
        return (
            f"LOWER(TRIM(CAST({col_sql} AS STRING))) RLIKE {_format_literal(pattern)}"
        )
    if flt.operator == "IN":
        if not isinstance(flt.value, Sequence) or isinstance(flt.value, (str, bytes)):
            raise CheckConfigurationError(
                f"Filter operator 'IN' on column '{flt.column}' requires a non-empty sequence."
            )
        items = list(flt.value)
        if not items:
            raise CheckConfigurationError(
                f"Filter operator 'IN' on column '{flt.column}' cannot be empty."
            )
        rendered = ", ".join(_format_literal(item) for item in items)
        return f"{col_sql} IN ({rendered})"
    if flt.value is None:
        if flt.operator == "=":
            return f"{col_sql} IS NULL"
        if flt.operator == "!=":
            return f"{col_sql} IS NOT NULL"
        raise CheckConfigurationError(
            f"Operator '{flt.operator}' cannot be used with None on column '{flt.column}'."
        )
    return f"{col_sql} {flt.operator} {_format_literal(flt.value)}"


class DatabricksSqlWarehouseAdapter:
    """Thin DB-API wrapper exposing `execute()` and `close()` over a Databricks SQL connection."""

    def __init__(
        self,
        connection: Any,
        *,
        owns_connection: bool = True,
    ) -> None:
        if connection is None or not hasattr(connection, "cursor"):
            raise CheckConfigurationError(
                "DatabricksSqlWarehouseAdapter requires a DB-API connection with .cursor()."
            )
        self._connection = connection
        self._owns_connection = owns_connection

    @classmethod
    def from_sso(
        cls,
        config: DatabricksSqlWarehouseConfig,
        *,
        connector_factory: Callable[..., Any] | None = None,
    ) -> DatabricksSqlWarehouseAdapter:
        """Open an SSO-authenticated Databricks SQL Warehouse session without raw secrets."""
        config.validate()
        connect_fn = connector_factory
        if connect_fn is None:
            try:
                from databricks import sql as databricks_sql
            except ImportError as exc:
                raise CheckConfigurationError(
                    "databricks-sql-connector is required to connect to Databricks SQL Warehouse."
                ) from exc
            connect_fn = databricks_sql.connect

        connect_kwargs: dict[str, Any] = {
            "server_hostname": config.server_hostname,
            "http_path": config.http_path,
            "auth_type": config.auth_type,
        }
        if config.catalog:
            connect_kwargs["catalog"] = config.catalog
        if config.schema_name:
            connect_kwargs["schema"] = config.schema_name

        try:
            conn = connect_fn(**connect_kwargs)
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to establish SSO Databricks SQL Warehouse session: {exc}"
            ) from exc
        return cls(conn, owns_connection=True)

    def execute(self, query: str) -> Any:
        """Execute a read-only SQL statement and return a DB-API cursor."""
        cursor = self._connection.cursor()
        cursor.execute(query)
        return cursor

    def close(self) -> None:
        """Close the underlying SQL Warehouse session if owned by this adapter."""
        if self._owns_connection and hasattr(self._connection, "close"):
            self._connection.close()
