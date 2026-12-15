from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import duckdb

from datapulse.context.sources.csv_source import CsvDatasetSource
from datapulse.context.sources.databricks_source import build_databricks_relation_query
from datapulse.context.sources.duckdb_source import DuckDBDatasetSource
from datapulse.core.check_exceptions import CheckConfigurationError, CheckExecutionError
from datapulse.core.registry import BaseRegistry
from datapulse.core.sql_utils import quote_relation, validate_sql_identifier
from datapulse.spec.specifications import (
    BaseDatasetSpec,
    CsvDatasetSpec,
    DatabricksDatasetSpec,
    DuckDBDatasetSpec,
)

SqlConnectionEngine = Any


class BaseDatasetLoader(ABC):
    """Abstract contract all dataset I/O adapters must satisfy."""

    def __init__(self, **loader_kwargs: Any) -> None:
        self.loader_kwargs = loader_kwargs

    @abstractmethod
    def register_view(
        self,
        spec: BaseDatasetSpec,
        con: duckdb.DuckDBPyConnection | SqlConnectionEngine,
        view_name: str,
    ) -> None:
        """Materialize or register the dataset specified by `spec` on the target engine."""
        raise NotImplementedError


class CsvDatasetLoader(BaseDatasetLoader):
    """Delegates CSV view registration to `CsvDatasetSource`."""

    def register_view(
        self,
        spec: BaseDatasetSpec,
        con: duckdb.DuckDBPyConnection | SqlConnectionEngine,
        view_name: str,
    ) -> None:
        if not isinstance(spec, CsvDatasetSpec):
            raise TypeError(
                f"{type(self).__name__} expects CsvDatasetSpec, got {type(spec).__name__}."
            )
        if not isinstance(con, duckdb.DuckDBPyConnection):
            raise TypeError(
                f"{type(self).__name__} expects duckdb.DuckDBPyConnection, got {type(con).__name__}."
            )
        source = CsvDatasetSource.from_spec(spec, **self.loader_kwargs)
        source.register_view(con, view_name)


class DuckDBDatasetLoader(BaseDatasetLoader):
    """Delegates DuckDB view registration to `DuckDBDatasetSource`."""

    def register_view(
        self,
        spec: BaseDatasetSpec,
        con: duckdb.DuckDBPyConnection | SqlConnectionEngine,
        view_name: str,
    ) -> None:
        if not isinstance(spec, DuckDBDatasetSpec):
            raise TypeError(
                f"{type(self).__name__} expects DuckDBDatasetSpec, got {type(spec).__name__}."
            )
        if not isinstance(con, duckdb.DuckDBPyConnection):
            raise TypeError(
                f"{type(self).__name__} expects duckdb.DuckDBPyConnection, got {type(con).__name__}."
            )
        source = DuckDBDatasetSource.from_spec(spec, **self.loader_kwargs)
        source.register_view(con, view_name)


class DatabricksDatasetLoader(BaseDatasetLoader):
    """Registers or materializes a `DatabricksDatasetSpec` against a SQL connection engine."""

    def register_view(
        self,
        spec: BaseDatasetSpec,
        con: duckdb.DuckDBPyConnection | SqlConnectionEngine,
        view_name: str,
    ) -> None:
        if not isinstance(spec, DatabricksDatasetSpec):
            raise TypeError(
                f"{type(self).__name__} expects DatabricksDatasetSpec, got {type(spec).__name__}."
            )
        if (
            isinstance(con, duckdb.DuckDBPyConnection)
            or con is None
            or not hasattr(con, "execute")
        ):
            raise CheckConfigurationError(
                f"{type(self).__name__} requires a SQL connection engine supporting .execute(query)."
            )
        validate_sql_identifier(view_name)
        quoted_view = quote_relation(view_name, quote_char="`")

        if spec.filters or spec.columns or spec.sample_size is not None:
            select_sql = build_databricks_relation_query(spec)
            sql = f"CREATE OR REPLACE TEMPORARY VIEW {quoted_view} AS {select_sql}"
        else:
            qualified_table = f"{spec.catalog}.{spec.schema_name}.{spec.table_name}"
            quoted_table = quote_relation(qualified_table, quote_char="`")
            sql = f"CREATE OR REPLACE TEMPORARY VIEW {quoted_view} AS SELECT * FROM {quoted_table}"

        try:
            con.execute(sql)
        except Exception as exc:
            raise CheckExecutionError(
                f"Failed to register Databricks view '{view_name}' for '{spec.name}': {exc}"
            ) from exc


class DatasetLoaderRegistry(
    BaseRegistry[type[BaseDatasetSpec], type[BaseDatasetLoader]]
):
    """Maps dataset specification classes to loader classes."""

    def __init__(self, *, register_placeholders: bool = True) -> None:
        super().__init__(namespace="loaders", entry_point_group="datapulse.loaders")
        if register_placeholders:
            self._register_defaults()

    def _register_defaults(self) -> None:
        """Register each known dataset specification with its dedicated loader."""
        self.register(CsvDatasetSpec, CsvDatasetLoader, allow_override=True)
        self.register(DuckDBDatasetSpec, DuckDBDatasetLoader, allow_override=True)
        self.register(
            DatabricksDatasetSpec, DatabricksDatasetLoader, allow_override=True
        )

    def get_loader(
        self, spec: BaseDatasetSpec, **loader_kwargs: Any
    ) -> BaseDatasetLoader:
        """Resolve the most specific registered loader via deterministic MRO walk."""
        for cls in type(spec).__mro__:
            if cls in self._registry:
                loader_cls = self._registry[cls]
                return loader_cls(**loader_kwargs)

        raise KeyError(
            f"[{self._namespace}] No loader registered for specification type "
            f"'{type(spec).__name__}'."
        )
