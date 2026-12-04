"""Dataset loader contract, source delegation adapters, and MRO registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import duckdb

from datapulse.core.registry import BaseRegistry
from datapulse.execution.sources.csv_source import CsvDatasetSource
from datapulse.execution.sources.duckdb_source import DuckDBDatasetSource
from datapulse.spec.specifications import (
    BaseDatasetSpec,
    CsvDatasetSpec,
    DatabricksDatasetSpec,
    DuckDBDatasetSpec,
)


class BaseDatasetLoader(ABC):
    """Abstract contract all dataset I/O adapters must satisfy."""

    def __init__(self, **loader_kwargs: Any) -> None:
        self.loader_kwargs = loader_kwargs

    @abstractmethod
    def register_view(
        self,
        spec: BaseDatasetSpec,
        con: duckdb.DuckDBPyConnection,
        view_name: str,
    ) -> None:
        """Materialize or register the dataset specified by `spec` into DuckDB."""
        raise NotImplementedError


class CsvDatasetLoader(BaseDatasetLoader):
    """Delegates CSV view registration to `CsvDatasetSource`."""

    def register_view(
        self,
        spec: BaseDatasetSpec,
        con: duckdb.DuckDBPyConnection,
        view_name: str,
    ) -> None:
        if not isinstance(spec, CsvDatasetSpec):
            raise TypeError(
                f"{type(self).__name__} expects CsvDatasetSpec, got {type(spec).__name__}."
            )
        source = CsvDatasetSource.from_spec(spec, **self.loader_kwargs)
        source.register_view(con, view_name)


class DuckDBDatasetLoader(BaseDatasetLoader):
    """Delegates DuckDB view registration to `DuckDBDatasetSource`."""

    def register_view(
        self,
        spec: BaseDatasetSpec,
        con: duckdb.DuckDBPyConnection,
        view_name: str,
    ) -> None:
        if not isinstance(spec, DuckDBDatasetSpec):
            raise TypeError(
                f"{type(self).__name__} expects DuckDBDatasetSpec, got {type(spec).__name__}."
            )
        source = DuckDBDatasetSource.from_spec(spec, **self.loader_kwargs)
        source.register_view(con, view_name)


class DatabricksDatasetLoader(BaseDatasetLoader):
    """Placeholder loader for `DatabricksDatasetSpec` until a concrete loader is implemented."""

    def register_view(
        self,
        spec: BaseDatasetSpec,
        con: duckdb.DuckDBPyConnection,
        view_name: str,
    ) -> None:
        if not isinstance(spec, DatabricksDatasetSpec):
            raise TypeError(
                f"{type(self).__name__} expects DatabricksDatasetSpec, got {type(spec).__name__}."
            )
        raise NotImplementedError(
            f"DatabricksDatasetLoader execution for '{type(spec).__name__}' is not yet implemented."
        )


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
