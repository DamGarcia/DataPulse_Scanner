"""
Architectural Role:
Defines the abstract I/O adapter contract (BaseDatasetLoader) and a safe fail-fast
placeholder (UnimplementedDatasetLoader) so the registry and downstream engine
compile and pass strict type-checking while concrete loaders are being redesigned.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import duckdb

from datapulse.core.registry import BaseRegistry
from datapulse.spec.specifications import (
    BaseDatasetSpec,
    CsvDatasetSpec,
    DatabricksDatasetSpec,
)

# ============================================================================
# 1. Abstract Loader Contract & Safe Placeholder
# ============================================================================


class BaseDatasetLoader(ABC):
    """Abstract contract all dataset I/O adapters must satisfy."""

    def __init__(self, **loader_kwargs: Any) -> None:
        # Store optional runtime configuration (e.g., spark_session, storage_options)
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


class UnimplementedDatasetLoader(BaseDatasetLoader):
    """
    Fail-fast placeholder adapter used while concrete loaders are under migration.
    Prevents ImportError/NameError at startup while surfacing a clear domain error
    if execution is actually attempted.
    """

    def register_view(
        self,
        spec: BaseDatasetSpec,
        con: duckdb.DuckDBPyConnection,
        view_name: str,
    ) -> None:
        raise NotImplementedError(
            f"Loader execution for '{type(spec).__name__}' is not yet implemented "
            f"for the updated specification schema."
        )


# ============================================================================
# 2. Decoupled Loader Registry
# ============================================================================


class DatasetLoaderRegistry(
    BaseRegistry[type[BaseDatasetSpec], type[BaseDatasetLoader]]
):
    """Maps dataset specification classes to concrete I/O adapter classes."""

    def __init__(self, *, register_placeholders: bool = True) -> None:
        super().__init__(namespace="loaders", entry_point_group="datapulse.loaders")
        if register_placeholders:
            self._register_defaults()

    def _register_defaults(self) -> None:
        """
        Bind known specs to fail-fast placeholders until concrete loaders are rebuilt.
        Call `registry.register(CsvDatasetSpec, NewCsvLoader, allow_override=True)`
        as each concrete adapter comes online.
        """
        self.register(CsvDatasetSpec, UnimplementedDatasetLoader)
        self.register(DatabricksDatasetSpec, UnimplementedDatasetLoader)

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
