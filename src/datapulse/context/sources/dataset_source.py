"""DatasetSource abstraction for zero-copy DuckDB view registration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    import duckdb

from datapulse.spec.specifications import BaseDatasetSpec


class DatasetSource(ABC):
    """Abstract base class representing a tabular data source for DuckDB execution."""

    @classmethod
    @abstractmethod
    def from_spec(cls, spec: BaseDatasetSpec, **kwargs: Any) -> Self:
        """Construct a source adapter from a validated dataset specification."""
        raise NotImplementedError

    @abstractmethod
    def register_view(self, con: duckdb.DuckDBPyConnection, view_name: str) -> None:
        """Register this dataset as a virtual table/view in the provided DuckDB connection."""
        raise NotImplementedError
