"""DatasetSource abstraction for zero-copy DuckDB view registration."""

from abc import ABC, abstractmethod
from typing import Any


class DatasetSource(ABC):
    """Abstract base class representing a tabular data source for DuckDB execution."""

    @abstractmethod
    def register_view(self, con: Any, view_name: str) -> None:
        """Register this dataset as a virtual table/view in the provided DuckDB connection."""
        pass
