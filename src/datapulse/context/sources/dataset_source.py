"""DatasetSource abstraction for dataset-to-engine view registration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Self

from datapulse.spec.specifications import BaseDatasetSpec


class DatasetSource(ABC):
    """Abstract base class representing a tabular dataset source."""

    @classmethod
    @abstractmethod
    def from_spec(cls, spec: BaseDatasetSpec, **kwargs: Any) -> Self:
        """Construct a source adapter from a validated dataset specification."""
        raise NotImplementedError

    @abstractmethod
    def register_view(self, con: Any, view_name: str) -> None:
        """Register this dataset as a virtual table/view in the provided engine."""
        raise NotImplementedError
