"""Contract for persisting schema baseline history."""

from typing import Protocol

from datapulse.core.schema_baseline import SchemaBaseline


class BaselineConflictError(RuntimeError):
    """Raised when (dataset_name, version) already exists."""


class BaselineStore(Protocol):
    """Persistence port for append-only baseline history."""

    def get_latest(self, dataset_name: str) -> SchemaBaseline | None:
        """Return the highest-version baseline, or None if none exists."""
        ...

    def append(self, baseline: SchemaBaseline) -> None:
        """Append a baseline, raising BaselineConflictError on a duplicate key."""
        ...
