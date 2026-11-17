"""
Architectural Role:
Generic, type-safe registry supporting explicit registration, collision detection,
and entry-point plugin discovery.
"""

from __future__ import annotations

import importlib.metadata
import logging
from typing import Generic, TypeVar

logger = logging.getLogger(__name__)

K = TypeVar("K")  # Registry lookup key (e.g., str or type[BaseDatasetSpec])
V = TypeVar("V")  # Registered handler or adapter class


class BaseRegistry(Generic[K, V]):
    """Reusable registry implementation eliminating duplicate lookup/collision logic."""

    def __init__(self, namespace: str, entry_point_group: str | None = None) -> None:
        self._namespace = namespace
        self._registry: dict[K, V] = {}
        if entry_point_group:
            self._discover_plugins(entry_point_group)

    def register(self, key: K, handler: V, *, allow_override: bool = False) -> None:
        """Register a mapping while preventing silent accidental overwrites."""
        if not allow_override and key in self._registry:
            existing = self._registry[key]
            if existing != handler:
                raise ValueError(
                    f"[{self._namespace}] Collision for '{key}': already bound to "
                    f"{existing}, cannot override with {handler}."
                )
        self._registry[key] = handler

    def resolve(self, key: K) -> V:
        """Retrieve a registered handler by exact key."""
        if key not in self._registry:
            raise KeyError(f"[{self._namespace}] No handler registered for '{key}'.")
        return self._registry[key]

    def _discover_plugins(self, group: str) -> None:
        """Dynamically load external extensions registered via package entry points."""
        try:
            discovered = importlib.metadata.entry_points().select(group=group)
            for entry_point in discovered:
                try:
                    # Cast/register plugin under its declared entry-point name
                    self.register(entry_point.name, entry_point.load())  # type: ignore[arg-type]
                except Exception as err:
                    logger.error(
                        "Failed to load plugin '%s' in group '%s': %s",
                        entry_point.name,
                        group,
                        err,
                    )
        except Exception as err:
            logger.debug("Entry-point discovery skipped for '%s': %s", group, err)
