"""
Architectural Role:
Generic, type-safe registry supporting explicit registration, collision detection,
and entry-point plugin discovery.
"""

from __future__ import annotations

import importlib.metadata
import logging
from dataclasses import dataclass
from typing import Generic, TypeVar

logger = logging.getLogger(__name__)

K = TypeVar("K")  # Registry lookup key (e.g., str or type[BaseDatasetSpec])
V = TypeVar("V")  # Registered handler or adapter class


class DuplicateRegistrationError(ValueError):
    """Raised when distinct sources declare the same registry key."""


@dataclass(frozen=True)
class PluginRegistrationFailure:
    """A plugin entry point that could not be discovered or registered."""

    key: str | None
    entry_point: str | None
    exception_type: str
    message: str


class BaseRegistry(Generic[K, V]):
    """Reusable registry implementation eliminating duplicate lookup/collision logic."""

    def __init__(self, namespace: str, entry_point_group: str | None = None) -> None:
        self._namespace = namespace
        self._registry: dict[K, V] = {}
        self._registration_sources: dict[str, str] = {}
        self._plugin_failures: dict[str, list[PluginRegistrationFailure]] = {}
        self._plugin_discovery_failures: dict[str, PluginRegistrationFailure] = {}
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

    def _discover_plugins(self, group: str, *, reject_duplicates: bool = False) -> None:
        """Dynamically load external extensions registered via package entry points."""
        try:
            discovered = importlib.metadata.entry_points().select(group=group)
            discovered_names: set[str] = set()
            sources = (
                {
                    str(key): f"built-in {handler!r}"
                    for key, handler in self._registry.items()
                }
                if reject_duplicates
                else {}
            )
            for entry_point in discovered:
                key = entry_point.name
                if reject_duplicates:
                    distribution = getattr(entry_point, "dist", None)
                    package = (
                        distribution.metadata["Name"]
                        if distribution is not None
                        else "unknown distribution"
                    )
                    target = getattr(entry_point, "value", entry_point.name)
                    source = f"plugin {package} ({group}:{key} = {target})"
                    if key in sources:
                        raise DuplicateRegistrationError(
                            f"[{self._namespace}] Duplicate registration for "
                            f"{key!r}: {sources[key]} conflicts with {source}."
                        )
                    sources[key] = source
                if key in discovered_names:
                    err_type = "DuplicateEntryPointError"
                    message = f"Multiple plugin entry points declare '{key}'."
                    self._record_plugin_failure(
                        key, group, err_type, message, entry_point=entry_point.name
                    )
                    logger.error(
                        "Failed to load plugin '%s' in group '%s': %s",
                        entry_point.name,
                        group,
                        message,
                    )
                    continue
                discovered_names.add(key)

                try:
                    # Cast/register plugin under its declared entry-point name
                    self.register(entry_point.name, entry_point.load())  # type: ignore[arg-type]
                    if reject_duplicates:
                        self._registration_sources[key] = source
                except Exception as err:
                    self._record_plugin_failure(
                        key,
                        group,
                        type(err).__name__,
                        str(err),
                        entry_point=entry_point.name,
                    )
                    logger.error(
                        "Failed to load plugin '%s' in group '%s': %s",
                        entry_point.name,
                        group,
                        err,
                    )
        except DuplicateRegistrationError:
            raise
        except Exception as err:
            self._plugin_discovery_failures[group] = PluginRegistrationFailure(
                key=None,
                entry_point=None,
                exception_type=type(err).__name__,
                message=str(err),
            )
            logger.debug("Entry-point discovery skipped for '%s': %s", group, err)

    def _record_plugin_failure(
        self,
        key: str,
        group: str,
        exception_type: str,
        message: str,
        *,
        entry_point: str,
    ) -> None:
        self._plugin_failures.setdefault(key, []).append(
            PluginRegistrationFailure(
                key=key,
                entry_point=f"{group}:{entry_point}",
                exception_type=exception_type,
                message=message,
            )
        )

    def _plugin_failures_for(self, key: str) -> tuple[PluginRegistrationFailure, ...]:
        return tuple(self._plugin_failures.get(key, ()))

    def _plugin_discovery_failure_for(
        self, group: str
    ) -> PluginRegistrationFailure | None:
        return self._plugin_discovery_failures.get(group)
