"""Check registry supporting built-in registration and entry-point discovery."""

import importlib.metadata
import logging

from datapulse.core.checks.base_check import BaseCheck
from datapulse.core.checks.builtin import NullCountCheck

logger = logging.getLogger(__name__)


class CheckRegistry:
    """Registry for mapping check type strings to BaseCheck implementations."""

    def __init__(self) -> None:
        self._registry: dict[str, type[BaseCheck]] = {}
        self._register_builtins()
        self._discover_plugins()

    def _register_builtins(self) -> None:
        """Register core built-in check types."""
        self.register("null_count", NullCountCheck)

    def register(self, check_type: str, cls: type[BaseCheck]) -> None:
        """Register a check implementation class with collision detection."""
        if check_type in self._registry:
            existing = self._registry[check_type]
            if existing != cls:
                raise ValueError(
                    f"Check type collision: '{check_type}' is already registered to {existing.__name__}, "
                    f"cannot override with {cls.__name__}."
                )
        self._registry[check_type] = cls

    def _discover_plugins(self) -> None:
        """Discover and register check plugins via entry points."""
        group = "datapulse.checks"
        try:
            discovered = importlib.metadata.entry_points().select(group=group)

            for entry_point in discovered:
                try:
                    plugin_cls = entry_point.load()
                    self.register(entry_point.name, plugin_cls)
                except Exception as e:
                    logger.error(
                        "Failed to load check plugin '%s': %s",
                        entry_point,
                        e,
                    )
        except Exception as e:
            logger.debug("Failed to discover entry points for group '%s': %s", group, e)

    def resolve(self, check_type: str) -> type[BaseCheck]:
        """Resolve a check type string to its corresponding BaseCheck class.

        Raises:
            KeyError: If the check type is unknown.
        """
        if check_type not in self._registry:
            raise KeyError(f"Unknown check type: '{check_type}'")
        return self._registry[check_type]
