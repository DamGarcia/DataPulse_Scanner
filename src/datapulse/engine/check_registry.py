"""Check registry supporting built-in registration, evaluator adapters, and entry-point discovery."""

from __future__ import annotations

import importlib.metadata
import logging
from typing import Any

from datapulse.engine.evaluators.levenshtein_near_match import evaluate_levenshtein
from src.datapulse.engine.evaluators.reference_domain import evaluate_reference_domain

from src.datapulse.engine.evaluators.normalization_cluster import evaluate_cluster
from src.datapulse.engine.evaluators.pattern_compliance import evaluate_patterns

logger = logging.getLogger(__name__)


class CheckRegistry:
    """Registry mapping specification check type strings to callable evaluators."""

    def __init__(self) -> None:
        self._registry: dict[str, Any] = {}
        self._register_builtins()
        self._discover_plugins()

    def _register_builtins(self) -> None:
        """Register built-in check types mirroring specifications.BUILTIN_CHECK_TYPES."""
        try:
            self.register("cross_table_comparison", evaluate_reference_domain)
            self.register("cluster_detection", evaluate_cluster)
            self.register("levenshtein_match", evaluate_levenshtein)
            self.register("data_pattern_anomaly", evaluate_patterns)
        except ImportError as err:
            logger.debug("Evaluators deferred registration: %s", err)

    def register(self, check_type: str, handler: Any) -> None:
        """Register a check type handler with collision detection."""
        if check_type in self._registry:
            existing = self._registry[check_type]
            if existing != handler:
                raise ValueError(
                    f"Check type collision: '{check_type}' is already registered to {existing}, "
                    f"cannot override with {handler}."
                )
        self._registry[check_type] = handler

    def _discover_plugins(self) -> None:
        """Discover and register check plugins via entry points."""
        group: str = "datapulse.checks"
        try:
            discovered = importlib.metadata.entry_points().select(group=group)
            for entry_point in discovered:
                try:
                    plugin_cls = entry_point.load()
                    self.register(entry_point.name, plugin_cls)
                except (ImportError, AttributeError, TypeError, ValueError) as err:
                    logger.error(
                        "Failed to load check plugin '%s': %s", entry_point, err
                    )
        except (ImportError, AttributeError, TypeError, ValueError) as err:
            logger.debug(
                "Failed to discover entry points for group '%s': %s", group, err
            )

    def resolve(self, check_type: str) -> Any:
        """Resolve a check type string to its corresponding handler."""
        if check_type not in self._registry:
            raise KeyError(f"Unknown check type: '{check_type}'")
        return self._registry[check_type]
